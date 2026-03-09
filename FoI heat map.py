from __future__ import annotations
import os
import numpy as np
import pydicom
from skimage.draw import polygon

# ========================
# Configuration
# ========================
# Make XY spacing finer than CT by this factor (e.g., 2 = 2× finer)
XY_SUPERSAMPLE = 2
# Or set absolute target spacing (dy, dx) in mm; if not None, it overrides XY_SUPERSAMPLE
TARGET_SPACING_MM = None  # e.g., (1.0, 1.0)

# Velocity display convenience: 1 count = 1 cGy = 0.01 Gy
GY_PER_COUNT = 0.01


def setup_directory(path):
    """Ensures that the output directory exists."""
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"Created directory: {path}")
    else:
        print(f"Directory already exists: {path}")


def _get_dirs(ds):
    """Return row_dir (3,), col_dir (3,), normal (3,) from ImageOrientationPatient."""
    iop = getattr(ds, 'ImageOrientationPatient', [1, 0, 0, 0, 1, 0])
    r = np.asarray(iop[:3], dtype=float)
    c = np.asarray(iop[3:], dtype=float)
    r = r / (np.linalg.norm(r) or 1.0)
    # orthogonalize c to r and normalize
    c = c - r * np.dot(c, r)
    c = c / (np.linalg.norm(c) or 1.0)
    n = np.cross(r, c)
    n = n / (np.linalg.norm(n) or 1.0)
    return r, c, n


def _build_xy_grid(ct_ref, target_spacing_mm, xy_supersample):
    """Return rows_out, cols_out, dy_out, dx_out preserving CT FOV."""
    dy_ct, dx_ct = [float(v) for v in ct_ref.PixelSpacing]  # (row, col)
    n_rows_ct, n_cols_ct = int(ct_ref.Rows), int(ct_ref.Columns)

    if target_spacing_mm is not None:
        dy_out, dx_out = float(target_spacing_mm[0]), float(target_spacing_mm[1])
    elif xy_supersample and xy_supersample > 1:
        dy_out, dx_out = dy_ct / xy_supersample, dx_ct / xy_supersample
    else:
        dy_out, dx_out = dy_ct, dx_ct

    # fencepost-correct FOV preservation
    len_row = (n_rows_ct - 1) * dy_ct
    len_col = (n_cols_ct - 1) * dx_ct
    rows_out = int(round(len_row / dy_out)) + 1
    cols_out = int(round(len_col / dx_out)) + 1
    return rows_out, cols_out, dy_out, dx_out


def _sort_ct_by_normal(ct_slices, n_hat):
    """Sort CT slices by position along normal."""
    pos = [np.dot(np.asarray(ds.ImagePositionPatient, float), n_hat) for ds in ct_slices]
    order = np.argsort(pos)
    return [ct_slices[i] for i in order]


def CTpixel_Struct(
        struct_name,
        rtstruct_file,
        z_centers,  # 1D array of frame center positions along normal (mm)
        ipp0,  # ImagePositionPatient of frame 0 (3,)
        row_dir,  # (3,) direction cosines for columns (“Row” in DICOM)
        col_dir,  # (3,) direction cosines for rows (“Column” in DICOM)
        dx_out, dy_out,  # output spacing (col, row) in mm
        rows_out, cols_out,  # output matrix size
        z_tolerance_mm=None
):
    """
    Maps RTSTRUCT contours to masks on the output grid (orientation-aware).
    Returns: temp1 (list of 2D masks), temp2 (list of frame indices touched)
    """
    try:
        print(f"\nProcessing structure: {struct_name}")
        structure_roi = None
        for roi in rtstruct_file.StructureSetROISequence:
            if roi.ROIName == struct_name:
                structure_roi = roi
                break
        if not structure_roi:
            raise ValueError(f"Structure '{struct_name}' not found in RTSTRUCT.")
        roi_contour = next(
            (roi for roi in rtstruct_file.ROIContourSequence
             if roi.ReferencedROINumber == structure_roi.ROINumber),
            None
        )
        if not roi_contour or not hasattr(roi_contour, "ContourSequence"):
            raise ValueError(f"No contours found for structure '{struct_name}'.")

        masks = [np.zeros((rows_out, cols_out), dtype=np.uint8) for _ in z_centers]
        frames_touched = []

        z_centers = np.asarray(z_centers, dtype=float)
        if len(z_centers) > 1:
            dz_nom = float(np.median(np.diff(np.sort(z_centers))))
        else:
            dz_nom = 1.0
        tol = float(z_tolerance_mm) if z_tolerance_mm is not None else max(0.5, abs(dz_nom) * 0.25)

        ipp0 = np.asarray(ipp0, dtype=float)
        row_dir = np.asarray(row_dir, dtype=float)
        col_dir = np.asarray(col_dir, dtype=float)

        for cidx, contour in enumerate(roi_contour.ContourSequence):
            pts = np.array(contour.ContourData, dtype=float).reshape(-1, 3)

            # Find nearest slice along the image normal (dot(P, n))
            z_val = np.dot(pts[0], np.cross(row_dir, col_dir))
            frame_idx = int(np.argmin(np.abs(z_centers - z_val)))
            if abs(z_centers[frame_idx] - z_val) > tol:
                print(f"Contour plane Δ={abs(z_centers[frame_idx] - z_val):.3f} mm > tol; skipping polygon {cidx + 1}.")
                continue

            # Map 3D points to (row, col) using DICOM: P = IPP + j*dx*RowDir + i*dy*ColDir
            v = pts - ipp0
            cols = np.round(np.dot(v, row_dir) / dx_out).astype(int)  # j
            rows = np.round(np.dot(v, col_dir) / dy_out).astype(int)  # i
            rows = np.clip(rows, 0, rows_out - 1)
            cols = np.clip(cols, 0, cols_out - 1)

            rr, cc = polygon(rows, cols, (rows_out, cols_out))
            masks[frame_idx][rr, cc] = 1
            if frame_idx not in frames_touched:
                frames_touched.append(frame_idx)

            print(f"Polygon {cidx + 1} for '{struct_name}' → frame {frame_idx}: filled {len(rr)} pixels.")

        return masks, frames_touched

    except Exception as e:
        raise RuntimeError(f"Error in CTpixel_Struct for '{struct_name}': {e}")


def override_rtdose_with_raw_values(template_file, output_file, raw_matrix, z_centers, dy_out, dx_out, ct_dicom):
    """
    Overrides an RTDOSE file with raw integer matrix values using correct geometry.
    Writes DoseUnits='GY' with DoseGridScaling=GY_PER_COUNT (1 count = 1 cGy) for Velocity.
    """
    ds = pydicom.dcmread(template_file)

    # Geometry
    ds.Rows = int(raw_matrix.shape[1])
    ds.Columns = int(raw_matrix.shape[2])
    ds.NumberOfFrames = int(raw_matrix.shape[0])
    ds.PixelSpacing = [float(dy_out), float(dx_out)]  # (row, col)

    # Orientation and origin from CT (frame 0)
    ds.ImageOrientationPatient = getattr(ct_dicom, 'ImageOrientationPatient', [1, 0, 0, 0, 1, 0])
    ipp0 = np.asarray(ct_dicom.ImagePositionPatient, dtype=float)
    ds.ImagePositionPatient = [float(v) for v in ipp0]

    # Z offsets relative to frame 0 along normal (viewer derives normal from IOP)
    z0 = float(z_centers[0])
    ds.GridFrameOffsetVector = [float(z) - z0 for z in z_centers]

    # Pixel encoding + 'fake' Gy so Velocity can contour by level
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.DoseGridScaling = float(GY_PER_COUNT)  # Gy per stored unit (count)
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0

    # Identity & convenience
    ds.StudyInstanceUID = ct_dicom.StudyInstanceUID
    ds.FrameOfReferenceUID = ct_dicom.FrameOfReferenceUID
    ds.SeriesInstanceUID = pydicom.uid.generate_uid()
    ds.SOPInstanceUID = pydicom.uid.generate_uid()
    ds.Modality = "RTDOSE"
    ds.PatientName = getattr(ct_dicom, "PatientName", "Anonymous")
    ds.PatientID = getattr(ct_dicom, "PatientID", "")
    ds.StudyDate = getattr(ct_dicom, "StudyDate", "")
    ds.StudyTime = getattr(ct_dicom, "StudyTime", "")
    ds.SeriesDate = getattr(ct_dicom, "SeriesDate", "")
    ds.SeriesTime = getattr(ct_dicom, "SeriesTime", "")
    ds.StudyDescription = getattr(ct_dicom, "StudyDescription", "CT Study")
    # Optional safety labelling
    ds.SeriesDescription = "FOI — NOT CLINICAL DOSE (1 count = 1 cGy)"

    # Store pixel data (clip to uint16)
    arr = np.asarray(raw_matrix, dtype=np.uint32)
    # ENRICO why uint32 here?
    arr = np.clip(arr, 0, 65535).astype(np.uint16)
    ds.PixelData = arr.tobytes(order="C")

    ds.save_as(output_file)
    print(f"Raw RTDOSE file saved: {output_file}")
    print(f"PixelSpacing(dy,dx)=({dy_out},{dx_out}); Rows x Cols={ds.Rows} x {ds.Columns}; Frames={ds.NumberOfFrames}")
    print(f"DoseUnits={ds.DoseUnits}, DoseGridScaling={ds.DoseGridScaling} Gy/unit")


def search_structures_by_keyword(rtstruct_file, keyword):
    """Searches for structures in the RTSTRUCT file that contain a specific keyword."""
    all_structures = [roi.ROIName for roi in rtstruct_file.StructureSetROISequence]
    matching_structures = [name for name in all_structures if keyword.lower() in name.lower()]
    # ENRICO why matching lowercase?

    print("\nAvailable Structures in RTSTRUCT:")
    for name in all_structures:
        status = "MATCH" if name in matching_structures else "SKIP"
        print(f"  - {name} [{status}]")

    if not matching_structures:
        print(f"\nWarning: No structures containing '{keyword}' found.\n")
    return matching_structures


def main():
    try:
        # ====== Paths ======
        PathCT =
        PathRTSTRUCT =
        TemplateRTDose = ".dcm"
        OutputDir =

        keyword = " "
        # write as a CSV or a proper list:
        # ====== Read RTSTRUCT and pick structures ======
        rtstruct_path = os.path.join(PathRTSTRUCT, '.dcm')

        # Or you can use os.walk and find the structures or use findStructures in RTQA_file_functions.py
        rtstruct_file = pydicom.dcmread(rtstruct_path, force=True)

        # 1) Find all structures that contain your keyword (e.g., "CTV")
        matching_structures = search_structures_by_keyword(rtstruct_file, keyword)
        if not matching_structures:
            raise ValueError(f"No structures containing '{keyword}' found in RTSTRUCT.")

        # 2) Exclude by B-code at the END of the name (e.g., CTVp_Lung_1500_7B)
        exclude_csv = " "
        exclude_set = {k.strip().upper() for k in exclude_csv.split(",") if k.strip()}



        def last_token(name: str) -> str:
            # Take the part after the last underscore; if none, use whole name
            token = name.rsplit("_", 1)[-1]
            return token.strip()

        filtered_structures = [n for n in matching_structures if last_token(n) not in exclude_set]

        if not filtered_structures:
            raise ValueError(f"All matching structures were excluded by filter: {sorted(exclude_set)}")

        # (Optional) log what got excluded
        excluded_structures = [n for n in matching_structures if last_token(n) in exclude_set]
        if excluded_structures:
            print("\n⚠️  Structures excluded based on filter:")
            for n in excluded_structures:
                print(f"  ❌ {n}")
        else:
            print("\n✅ No structures were excluded by the filter.")

        print("\n### Filtered Structures to be processed ###")
        for name in filtered_structures:
            print(f"  - {name}")

        setup_directory(OutputDir)

        # ====== Load CTs (use IPP & orientation) ======
        ct_slices = []
        for dirName, _, fileList in os.walk(PathCT):
            for filename in fileList:
                if filename.lower().endswith(
                        '.dcm'):
                    fp = os.path.join(dirName, filename)
                    ds = pydicom.dcmread(fp, force=True)
                    if getattr(ds, 'Modality', '') == 'CT' and hasattr(ds, 'ImagePositionPatient'):
                        ct_slices.append(ds)
        if not ct_slices:
            raise ValueError("No CT files with ImagePositionPatient found in the directory.")

        row_dir, col_dir, normal = _get_dirs(ct_slices[0])
        ct_slices = _sort_ct_by_normal(ct_slices, normal)
        CTdicom = ct_slices[0]  # reference frame (origin & orientation)

        # Build output XY grid preserving FOV
        rows_out, cols_out, dy_out, dx_out = _build_xy_grid(CTdicom, TARGET_SPACING_MM, XY_SUPERSAMPLE)
        print(f"Output PixelSpacing (dy, dx): ({dy_out} mm, {dx_out} mm)")
        print(f"Output grid size: Rows={rows_out}, Cols={cols_out}")

        # Z centers along the normal for each CT slice
        z_centers = [np.dot(np.asarray(ds.ImagePositionPatient, float), normal) for ds in ct_slices]
        z_centers = np.asarray(z_centers, dtype=float)
        if len(z_centers) > 1:
            dz_nom = float(np.median(np.diff(z_centers)))

        else:
            dz_nom = 1.0
        print(f"Frames={len(z_centers)}; nominal dz={dz_nom:.3f} mm")

        print("\n### Filtered Structures to be processed ###")
        for name in filtered_structures:
            print(f"  - {name}")

        # ====== Accumulate frequency on the high-res grid ======
        freq = np.zeros((len(z_centers), rows_out, cols_out), dtype=np.uint32)
        processed_structures = []
        ipp0 = np.asarray(CTdicom.ImagePositionPatient, float)

        for struct_name in filtered_structures:
            temp1, temp2 = CTpixel_Struct(
                struct_name=struct_name,
                rtstruct_file=rtstruct_file,
                z_centers=z_centers,
                ipp0=ipp0,
                row_dir=row_dir,
                col_dir=col_dir,
                dx_out=dx_out,
                dy_out=dy_out,
                rows_out=rows_out,
                cols_out=cols_out,
                z_tolerance_mm=None
            )
            for slice_idx in temp2:
                freq[slice_idx] += temp1[slice_idx]
            processed_structures.append(struct_name)

        print("\n### Summary of Processed Structures ###")
        if processed_structures:
            for struct in processed_structures:
                print(f"  ✅ {struct}")
        else:
            print("❌ No structures were successfully processed.")

        print("\n### Frequency Matrix Summary ###")
        print(f"Matrix Dimensions: {freq.shape}")
        print(f"Matrix Min Value: {freq.min()}, Max Value: {freq.max()}")

        # ====== Write RTDOSE (in Gy for Velocity iso-contours) ======
        output_file = os.path.join(OutputDir,
                                   "dcm")
        override_rtdose_with_raw_values(
            template_file=TemplateRTDose,
            output_file=output_file,
            raw_matrix=freq,
            z_centers=z_centers,
            dy_out=dy_out,
            dx_out=dx_out,
            ct_dicom=CTdicom
        )
        # --- Before writing ---
        dy_ct, dx_ct = [float(v) for v in CTdicom.PixelSpacing]
        print(f"CT grid:     {CTdicom.Rows} x {CTdicom.Columns}  spacing(dy,dx)=({dy_ct},{dx_ct}) mm")

        # Expected rows/cols if FOV kept the same
        exp_rows = int(round(((CTdicom.Rows - 1) * dy_ct) / dy_out)) + 1
        exp_cols = int(round(((CTdicom.Columns - 1) * dx_ct) / dx_out)) + 1
        print(f"Output grid (expected): {exp_rows} x {exp_cols}  spacing(dy,dx)=({dy_out},{dx_out}) mm")

        # --- After writing, read the file back and verify ---
        ds_chk = pydicom.dcmread(output_file, stop_before_pixels=True, force=True)
        dy_dose, dx_dose = [float(v) for v in ds_chk.PixelSpacing]
        print(f"Dose grid:   {ds_chk.Rows} x {ds_chk.Columns}  spacing(dy,dx)=({dy_dose},{dx_dose}) mm")

        # FOV check
        fov_ct_y = (CTdicom.Rows - 1) * dy_ct
        fov_ct_x = (CTdicom.Columns - 1) * dx_ct
        fov_ds_y = (ds_chk.Rows - 1) * dy_dose
        fov_ds_x = (ds_chk.Columns - 1) * dx_dose
        print(f"FOV CT vs Dose (mm): Y {fov_ct_y:.3f} vs {fov_ds_y:.3f} | X {fov_ct_x:.3f} vs {fov_ds_x:.3f}")

        # Red flags
        if ds_chk.Rows == CTdicom.Rows and ds_chk.Columns == CTdicom.Columns:
            print("⚠️  Dose grid size equals CT grid. Resolution likely unchanged.")
        if dy_dose >= dy_ct or dx_dose >= dx_ct:
            print("⚠️  Dose pixel spacing is not smaller than CT. Resolution not increased.")

        print(f"\n✅ Process completed! RTDOSE saved at: {output_file}")
        max_count = int(freq.max())
        print(f"Max overlap = {max_count} → 1 count = {100 / max_count:.1f}% of max")

    except Exception as e:
        import traceback
        print("Error:", e)
        traceback.print_exc()


if __name__ == "__main__":
    main()
