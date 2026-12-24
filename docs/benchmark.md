# Submit BR-05 predictions

Use the same full-resolution PNG masks for both tracks. Keep each photograph’s filename, change the extension to `.png`, and use one binary channel with 0 for background and 1 or 255 for rebar. Stitch tiled predictions back onto the full image. Omitted views count as empty.

## Workspace

Open your workspace in File Explorer, type `powershell` in the address bar and press Enter. The workspace name determines the output filenames. For example, a folder named `MyModel` produces the two ZIPs shown below. The inputs may stay on other drives.

```text
MyModel/
  masks/ or masks.zip
  2DSubmissionZipper.py
  Submit3D.cmd
  Submit3D.py
  Standalone/Labell3D-0.9.5/
  BR-05/
    1_images/
    2_cameras/
    3_model/
  Submission_MyModelbr05-2d.zip
  Submission_MyModelbr05-3d.zip
```

## 2D ZIP

Upload a ZIP of native binary PNGs directly on the [benchmark page](https://ertobar2.github.io/UBID-ER-3D/#benchmark). Or save [2DSubmissionZipper.py](https://ertobar2.github.io/UBID-ER-3D/assets/benchmark/2DSubmissionZipper.py?v=br05-6) in your workspace and run it with Python 3.12. The script includes the frame list and checks names, duplicates, dimensions and mask values. PNG conversion requires NumPy and Pillow.

```powershell
python -m pip install numpy Pillow
python 2DSubmissionZipper.py
```

Paste the PNG folder, PNG ZIP or prepared submission ZIP when prompted. For unattended use, provide a path as the first argument. A second path overrides the output name. The 2D submission contains the benchmark manifest and compressed masks.

## 3D ZIP

Choose **Change View → Tree → BR-05** in the [dataset repository](https://doi.org/10.48804/V7O2ED). Download both ZIPs and extract them together. Existing data can stay where it is.

Extract the entire [Labell3D 0.9.5 benchmark build](https://ertobar2.github.io/UBID-ER-3D/assets/benchmark/Labell3D-0.9.5-br05.zip?v=br05-7) in your workspace. You need Windows, a GPU with OpenGL 4.3 and internet access for initial setup. From PowerShell in your workspace, run the launcher even if Python is missing.

```powershell
.\Submit3D.cmd
```

The launcher checks for 64-bit Python 3.12. If it is missing, type **Y** to install it for your Windows account using WinGet. Other Python versions can stay installed. The installation leaves PATH and file associations unchanged. Setup continues in the same terminal. Press **Enter** to skip. If WinGet is unavailable or your device is managed, use the [Windows installer (64-bit)](https://www.python.org/downloads/release/python-31210/) or ask your IT team to install Python 3.12, then rerun the command.

Keep the extracted files together. If you extracted the ZIP into `Standalone` inside the workspace, run `.\Standalone\Submit3D.cmd` instead. For a source checkout or another extraction folder, run the launcher by its full path from your workspace. The original `python Submit3D.py` command still works when Python is on PATH.

Confirm or paste the Labell3D, BR-05 and prediction paths when asked. Provide a PNG folder, a PNG ZIP or your 2D submission. The launcher checks the inputs before starting. Keep the terminal open. Open its local progress link at any time or add `--ui` to open the viewer immediately.

The automatic export keeps all supported cells by default, including single-view cells. The lower-level `benchmark-project` command accepts `--paper-mask-cleanup` and `--surface-consensus` to opt into those settings independently. The ZIP records them in `projection_filters`.

### Review or export later

Run either command in the original workspace. Replace `JOB_ID` with the job folder name printed during processing.

```powershell
.\Submit3D.cmd --review
.\Submit3D.cmd --resume JOB_ID
```

The first command opens the saved project. In **Process**, select the completed prediction. **Export original 3D ZIP** restores the original result. **Review and export 3D…** lets you set thresholds and exclude groups by number without loading the complete viewer. For interactive inspection, choose **Review projections**. Select **Export reviewed 3D ZIP** to write `Submission_MyModelbr05-3d-reviewed.zip`. Re-exporting replaces that reviewed copy. Keep a separate copy to compare several reviews.

The second command resumes an interrupted job or re-exports a completed projection without rerunning it. Large surfaces are compressed losslessly. Each upload must fit 32 MiB and 20,000 groups. The job remains available if an export exceeds those limits.

## Upload

Sign in with GitHub. Upload one track or select both ZIPs together. To add the other track later, open **My submissions** and choose **Add 2D** or **Add 3D**. If you published two separate rows for the same run, choose **Merge**, review the two scores and select the run ID and public details to keep. This merge is permanent. Scoring and publishing are separate actions.

## Score 3D alone

The UBID-ER-3D paper benchmark compares exposed-rebar predictions on BR-05 with 28 reviewed damage instances on the original mesh. The submission is one ZIP. It contains every occupied surface cell in the final prediction and the boundaries between predicted instances. The scorer uses a separate ground-truth reference so all methods are evaluated against the same geometry.

## Project masks from your model

Use `benchmark-project` above for sparse masks or ZIPs. The separate general-purpose `process` command below takes a complete native-resolution PNG folder for its working project.

In a local working project, choose **Process → Source labels → External prediction masks** and enter the mask folder. From the command line use the following command.

```sh
labell3d process --project BR-05-working --prediction-masks my-masks
```

Labell3D checks image dimensions, records the source-photo and mask checksums, and projects the supplied pixels onto the calibrated mesh. The default retains geometrically supported predictions from a single camera.

After processing finishes, select the prediction run in **Process…** and choose **Review projections** to inspect its 3D instances and supporting images. The command-line equivalent is `labell3d review --project BR-05-working`.

## Export a prediction

In the local viewer, open the working project, select **Process…**, choose a completed 3D prediction and select **Export original 3D ZIP** or **Review and export 3D…**. The paper protocol uses the original BR-05 mesh and nominal 5 mm grid.

The same operation is available from the release environment. Use the 3D-only ZIP with the local surface scorer. Replace the example project folder and job identifier with yours.

```sh
labell3d benchmark-export --project BR-05-working --job JOB_ID --output submission.zip
labell3d benchmark-score --submission submission.zip --reference reference.zip
```

For a relocated review, use `benchmark-export --review prediction_review.json --cells prediction_surface_proposal_cells.npz --output submission.zip`. The exporter checks the mesh, grid and saved cell checksum. Photographs, camera paths, checkpoints and ground truth stay outside the submission. The downloaded bridge snapshot also contains its linked cameras, 2D annotations and review state.

## Submit results from another method

Use the original triangle order and vertex order of the BR-05 mesh. For each triangle, read its subdivision count `n` from `resolution.npy` in the reference. The lattice coordinates `(x, y)` denote the point `A + x(B − A) + y(C − A)` in a face with vertices A, B and C. To rasterize face-local predictions, select cells whose centre lies inside or on the predicted polygon, preserving holes. For a cell with orientation `o`, its centre is `((u + d)/n, (v + d)/n)`, where `d = (1 + o)/3`.

| NPZ array | Required contents |
| --- | --- |
| `cells` | One-dimensional structured NumPy array with fields `face_id <u4`, `u <u4`, `v <u4`, `orientation u1`, `resolution <u4`, in that order. Face and cell indices start at zero. `orientation` is 0 or 1. Each row satisfies `resolution == n` and `u + v + orientation < n`. |
| `proposal_offsets` | One-dimensional `<u8` array with one start offset per predicted instance and a final offset equal to the number of cells. Cells within each group must be unique. For zero predictions, submit zero cells and offsets `[0]`. |

Sort each group by `(face_id, u, v, orientation)` for compact export. Save the arrays with `numpy.savez_compressed` and package them with the following command. Any segmentation method can supply these arrays. The scorer uses NumPy, Shapely and SciPy on the CPU.

```sh
labell3d benchmark-pack --cells my_cells.npz --output submission.zip
```

## Ground truth and scores

The benchmark organizer supplies the frozen `reference.zip`. An organizer with the original mesh cache and 28 reviewed face-polygon files can rebuild it locally.

```sh
labell3d benchmark-reference --mesh-cache BR-05-mesh-cache --reference-groups reviewed-groups --output reference.zip
```

The scorer checks the reference polygons, mesh grid and face areas. It reports area-weighted precision, recall, IoU and Dice, coverage for each ground-truth instance, and one-to-one instance matches at IoU 0.01, 0.25, 0.50 and 0.90. The protocol identifier is `ubid-er-3d.br05.paper.v1`.
