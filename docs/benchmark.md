# Submit BR-05 predictions

Use the same native-resolution, single-channel PNGs for both tracks. Keep the photograph stems and use 0 for background and 1 or 255 for rebar. Stitch tiled outputs onto the original pixel grid. **Omit images with no detections.** Both tracks treat them as empty. Keep your files in a folder or a ZIP wherever you prefer.

## 2D ZIP

Download the [2D packer](https://ertobar2.github.io/UBID-ER-3D/assets/benchmark/pack-br05-2d.py?v=br05-5) into your workspace. It includes the BR-05 frame list. In File Explorer, open the workspace, type `powershell` in the address bar and press Enter. Use Python 3.12.

```powershell
python -m pip install numpy Pillow
python pack-br05-2d.py
```

Paste the PNG folder or ZIP path. Press Enter to use `Prediction\masks`. The output is `br05-2d.zip`. For scripts, use `python pack-br05-2d.py "path to masks or ZIP" br05-2d.zip`.

## 3D ZIP

On the [dataset page](https://doi.org/10.48804/V7O2ED), choose **Change View → Tree → BR-05** and download both ZIPs. Extract the two parts together so that one `BR-05` folder contains the numbered subfolders. If you already have the data, leave it in place.

Extract the [Labell3D benchmark build](https://ertobar2.github.io/UBID-ER-3D/assets/benchmark/Labell3D-0.9.5-br05.zip?v=br05-5) anywhere. Open PowerShell in your workspace. You need 64-bit Python 3.12, OpenGL 4.3 and internet access for the first setup.

```powershell
& {
  $app = ".\Standalone\Labell3D-0.9.5"
  while (!(Test-Path -LiteralPath "$app\Start Labell3d.bat" -PathType Leaf)) {
    $app = (Read-Host "Paste the Labell3D-0.9.5 folder").Trim().Trim('"')
    if (!$app) { return }
  }
  & "$app\Start Labell3d.bat" benchmark-project --workspace "$PWD" --prompt --surface-only --ui
}
```

Confirm or paste the paths when asked. For masks, use the same `br05-2d.zip` from step 2, the original PNG ZIP or a folder of PNGs. Labell3D prepares any missing views in a separate workspace folder and leaves your inputs untouched. The command also works with explicit paths.

```powershell
& "C:\Tools\Labell3D-0.9.5\Start Labell3d.bat" benchmark-project --workspace "$PWD" --bridge "E:\Data\BR-05" --masks "E:\Predictions\br05-2d.zip" --surface-only --ui
```

The optional `--ui` opens a read-only Labell3D viewer on this computer while the job runs. You can close the tab at any time. Keep PowerShell open until it prints the ZIP path. The progress bar shows projection milestones. When a stage reports item counts, the separate percentage measures that stage only.

### Files and settings

The command writes `BR-05-benchmark-submission.zip` in the completed job folder and prints its path. New runs preserve the supplied masks and all geometrically supported cells by default, including single-view cells. `--paper-mask-cleanup` and `--surface-consensus` opt into the original paper settings independently. Consensus requires two calibrated views. If supplied region scores match the masks, it can also retain a single view with at least 512 region pixels and mean confidence of 0.90 or higher. Exported `manifest.json` records the effective filters as `projection_filters`.

To resume a run, add `--resume JOB_ID` after `--ui` in the same workspace. Use the job folder name printed in PowerShell. A completed job reuses its saved results and skips projection. With `--surface-only`, re-exporting a completed run also works without the source images and masks. Keep the workspace until the ZIP is ready.

Large runs automatically use lossless compression. The scorer must support compact surface runs. A ZIP can contain up to 20,000 groups and must fit the 32 MiB upload limit. Labell3D preserves the saved job if export cannot fit. Remove `--surface-only` to create both 2D and 3D submissions and a combined ZIP when it fits.

## Upload

Upload either track by itself. To pair the tracks, upload the separate ZIPs together or use the first upload’s code with the second ZIP. A combined ZIP containing `br05-2d.zip` and `br05-3d.zip` also works if it fits the site limit.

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

In the local viewer, open the working project, choose **Process…**, select a completed 3D prediction run, then choose **Export benchmark submission**. The download is named `BR-05-benchmark-submission.zip`. Repeat exports of the same saved cells produce the same file. The paper protocol uses the original BR-05 mesh and nominal 5 mm surface grid.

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
