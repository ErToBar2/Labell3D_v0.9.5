# Submit BR-05 predictions

Save your prediction masks as native-resolution single-channel binary PNGs. Use the original photograph stems and 0 for background, with 1 or 255 for rebar. Stitch tiled outputs onto the original pixel grid. The 2D scorer treats omitted frames as empty. The 3D projection requires all 2,329 registered frames, including blank PNGs.

## 2D ZIP

Download the [2D packer](https://ertobar2.github.io/UBID-ER-3D/assets/benchmark/pack-br05-2d.py) into your workspace. It includes the BR-05 frame list. Open PowerShell in that folder and run with Python 3.12, NumPy and Pillow.

```powershell
python pack-br05-2d.py Prediction/masks br05-2d.zip
```

## 3D ZIP

On the [dataset page](https://doi.org/10.48804/V7O2ED), choose **Change View → Tree**, open **BR-05** and download both ZIPs. Extract the two parts together so that one `BR-05` folder contains the numbered subfolders. If you already have the data, leave it in place.

Extract the [Labell3D benchmark build](https://ertobar2.github.io/UBID-ER-3D/assets/benchmark/Labell3D-0.9.5-br05.zip) into your workspace. Open PowerShell in the folder containing `Standalone` and `Prediction`. You need 64-bit Python 3.12, OpenGL 4.3 and internet access for the first setup.

```powershell
& ".\Standalone\Labell3D-0.9.5\Start Labell3d.bat" benchmark-project --workspace "$PWD" --surface-only
```

If Labell3D cannot find `BR-05` or `Prediction\masks`, it asks you to paste the missing folder path. You can also supply both paths directly. Replace the example paths with your own.

```powershell
& ".\Standalone\Labell3D-0.9.5\Start Labell3d.bat" benchmark-project --workspace "$PWD" --bridge "E:\Data\BR-05" --masks "E:\Predictions\masks" --surface-only --ui
```

The optional `--ui` opens a read-only Labell3D viewer on this computer while the job runs. You can close the tab at any time. Keep PowerShell open until it prints the ZIP path. The progress bar shows projection milestones. When a stage reports item counts, the separate percentage measures that stage only.

### Files and settings

The command writes `BR-05-benchmark-submission.zip` in the completed job folder and prints its path. New runs preserve the supplied masks and all geometrically supported cells by default, including single-view cells. `--paper-mask-cleanup` and `--surface-consensus` opt into the original paper settings independently. Consensus requires two calibrated views. If supplied region scores match the masks, it can also retain a single view with at least 512 region pixels and mean confidence of 0.90 or higher. Exported `manifest.json` records the effective filters as `projection_filters`.

To resume a run, repeat the command with the same paths and add `--resume JOB`. Replace `JOB` with the job ID printed in PowerShell. Labell3D reuses the saved settings. The viewer can inspect and export a completed run. Reviewer sliders apply to the displayed result.

## Upload

Upload either track by itself. To pair the tracks, upload the separate ZIPs together or use the first upload’s code with the second ZIP. A combined ZIP containing `br05-2d.zip` and `br05-3d.zip` also works if it fits the site limit.

## Score 3D alone

The UBID-ER-3D paper benchmark compares exposed-rebar predictions on BR-05 with 28 reviewed damage instances on the original mesh. The submission is one ZIP. It contains every occupied surface cell in the final prediction and the boundaries between predicted instances. The scorer uses a separate ground-truth reference so all methods are evaluated against the same geometry.

## Project masks from your model

Export one full-resolution binary PNG per registered camera, named after its camera ID (for example, `panel-1.png`). Include an all-background PNG for every negative view. Save masks as single-channel 1-bit or 8-bit PNGs, using 0 for background and either 1 or 255 for foreground. The mask must use the same pixel coordinates as the registered photograph.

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

Save the arrays with `numpy.savez_compressed` and package them with the following command. Any segmentation method can supply these arrays. The scorer uses NumPy, Shapely and SciPy on the CPU.

```sh
labell3d benchmark-pack --cells my_cells.npz --output submission.zip
```

## Ground truth and scores

The benchmark organizer supplies the frozen `reference.zip`. An organizer with the original mesh cache and 28 reviewed face-polygon files can rebuild it locally.

```sh
labell3d benchmark-reference --mesh-cache BR-05-mesh-cache --reference-groups reviewed-groups --output reference.zip
```

The scorer checks the reference polygons, mesh grid and face areas. It reports area-weighted precision, recall, IoU and Dice, coverage for each ground-truth instance, and one-to-one instance matches at IoU 0.01, 0.25, 0.50 and 0.90. The protocol identifier is `ubid-er-3d.br05.paper.v1`.
