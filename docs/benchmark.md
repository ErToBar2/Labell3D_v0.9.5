# Submit BR-05 predictions

## Prepare one Project folder

Create `Project` and extract `BR-05-part001.zip` and `BR-05-part002.zip` into it. Both ZIPs have a `BR-05` folder and their contents should merge. Extract the Labell3D benchmark build into `Project` to add `Standalone`, then create `Prediction/masks`. [UBID-ER-3D data release](https://doi.org/10.48804/V7O2ED) · [Benchmark build](https://ertobar2.github.io/UBID-ER-3D/assets/benchmark/Labell3D-0.9.5-br05.zip?v=br05-template)

```text
Project/
  BR-05/
    1_images/
    2_cameras/cameras.csv
    3_model/
  Standalone/Labell3D-0.9.5/
    Start Labell3d.bat
    pack-br05-2d.py
    code/labell3d/br05-frames.json
  Prediction/
    masks/<frame_id>.png
```

Run your model on all 2,329 original photographs in `BR-05/1_images`. If you run tile-based inference, stitch the predictions back to the original photograph's pixel grid. Save the binary PNGs in `Prediction/masks` using the same filename stems as the photos. All-zero masks are optional for a 2D submission. For 3D, include an all-zero mask for each image without detections.

Install 64-bit Python 3.12. Open `Project` in File Explorer, type `powershell` in the address bar, and press Enter. `Get-Location` should show `Project`. Run `py -3.12 --version` to confirm that the Python launcher can find 3.12. [Python downloads for Windows](https://www.python.org/downloads/windows/)

## Create the 2D ZIP

Run the bundled converter from `Project` to produce `Prediction/br05-2d.zip`.

```powershell
py -3.12 -m pip install numpy pillow
$labell3d = ".\Standalone\Labell3D-0.9.5"
py -3.12 "$labell3d\pack-br05-2d.py" "$labell3d\code\labell3d\br05-frames.json" ".\Prediction\masks" ".\Prediction\br05-2d.zip"
```

## Project into 3D and export both tracks

The following command reads the same `Prediction/masks` folder. Run it from `Project` in PowerShell with a graphics driver that supports OpenGL 4.3.

```powershell
& ".\Standalone\Labell3D-0.9.5\Start Labell3d.bat" benchmark-project --workspace "$PWD"
```

The command saves a reviewable project, applies the paper's bounded cleanup and 3D footprint refinement, and prints `BR-05-combined-submission.zip` in the completed job folder. It packages the original PNG masks for 2D and the refined mesh cells for 3D. Upload it on the [benchmark page](https://ertobar2.github.io/UBID-ER-3D/#benchmark) to review both scores and publish them on one row.

The individual track ZIPs are in the same folder. If the combined ZIP exceeds 32 MiB, drop both individual ZIPs into the same submission. Add `--resume JOB` to resume processing or package a completed job, or `--surface-only` to export 3D alone. Use the same `Prediction/masks` files when packaging a saved run.

### Optional region scores

Leave `Prediction/polygons_json` out for mask-only runs. The refinement keeps surface cells supported by at least two distinct camera views.

Labell3D's prediction exporter in the benchmark build writes a `polygons_json` file per image when `EXPORT_JSON` is enabled. Use its `masks_raw` PNGs and `polygons_json` from the same inference run. Copy the complete JSON folder into `Prediction`. The `Native prediction and 3D inspection` section of the benchmark build’s `README.md` explains how to set up inference.

These files carry each predicted region’s mean model confidence. Refinement can also keep support from a single view if the source region contains at least 512 pixels and its mean model confidence is at least 90%.

With two existing BR-05 ZIPs, use the installed CLI to package them together.

```powershell
labell3d benchmark-bundle --2d br05-2d.zip --3d br05-3d.zip --output br05-combined.zip
```

## Score 3D alone

The UBID-ER-3D paper benchmark compares exposed-rebar predictions on BR-05 with 28 reviewed damage instances on the original mesh. The submission is one ZIP. It contains every occupied surface cell in the final prediction and the boundaries between predicted instances. The scorer uses a separate ground-truth reference so all methods are evaluated against the same geometry.

## Project masks from your model

Export one full-resolution binary PNG per registered camera, named after its camera ID (for example, `panel-1.png`). Include an all-background PNG for every negative view. Save masks as single-channel 1-bit or 8-bit PNGs, using 0 for background and either 1 or 255 for foreground. The mask must use the same pixel coordinates as the registered photograph.

In a local working project, choose **Process → Source labels → External prediction masks** and enter the mask folder. From the command line use the following command.

```sh
labell3d process --project BR-05-working --prediction-masks my-masks
```

Labell3D checks image dimensions, records the source-photo and mask checksums, and projects the supplied pixels onto the calibrated mesh. With binary masks, the default consensus requires support from two camera views. Completed prediction-result folders with region confidence can also be loaded through the `predictionResults` processing option.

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
