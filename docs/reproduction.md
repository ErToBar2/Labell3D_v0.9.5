# Rebuild the paper projections

Extract the four input folders of a published bridge side by side — `1_images`, `2_cameras`, `3_model` and `4_annotations`. Keep the bridge directory name (`BR-01` through `BR-05`). Set up Labell3D with the Windows launcher, then run the following from the software folder. Dense projection requires OpenGL 4.3.

```powershell
.\.venv\Scripts\labell3d.exe reproduce --bridge "..\BR-05" --output "..\BR-05-rebuilt"
```

The command reads the original polygons and calibrated photographs, maps them onto the mesh, groups annotations of the same damage and renders each group in the registered cameras. It applies the paper’s quality filter to each observation. The output directory must be new and outside the input bridge.

Open the resulting working project to inspect the labels or export training tiles.

```powershell
& ".\Start Labell3d.bat" --project "..\BR-05-rebuilt\work"
```

To export the A/B/C training tiles from a completed job, run `labell3d export --project PATH_TO_WORK --job JOB_ID --stage ABC`. Tile indices record the original photograph and crop coordinates.

The `work/5_projection` folder contains the portable label snapshot, group membership, coverage and metrics. To use it as a dataset snapshot, place it beside copies of the four numbered input folders. The distributed snapshots also preserve human review decisions recorded after processing, including those on BR-01.

For the paper’s A/B/C comparison, A uses original annotations, B adds reprojected labels and C applies the quality filter. BR-05 is the held-out test bridge. To generate its published C test-tile selection, run the following command.

```powershell
.\.venv\Scripts\python.exe -m final_datasets --config "..\BR-05-rebuilt\work\br05-test-export.json"
```

For a working project with externally linked photographs or mesh files, run `labell3d snapshot --project WORK --job RUN --portable NEW_FOLDER`. This copies the project and its inputs and writes the portable 3D surfaces, 2D labels and quality decisions to `project-status.labell3d.json`.
