# Export training tiles

Use a completed Labell3D processing job to export the paper’s three label sets. A uses the original annotations, B adds reprojected labels and C applies the quality filter. Class 255 marks ignored damage.

```sh
labell3d export --project work/bridge --job JOB_ID --stage ABC
```

The exporter uses the paper’s 1216 × 1120 pixel tiles. Corresponding tiles share IDs across A, B and C. CSV, JSON and XLSX indices link each tile to its source photograph and crop coordinates. See the [reproduction guide](../../docs/reproduction.md) for the BR-05 test split.
