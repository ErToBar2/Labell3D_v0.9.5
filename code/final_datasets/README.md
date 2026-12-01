# A/B/C dataset export

Install the repository using the root `pyproject.toml`. The viewer, public
`labell3d.api.export_dataset` interface and `labell3d export` command all use the
same clean exporter. No bridge registry or original workstation is required.

```text
labell3d export --project work/bridge --job PROCESSING_JOB --stage ABC
```

For separate saved processing jobs, create a JSON projection manifest:

```json
{
  "jobs": {
    "bridge-1": {"job": "projects/bridge-1/jobs/JOB", "image_root": "images/bridge-1"}
  }
}
```

Paths resolve beside that JSON file. Run the lower-level exporter with:

```text
python -m final_datasets --projection-manifest inputs.json --output datasets/ABC
```

The output path also resolves beside the manifest. `--prepare-only` checks inputs
and plans borders without exporting camera crops. `--camera` and
`--camera-limit` are diagnostic subsets and do not complete a full release.

`abc_prepare.py` binds finalized projections and original photographs.
`border_planner.py` plans physical splits while preserving source/context
protection and whole leakage families. Bridge roles and target percentages are
configurable. The viewer and exporter share the split plan.

`abc_worker.py` builds authored-original A, captured-projection B and
quality-filtered C. `tiling.py` uses the fixed 1216 × 1120 publication grid. The maintained
compact contours, anti-stair refinement, exact polygon masks, crop support,
containment cleanup and physical instance ownership checks run before each
camera commit. `abc_validation.py` verifies serialized artifacts.

`numeric_names.py` assigns stable numeric tile IDs shared between variants.
CSV, JSON and XLSX maps retain source identities and crop coordinates. XLSX uses
the public `openpyxl` dependency. Canonical manifests and checksums are verified
before a release is marked complete. Interrupted camera transactions can resume.

The delivery adapter in `labell3d/local/dataset_export.py` supports review
status and split filters, and mask and label outputs. It preserves the canonical
verification record. Class 255 represents known ignored damage.
See the root [README](../../README.md) for working-project and BR-05 instructions.
