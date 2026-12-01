# Labell3D 0.9.5 · UBID-ER-3D

**Frozen software release for the UBID-ER-3D paper, accepted at WACV 2027.** Labell3D maps exposed-rebar polygons from calibrated photographs onto a textured bridge mesh. The mesh and camera poses project each annotated surface into other views, where the resulting masks can be checked against the original imagery.

| Source photograph | Reconstructed surface | Reprojected outline |
|:---:|:---:|:---:|
| ![Purple polygon around exposed reinforcement in a BR-03 photograph](docs/images/source-annotation.jpg) | ![The annotated patch on the BR-03 concrete surface](docs/images/mapped-surface.jpg) | ![The projected boundary overlaid on the concrete beam](docs/images/reprojected-contour.jpg) |

The example shows one BR-03 annotation. The full dataset contains 22,059 photographs across five bridges, with camera calibration, textured models and exposed-rebar labels. [Project and paper](https://ertobar2.github.io/UBID-ER-3D/) · [Dataset on KU Leuven RDR](https://doi.org/10.48804/V7O2ED)

## Open a bridge

1. Download a bridge from the dataset and extract all its parts into one folder, keeping the numbered directories side by side.
2. On Windows, install **64-bit Python 3.12**. From the software folder, run the command below, replacing the example path with your saved project. The first launch installs the pinned dependencies and opens the viewer in your browser.

```powershell
& ".\Start Labell3d.bat" --project "..\..\BR-03\5_projection\project-status.labell3d.json"
```

Select a damage group to inspect its 3D surface and linked photographs. The viewer saves review decisions in the open project. Open a copy if you want to preserve the downloaded annotations.

## Reproduce the paper workflow

Use a working project to process source polygons or export training tiles. The paper compares manual labels (A), manual and projected labels (B), and quality-screened labels (C). BR-05 is the held-out test bridge. Its release uses geometry contract `completed-group-render.v6`. [BR-05 reproduction and verification](docs/reproduction.md) · [Saved project format](PUBLICATION_PROJECT.txt)

Generate native-resolution masks in your own prediction environment and project them onto the mesh in Labell3D. To compare a 3D prediction against the 28 reviewed BR-05 instances, select a completed prediction run under **Process** and choose **Export benchmark submission**. The scorer also accepts predictions from other methods. [BR-05 benchmark format and scoring](docs/benchmark.md)

## Citation and use

Please cite **Erkki T. Bartczak, Maarten Bassier and Maarten Vergauwen**, “UBID-ER-3D: Geometry-Assisted Label Reprojection for Exposed Rebar Segmentation in Comprehensive UAS-assisted Bridge Inspection Imagery,” WACV 2027. When reporting results, identify the software as **Labell3D 0.9.5**. [Machine-readable citation](CITATION.cff)

The authors license their original software and documentation under **CC BY-NC-SA 4.0**. You may use, share and adapt this material for noncommercial purposes. When sharing, credit the authors, link the license and identify your changes. Shared adaptations must carry the same or a compatible license under the ShareAlike terms. [Full license](LICENSE)

The bridge data have their own repository record. [Third-party notices](NOTICE) · [Dataset terms](https://doi.org/10.48804/V7O2ED)
