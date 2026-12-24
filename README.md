![UBID-ER-3D paper figure showing image acquisition, a source annotation, mapping to a bridge mesh, reprojection and quality filtering](https://raw.githubusercontent.com/ErToBar2/Labell3D_v0.9.5/v0.9.5-br05.7/docs/images/paper-figure-1.png)

# Labell3D 0.9.5

Labell3D was developed to expand image datasets and their segmentation labels for projects with known 3D geometry and camera poses from photogrammetry. A polygon drawn in one photograph is mapped onto the mesh and projected into other registered views. Labell3D groups annotations of the same physical damage and evaluates the visibility and image quality of each projected label.

This release contains the frozen projection pipeline used for the **UBID-ER-3D** paper at WACV 2027. [Paper and project](https://ertobar2.github.io/UBID-ER-3D/) · [Five-bridge dataset](https://doi.org/10.48804/V7O2ED)

## Open a bridge

On Windows, download and extract all parts of one bridge, keeping its numbered folders together. From the Labell3D folder, point the launcher at the extracted bridge to open the local browser UI. If 64-bit Python 3.12 is missing, the launcher offers to install it for your account through WinGet. Press Enter to skip and see manual setup instructions. The first launch installs the dependencies in a local virtual environment.

```powershell
& ".\Start Labell3d.bat" --project "..\BR-05"
```

Select a damage group to inspect its 3D surface, source annotations and reprojected 2D labels. The BR-05 workflow packages your own masks for 2D and projects them onto the bridge mesh for 3D scoring. [Rebuild the paper projections](docs/reproduction.md) · [Prepare a BR-05 benchmark submission](docs/benchmark.md)

For BR-05 submissions, upload a ZIP of binary PNG masks directly or use [2DSubmissionZipper](https://ertobar2.github.io/UBID-ER-3D/assets/benchmark/2DSubmissionZipper.py?v=br05-6). Extract the [benchmark ZIP](https://ertobar2.github.io/UBID-ER-3D/assets/benchmark/Labell3D-0.9.5-br05.zip?v=br05-7) into your workspace and run `.\Submit3D.cmd` to project the same masks and export a lightweight surface ZIP. Use `.\Submit3D.cmd --review` to filter and review a saved result. See the [submission guide](docs/benchmark.md).

## Citation and license

Please cite **Erkki T. Bartczak, Maarten Bassier and Maarten Vergauwen**, “UBID-ER-3D: Geometry-Assisted Label Reprojection for Exposed Rebar Segmentation in Comprehensive UAS-assisted Bridge Inspection Imagery,” WACV 2027. [Citation file](CITATION.cff)

The authors’ software and documentation are licensed under **CC BY-NC-SA 4.0**. Noncommercial use is permitted. When sharing, credit the authors and identify changes. Shared adaptations must use the same or a compatible license. [License](LICENSE) · [Third-party notices](docs/NOTICE.txt)
