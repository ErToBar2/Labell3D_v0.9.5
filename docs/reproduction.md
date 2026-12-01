# Reproduce BR-05

Use the Python 3.12 environment installed by the launcher. From the repository root, run the following PowerShell commands. Choose a new writable work directory outside the published bridge. Dense processing requires a working OpenGL 4.3 driver and sufficient space for temporary jobs. The first command reads only the four numbered input folders.

```powershell
.\.venv\Scripts\python.exe reproduce_br05.py ..\..\BR-05 ..\..\work\br05-rebuilt
.\.venv\Scripts\python.exe verify_br05.py ..\..\BR-05 ..\..\work\br05-rebuilt\work\5_projection
```

The rebuild produces a working project under `work` and a portable snapshot, grouping, coverage, metrics and new run provenance under `work/5_projection`. Open the working project for further processing. To open the snapshot as a separate collection, place the generated `5_projection` alongside copies of the four numbered input folders and open that bridge with `labell3d viewer --project <bridge-folder>`. The script only writes into the new work directory.

The verifier decodes and checksums the geometry and every saved camera block and compares their contents, all camera bindings, workspace annotations, quality decisions, group membership, coverage and six metrics files. It reports run-specific metadata separately, including the new project and job identifiers and hashes of run-local files. It reports exact equality. A difference in a numerical statistic gives a nonzero exit even when every label and review decision matches. In the BR-05 check, repeated calls on identical pixels produced both archived and rerun float32 mean-gradient values. Only the instance and group distributions of this descriptive metric differed, by at most 5.59 × 10⁻⁹. Use the original BR-05 tables when quoting the archival values. The BR-05 reference contains a projection rather than a training tile directory. Generating tiles is a separate working-project operation. The rebuild also writes the held-out BR-05 test export configuration. The Table 2 configuration retains test tiles containing foreground or class 255. To generate these tiles, run the following from this application folder.

```powershell
.\.venv\Scripts\python.exe -m final_datasets --config ..\..\work\br05-rebuilt\work\br05-test-export.json
```

For the five-bridge dataset, BR-01 through BR-03 use spatial train/validation splits with group ownership and opposite-partition blackout. BR-04 is validation and BR-05 is held out for testing.
