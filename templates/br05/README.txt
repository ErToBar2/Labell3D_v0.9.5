Saved complete Labell3D 0.9.5 projection

Open the bridge batch file to inspect original polygons, 3D source/group geometry, all saved 2D masks, quality decisions and linked views.
project-status.labell3d.json stores exact geometry and masks in checksummed zlib+base64 JSON blocks; it opens without working jobs or reprojecting.
metrics contains camera, source, group and view-level measurements. Paths in tables are relative to the bridge root.
source_surface_coverage.json identifies retained area and remaining review cases. grouping.json explains source membership.
Working checkpoints, image caches, redundant observation logs, transient processes and Python environments are excluded.
