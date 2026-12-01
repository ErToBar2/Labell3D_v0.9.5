Synthetic calibration fixture, metres.

Option A: Load panel.obj, Camera CSV cameras.csv, then Link images and select
the images subfolder. Draw around the darker square at the panel centre.

Option B: Open panel-project.json, reattach panel.obj, link the images folder,
select Test region, and click Project selected. Expect five visible target
images in all mode, or four at the default limit.

The source square spans x/y [-0.5, 0.5] at z=0. Camera 1 projects it to
[430,470], [570,470], [570,330], [430,330]. Other cameras shift the square by
28 pixels along one axis. These are generated test patterns, not photographs.

Export check: after Project selected creates 4 targets, choose Best N = 2 in
Export labels and Prepare. Expect 1 source annotation, 2 unique images and 2
2D polygons, with 2 targets removed. All eligible should produce 5 polygons
and add 1 target. The workspace keeps its original 4 projections.

Import check: after loading the OBJ and camera CSV, use Load labels to import
panel-project.json. Apply Merge and project Test region. Export any supported
format, reopen Load labels with that file or ZIP, and inspect the preview.
Use Replace to restore the exported annotation set; Ctrl+Z undoes the import.
