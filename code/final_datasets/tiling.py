"""The native UBID-ER-3D publication grid."""
from annotation_reprojection.dataset_constructor import fixed_grid_origins

DEFAULT = dict(width=1216, height=1120)


def normalize(value=None):
    if value and value.get("mode", "current") != "current":
        raise ValueError("This edition exports the published 1216 x 1120 grid.")
    return dict(DEFAULT)


def origins(shape, settings=None):
    return fixed_grid_origins(shape, normalize(settings))
