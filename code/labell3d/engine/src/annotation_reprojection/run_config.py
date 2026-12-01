from __future__ import annotations

import copy
from dataclasses import replace

from .config import LoadedConfiguration


def configuration_for_run(
    configuration: LoadedConfiguration, run_name: str
) -> LoadedConfiguration:
    pipeline = copy.deepcopy(configuration.pipeline)
    pipeline["checkpoints"]["run_name"] = run_name
    return replace(configuration, pipeline=pipeline)

