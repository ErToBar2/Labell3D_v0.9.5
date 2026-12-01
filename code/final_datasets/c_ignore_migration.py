"""Compatibility entry point for the maintained instance-owned C migration.

The earlier raw-minus-vector ignore migration is superseded. Both module names
now execute the source-owned contour hotfix used by the full export pipeline.
"""
from .c_instance_migration import main

if __name__ == '__main__':
    main()
