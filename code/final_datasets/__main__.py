"""Portable command line for the maintained clean A/B/C exporter."""
import argparse
from pathlib import Path
from . import APP

DEFAULT_WORKERS=2
DEFAULT_MAX_WORKERS=12
DEFAULT_ADAPTIVE=True
DEFAULT_CAMERA_TIMEOUT_SECONDS=7200.0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--projection-manifest',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--bridge')
    parser.add_argument('--camera-limit',type=int,help='Limited verification only; does not complete a release')
    parser.add_argument('--camera',action='append')
    parser.add_argument('--once',action='store_true',help='Compatibility flag; clean exports run once')
    parser.add_argument('--train-fraction',type=float)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--html-viewer',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--workers',type=int,default=DEFAULT_WORKERS)
    parser.add_argument('--max-workers',type=int,default=DEFAULT_MAX_WORKERS)
    parser.add_argument('--adaptive',action=argparse.BooleanOptionalAction,default=DEFAULT_ADAPTIVE)
    parser.add_argument('--camera-timeout-seconds',type=float,default=DEFAULT_CAMERA_TIMEOUT_SECONDS)
    args=parser.parse_args()
    if not args.config and not args.projection_manifest:parser.error('Provide --projection-manifest or --config with finalized jobs')
    from .abc_export import default_config,run
    from project import read_json
    source=(args.config or args.projection_manifest).resolve()
    supplied=read_json(source)
    output=args.output or supplied.get('output')
    if not output:parser.error('Provide --output or an output path in the config')
    output=Path(output)
    if not output.is_absolute():output=source.parent/output
    config=default_config(supplied.get('jobs',{}),output)
    config.update(supplied)
    if config.get('export_mode')!='clean-abc':parser.error('The public CLI uses clean-abc; historical exporters remain importable audit modules')
    config['output']=str(output.resolve())
    config['projection_manifest']=str((args.projection_manifest or source).resolve())
    runtime=config.get('pipeline_runtime')
    if runtime:
        runtime=Path(runtime)
        if not runtime.is_absolute():runtime=source.parent/runtime
        if runtime.resolve()!=APP:parser.error('Select a different runtime through FINAL_DATASET_APP before starting the exporter')
    args.output=output
    if args.camera_timeout_seconds<=0:parser.error('Camera timeout must be positive')
    return run(config,args)


if __name__=='__main__':main()
