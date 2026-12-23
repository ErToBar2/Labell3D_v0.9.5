"""Viewer, headless processing and export through the same maintained services."""
from pathlib import Path
import argparse
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from .runtime import APP,bootstrap


def read_config(file):
    if not file:
        return {}
    path = Path(file).expanduser().resolve()
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    value['_config_directory'] = str(path.parent)
    return value


def resolve(value, base):
    path = Path(value).expanduser()
    return str((base / path).resolve() if not path.is_absolute() else path.resolve())


def doctor(gpu=True):
    modules = ('numpy', 'PIL', 'yaml', 'shapely', 'cv2', 'scipy', 'numba', 'psutil', 'moderngl', 'glcontext', 'openpyxl')
    result = {'version': '0.9.5', 'python': '.'.join(map(str, sys.version_info[:3])), 'packages': {}}
    for name in modules:
        module = importlib.import_module(name)
        result['packages'][name] = getattr(module, '__version__', 'available')
    from engine_integrity import verify_engine_integrity
    result['engine'] = verify_engine_integrity(APP / 'engine')['version']
    from annotation_reprojection.config import repository_root
    if repository_root() != (APP / 'engine').resolve():
        raise RuntimeError('The bundled engine configuration root is unavailable')
    if gpu:
        from graphics import configure
        configure()
        import moderngl
        try:
            context = moderngl.create_standalone_context(require=430)
            result['opengl'] = dict(version=context.version_code, renderer=context.info['GL_RENDERER'])
            context.release()
        except Exception as error:
            raise RuntimeError('OpenGL 4.3 is required for dense projection. ' + str(error)) from error
    print(json.dumps(result, indent=2))
    return 0


def wait_for_job(state, identifier):
    from project import read_json
    job = state.project.root / 'jobs' / identifier
    prior = None
    try:
        while state.process and state.process.poll() is None:
            value = state.status()
            summary = value.get('stage'), value.get('percent'), value.get('detail')
            if summary != prior:
                print(json.dumps({k: value[k] for k in ('status', 'stage', 'percent', 'detail') if k in value}), flush=True)
                prior = summary
            time.sleep(.5)
    except KeyboardInterrupt:
        state.cancel()
        raise
    value = read_json(job / 'status.json')
    print(json.dumps(value, indent=2))
    return 0 if value.get('status') == 'complete' else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog='labell3d')
    parser.add_argument('--version', action='version', version='0.9.5')
    commands = parser.add_subparsers(dest='command', required=True)
    view = commands.add_parser('viewer', help='Start the local viewer (no browser required for its server)')
    view.add_argument('--project')
    view.add_argument('--port', type=int, default=0)
    view.add_argument('--no-browser', action='store_true')
    review = commands.add_parser('review', help='Open a completed run in the browser to inspect labels or 3D predictions')
    review.add_argument('--project', required=True)
    review.add_argument('--port', type=int, default=0)
    review.add_argument('--no-browser', action='store_true')
    check = commands.add_parser('doctor', help='Check install, reviewed engine and OpenGL')
    check.add_argument('--no-gpu', action='store_true')
    inspect = commands.add_parser('inspect', help='Inspect a project without processing')
    inspect.add_argument('--project', required=True)
    process = commands.add_parser('process', help='Import inputs and run the shared dense pipeline headlessly')
    process.add_argument('--project', required=True)
    process.add_argument('--config', help='JSON with assets and options; paths resolve beside this file')
    process.add_argument('--workspace', help='Optional annotation workspace JSON')
    inputs = process.add_mutually_exclusive_group()
    inputs.add_argument('--resume', metavar='JOB')
    inputs.add_argument('--prediction-masks', metavar='DIR', help='Project a folder of native-size binary PNGs, one per camera')
    reproduce = commands.add_parser('reproduce', help='Rebuild a published UBID-ER-3D bridge from its four input folders')
    reproduce.add_argument('--bridge', required=True, help='Extracted BR-01 through BR-05 folder')
    reproduce.add_argument('--output', required=True, help='New working directory outside the bridge')
    export = commands.add_parser('export', help='Export A/B/C from a completed projection run')
    export.add_argument('--project', required=True)
    export.add_argument('--job', required=True)
    export.add_argument('--config', help='Optional JSON export options')
    export.add_argument('--stage', choices=('A', 'B', 'C', 'ABC'))
    export.add_argument('--format', choices=('both', 'masks', 'labels'))
    snapshot = commands.add_parser('snapshot', help='Export one publication JSON with saved 3D/2D labels and linked assets')
    snapshot.add_argument('--project', required=True)
    snapshot.add_argument('--job', required=True)
    snapshot.add_argument('--portable', metavar='DIRECTORY', help='First copy the working project and its linked assets to an empty folder')
    workflow = commands.add_parser('benchmark-project', help='Check BR-05 inputs, project masks and write submission ZIPs in the workspace')
    workflow.add_argument('--workspace', type=Path, default=Path.cwd(), help='Workspace for inputs and outputs (default: current folder)')
    workflow.add_argument('--bridge', type=Path, metavar='DIR', help='Extracted BR-05 folder (default: WORKSPACE/BR-05)')
    workflow.add_argument('--masks', type=Path, metavar='PATH', help='PNG folder, PNG ZIP or BR-05 2D submission ZIP')
    workflow.add_argument('--prompt', action='store_true', help='Confirm the dataset and mask paths before projection')
    workflow.add_argument('--ui', action='store_true', help='Open the live viewer immediately (the terminal also prints a link)')
    workflow.add_argument('--resume', metavar='JOB', help='Resume the named BR-05 benchmark job')
    workflow.add_argument('--surface-only', action='store_true', help='Export only the 3D scoring ZIP')
    workflow.add_argument('--paper-mask-cleanup', action='store_true', help='Apply the paper’s small-region and hole-filling rules')
    workflow.add_argument('--surface-consensus', action='store_true', help='Require two distinct cameras or a strong single view')
    bundle = commands.add_parser('benchmark-bundle', help='Combine two existing BR-05 test submission ZIPs')
    bundle.add_argument('--2d', dest='image_zip', type=Path, required=True)
    bundle.add_argument('--3d', dest='surface_zip', type=Path, required=True)
    bundle.add_argument('--output', type=Path, required=True)
    benchmark = commands.add_parser('benchmark-export', help='Export a BR-05 submission from a completed prediction job')
    source = benchmark.add_mutually_exclusive_group(required=True)
    source.add_argument('--project')
    source.add_argument('--review', help='Final prediction_review.json for a saved run')
    benchmark.add_argument('--job')
    benchmark.add_argument('--cells', help='Cell file path for a relocated review')
    benchmark.add_argument('--output', required=True)
    pack = commands.add_parser('benchmark-pack', help='Package surface cells from a custom harness')
    pack.add_argument('--cells', required=True)
    pack.add_argument('--output', required=True)
    reference = commands.add_parser('benchmark-reference', help='Build the CPU scorer reference from the frozen paper assets')
    reference.add_argument('--mesh-cache', required=True)
    reference.add_argument('--reference-groups', required=True)
    reference.add_argument('--output', required=True)
    score = commands.add_parser('benchmark-score', help='Score a BR-05 submission with the CPU scorer')
    score.add_argument('--submission', required=True)
    score.add_argument('--reference', required=True)
    args = parser.parse_args(argv)
    bootstrap()
    try:
        if args.command == 'viewer':
            command = [sys.executable, str(APP / 'local/server.py'), '--port', str(args.port)]
            if args.project:command += ['--project', str(Path(args.project).resolve())]
            if args.no_browser:command += ['--no-browser']
            return subprocess.call(command)
        if args.command == 'reproduce':
            from .reproduce import rebuild
            print(rebuild(args.bridge, args.output))
            return 0
        if args.command == 'doctor':
            return doctor(not args.no_gpu)
        if args.command == 'benchmark-project':
            print('BR-05  |  Loading Labell3D 0.9.5...', flush=True)
            from .benchmark_project import project_submission
            from .benchmark_progress import BenchmarkProgress
            if args.resume and (args.paper_mask_cleanup or args.surface_consensus):
                raise ValueError('Resume uses the saved filters. Start a new projection to change them.')
            with BenchmarkProgress(args.ui) as progress:
                return project_submission(
                    args.workspace, args.resume, progress.wait, surface_only=args.surface_only,
                    paper_mask_cleanup=args.paper_mask_cleanup, surface_consensus=args.surface_consensus,
                    bridge=args.bridge, masks=args.masks, prompt=args.prompt,
                )
        if args.command == 'benchmark-bundle':
            from .benchmark_submission import bundle
            print(bundle(args.image_zip, args.surface_zip, args.output))
            return 0
        if args.command == 'benchmark-export':
            from .benchmark3d import export_job, export_review
            if args.review:
                if args.job:
                    raise ValueError('--job requires --project.')
                path = export_review(args.review, args.output, cell_path=args.cells)
            else:
                if not args.job or args.cells:
                    raise ValueError('--project requires --job. --cells requires --review.')
                project_root = Path(args.project).resolve()
                path = export_job(project_root, project_root / 'jobs' / args.job, args.output)
            print(path)
            return 0
        if args.command == 'benchmark-pack':
            from .benchmark3d import write_submission
            print(write_submission(args.cells, args.output))
            return 0
        if args.command == 'benchmark-reference':
            from .benchmark3d import prepare_reference
            print(prepare_reference(args.mesh_cache, args.reference_groups, args.output))
            return 0
        if args.command == 'benchmark-score':
            from .benchmark3d import score_submission
            print(json.dumps(score_submission(args.submission, args.reference), indent=2, allow_nan=False))
            return 0
        from project import Project, atomic_json, read_json
        if args.command == 'snapshot':
            from publication_export import build
            project = Project(args.project)
            if args.portable:
                project = Project(project.portable(args.portable))
            print(json.dumps(build(project, args.job), indent=2))
            return 0
        if args.command == 'review':
            from launchers import reviewer_command
            project = Project(args.project)
            command = reviewer_command(project, args.port, args.no_browser)
            environment = dict(os.environ)
            environment['PYTHONPATH'] = os.pathsep.join([str(APP.parent), environment.get('PYTHONPATH', '')])
            return subprocess.call(command, env=environment)
        if args.command == 'inspect':
            project = Project(args.project)
            print(json.dumps(dict(name=project.data['name'], registered=project.report['total'],
                                 linked=len(project.report['bindings']), missing=project.report['missing'],
                                 jobs=[p.parent.name for p in (project.root / 'jobs').glob('*/result.json')]), indent=2))
            return 0
        from server import State
        config = read_config(args.config)
        base = Path(config.pop('_config_directory', Path.cwd()))
        folder = Path(args.project).expanduser().resolve()
        if not (folder / 'project.labell3d.json').exists():
            if args.command != 'process' or not config.get('assets'):
                raise ValueError('Create a project by supplying a processing config with assets')
            assets = {k: resolve(v, base) if v else None for k, v in config['assets'].items()}
            project = Project.create(folder, assets, config.get('name', folder.name))
        else:
            project = Project(folder)
        state = State();state.project = project
        if args.command == 'export':
            options = dict(config.get('options', config), exportDialog=True, queue=False)
            if args.stage:options['stage']=args.stage
            if args.format:options['format']=args.format
            value = state.export(args.job, options)
        elif args.resume:
            value = state.launch(state.job(args.resume))
        else:
            from .api import DEFAULT_PROCESSING, empty_workspace
            options = dict(DEFAULT_PROCESSING)
            options.update(config.get('options', {}))
            if args.prediction_masks:
                if args.workspace or options.get('predictionResults') or config.get('options', {}).get('source') not in (None, 'prediction', 'predictions'):
                    raise ValueError('Choose a single prediction input for this run.')
                options.update(source='prediction', predictionMasks=resolve(args.prediction_masks, Path.cwd()))
            for key in ('predictionMasks', 'predictionResults'):
                if isinstance(options.get(key), str):options[key]=resolve(options[key],base)
            options.setdefault('bridgeId',project.data['name'])
            if args.workspace and 'source' not in config.get('options',{}):options['source']='workspace'
            workspace = read_json(Path(args.workspace).expanduser().resolve()) if args.workspace else project.workspace() or empty_workspace(options['classId'])
            value = state.start(options, workspace)
        return wait_for_job(state, value['job'])
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
