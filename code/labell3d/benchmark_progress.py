"""Read the BR-05 worker's existing progress files without changing the job."""

import shutil
import sys
import threading
import time
import webbrowser

from project import read_json
import server


def _bar(percent, width=20):
    return '[' + ('#' * int(width * percent / 100)).ljust(width, '-') + ']'


def _line(text, done=False):
    if sys.stdout.isatty():
        width = max(1, shutil.get_terminal_size().columns - 1)
        print('\r' + text[:width].ljust(width), end='\n' if done else '', flush=True)
    else:
        print(text, flush=True)


class InputProgress:
    """Rate-limit interactive redraws and print ten-percent steps in logs."""

    def __init__(self):
        self.label = None
        self.last = 0

    def __call__(self, label, count, total):
        percent = 100 * count / total
        now = time.monotonic() if sys.stdout.isatty() else int(percent / 10)
        if label == self.label and count != total and now - self.last < .15:
            return
        self.last, self.label = now, label
        _line(f'{_bar(percent)} {percent:5.1f}%  {label}  {count:,}/{total:,}', count == total)


def snapshot(job, status):
    """Preserve the worker's overall milestones. Counts only describe the current stage."""
    stage = status.get('stage') or status['status']
    percent = status.get('percent', 0)
    detail = ''
    step_percent = None
    if status['status'] == 'running' and percent in (30, 65):
        root = job / 'processing' / 'predictions'
        path = root / ('pipeline_state.json' if percent == 30 else 'refined/status.json')
        try:
            if path.stat().st_mtime >= (job / 'status.json').stat().st_mtime:
                value = read_json(path)
                phase = value.get('stage', stage)
                # Retain the worker's counts, never present its internal sample asset label.
                stage = ('Checking BR-05 mesh' if phase.startswith('prediction_mesh_')
                         else phase.replace('_', ' ').capitalize())
                total = value.get('total', value.get('total_cameras'))
                done = value.get('completed', value.get('cameras'))
                if total and total > 1 and done is not None:
                    step_percent = 100 * done / total
                    detail = f'{done:,} / {total:,} ({step_percent:.1f}% of this stage)'
        except (OSError, ValueError):
            # The worker may still be preparing or replacing this optional progress file.
            pass
    return dict(job=job.name, status=status['status'], stage=stage, percent=percent,
                detail=status.get('error') or detail, stagePercent=step_percent)


class MonitorHandler(server.Handler):
    """Serve the existing viewer alongside the run status. No edits or extra jobs."""

    def do_GET(self):
        path = self.path.partition('?')[0]
        if path.startswith('/api/'):
            try:
                self.allowed()
                if path in ('/api/benchmark-progress', '/api/status'):
                    self.server.viewed = True
                    progress = self.server.progress
                    return self.reply(dict(progress.value, elapsed=int(time.monotonic() - progress.started)))
                if path == '/api/project':
                    project = server.STATE.describe()
                    # Older completed runs would otherwise open in review mode.
                    project['runs'] = [r for r in project['runs'] if r['id'] == self.server.progress.value['job']]
                    project['resumeReviewRun'] = None
                    return self.reply(project)
                if path not in ('/api/session', '/api/released-review', '/api/surfaces'):
                    return self.reply({'error': 'This benchmark viewer is read-only.'}, 403)
            except PermissionError as error:
                return self.reply({'error': str(error)}, 403)
            except (OSError, ValueError) as error:
                return self.reply({'error': str(error)}, 400)
        super().do_GET()

    def do_POST(self):
        self.reply({'error': 'This benchmark viewer is read-only. Use the terminal to stop the job.'}, 403)


class BenchmarkProgress:
    def __init__(self, ui):
        self.ui = ui
        self.http = None
        self.value = {}
        self.started = time.monotonic()

    def __enter__(self):
        return self

    def open_viewer(self, state):
        try:
            http = server.LocalHTTPServer(('127.0.0.1', 0), MonitorHandler)
        except OSError as error:
            print(f'Viewer unavailable ({error}). Continuing in the terminal.', flush=True)
            return
        # The existing viewer uses server.STATE. Share the actual job, never adopt or launch a worker.
        self.original = server.STATE
        server.STATE = state
        http.progress = self
        threading.Thread(target=http.serve_forever, daemon=True).start()
        self.http = http
        url = f'http://127.0.0.1:{http.server_port}/benchmark.html'
        print(f'Open the live viewer at any time during projection:\n  {url}', flush=True)
        if not self.ui:
            return
        try:
            webbrowser.open(url)
        except (OSError, webbrowser.Error):
            print('Open the link above in your browser.', flush=True)

    def __exit__(self, kind, error, traceback):
        if not self.http:
            return
        try:
            if kind:
                self.value = dict(self.value, status='failed', stage='Run stopped',
                                  detail=str(error) or 'Check the terminal for details.')
            elif self.value.get('status') == 'exporting':
                self.value = dict(self.value, status='complete', stage='Submission ready',
                                  detail='See PowerShell for the ZIP path. To review, run '
                                         'python Submit3D.py --review in the workspace and choose Process.')
            # Give an open tab a final poll before releasing the loopback socket.
            if getattr(self.http, 'viewed', False):
                time.sleep(1.2)
        finally:
            self.http.shutdown()
            self.http.server_close()
            server.STATE = self.original

    def wait(self, state, identifier):
        job = state.project.root / 'jobs' / identifier
        self.started = time.monotonic()
        terminal = sys.stdout.isatty()
        previous = None
        last_log = 0
        self.value = snapshot(job, read_json(job / 'status.json'))
        print('Keep this terminal open. Ctrl+C stops the run and retains checkpoints.', flush=True)
        try:
            self.open_viewer(state)
            while state.process and state.process.poll() is None:
                value = snapshot(job, read_json(job / 'status.json'))
                self.value = dict(value, status='exporting') if value['status'] == 'complete' else value
                elapsed = int(time.monotonic() - self.started)
                percent = value['percent']
                stage = value['stage']
                if previous is None or previous['stage'] != stage:
                    if terminal and previous:
                        print()
                    print(f"\n{stage}", flush=True)
                stage_percent = value['stagePercent']
                line = f"{elapsed // 60:02}:{elapsed % 60:02}  Projection {_bar(percent, 16)} {percent:3.0f}%"
                if stage_percent is not None:
                    line += f"  Stage {_bar(stage_percent, 12)} {stage_percent:5.1f}%"
                elif percent == 2:
                    line += '  Checking source files...'
                if terminal or previous is None or previous['stage'] != stage or elapsed - last_log >= 30:
                    _line(line)
                    last_log = elapsed
                previous = value
                time.sleep(.5)
        except KeyboardInterrupt:
            state.cancel()
            print(f'\nStopped. Resume with --resume {identifier} and the same paths.', flush=True)
            raise
        if terminal:
            print()
        self.value = snapshot(job, state.status())
        if self.value['status'] != 'complete':
            print(f"{self.value['stage']}: {self.value['detail']}\nSee {job / 'job.log'}", file=sys.stderr)
            return 1
        print(f'{_bar(100)} 100%  Projection complete', flush=True)
        self.value = dict(self.value, stage='Writing submission ZIP', status='exporting', stagePercent=None)
        return 0
