"""Read the BR-05 worker's existing progress files without changing the job."""

import shutil
import sys
import threading
import time
import webbrowser

from project import read_json
import server


def snapshot(job, status):
    """Preserve the worker's overall milestones. Counts only describe the current stage."""
    stage = status.get('stage') or status['status']
    percent = status.get('percent', 0)
    detail = ''
    if status['status'] == 'running' and percent in (30, 65):
        root = job / 'processing' / 'predictions'
        path = root / ('pipeline_state.json' if percent == 30 else 'refined/status.json')
        try:
            if path.stat().st_mtime >= (job / 'status.json').stat().st_mtime:
                value = read_json(path)
                stage = value.get('stage', stage).replace('_', ' ').capitalize()
                total = value.get('total', value.get('total_cameras'))
                done = value.get('completed', value.get('cameras'))
                if total and total > 1 and done is not None:
                    detail = f'{done:,} / {total:,} ({100 * done / total:.1f}% of this stage)'
        except (OSError, ValueError):
            # The worker may still be preparing or replacing this optional progress file.
            pass
    return dict(job=job.name, status=status['status'], stage=stage, percent=percent,
                detail=status.get('error') or detail)


class MonitorHandler(server.Handler):
    """Serve the existing viewer alongside the run status. No edits or extra jobs."""

    def do_GET(self):
        path = self.path.partition('?')[0]
        if path.startswith('/api/'):
            try:
                self.allowed()
                if path in ('/api/benchmark-progress', '/api/status'):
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
        print(f'Labell3D live viewer  {url}', flush=True)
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
                                  detail='See the terminal for the ZIP path.')
            # Give an open tab a final poll before releasing the loopback socket.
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
        self.value = snapshot(job, read_json(job / 'status.json'))
        print('Keep this terminal open. Ctrl+C stops the run and retains checkpoints.', flush=True)
        try:
            if self.ui:
                self.open_viewer(state)
            while state.process and state.process.poll() is None:
                value = snapshot(job, read_json(job / 'status.json'))
                self.value = value
                elapsed = int(time.monotonic() - self.started)
                percent = value['percent']
                bar = '#' * int(percent / 5)
                label = '  '.join(filter(None, (value['detail'], value['stage'])))
                line = f"[{bar:-<20}] {percent:3.0f}%  {elapsed // 60:02}:{elapsed % 60:02}  {label}"
                if terminal:
                    width = max(1, shutil.get_terminal_size().columns - 1)
                    print('\r' + line[:width].ljust(width), end='', flush=True)
                elif value != previous:
                    print(line, flush=True)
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
        print('[####################] 100%  Projection complete', flush=True)
        self.value = dict(self.value, stage='Writing submission ZIP', status='exporting')
        return 0
