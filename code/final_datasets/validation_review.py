"""Fast local C validation reviewer. Run python -m final_datasets.validation_review --open."""
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
from labell3d.local.loopback import read_service_status
import argparse
import atexit
import json
import mimetypes
import secrets
import sys
import threading
import traceback
import webbrowser

import numpy as np

from . import ROOT, APP
from .review_data import ReviewStore, png

# Sampling and execution defaults.
VALIDATION_REVIEW_PARAM_MAIN_PORT = 8086
VALIDATION_REVIEW_PARAM_MAIN_NUMERICAL_CONTROL = 0.3
VALIDATION_REVIEW_PARAM_MAIN_NUMERICAL_CONTROL_2 = 0.4
VALIDATION_REVIEW_PARAM_DO_POST_MODE = 'all'


# Module parameters. Explicit configuration overrides take precedence.
VALIDATION_REVIEW_DEFAULT_CACHE = False
VALIDATION_REVIEW_DO_GET_LEN_PARTS_THRESHOLD = 3
VALIDATION_REVIEW_DO_POST_0_THRESHOLD = 1024
VALIDATION_REVIEW_DO_POST_0_THRESHOLD_2 = 10



UI = Path(__file__).with_name('review_ui')


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, store):
        super().__init__(address, ReviewHandler)
        self.store = store
        self.token = secrets.token_urlsafe(32)


class ReviewHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, format, *args):
        # Successful image/poll requests would drown out actual diagnostics.
        if args and str(args[1] if len(args) > 1 else '').startswith(('4', '5')):
            super().log_message(format, *args)

    def reply(self, status, data, content_type='application/json', cache=VALIDATION_REVIEW_DEFAULT_CACHE):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'private, max-age=3600' if cache else 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.end_headers()
        self.wfile.write(data)

    def allowed_host(self):
        expected = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        return self.headers.get('Host') in expected

    def do_GET(self):
        if not self.allowed_host():
            return self.reply(403, dict(error='Use the localhost reviewer address.'))
        try:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)
            store = self.server.store
            if path == '/api/info':
                return self.reply(200, dict(store.info(), token=self.server.token))
            if path == '/api/export':
                with store.lock:
                    return self.reply(200, dict(store.export_job, currentRevision=store.revision))
            if path.startswith('/api/tile/'):
                return self.reply(200, store.tile(path.rsplit('/', 1)[1]))
            if path.startswith('/asset/'):
                parts = path.strip('/').split('/')
                if len(parts) != VALIDATION_REVIEW_DO_GET_LEN_PARTS_THRESHOLD or parts[1] not in ('image', 'mask', 'original-mask', 'overlay', 'original-overlay'):
                    return self.reply(404, dict(error='Unknown asset.'))
                kind, identity = parts[1:]
                if identity not in store.by_id:
                    return self.reply(404, dict(error='Unknown tile.'))
                if kind == 'image':
                    # Validate all three source artifacts once before exposing RGB.
                    store.source(identity)
                    file = store.source_path(store.by_id[identity], 'images')
                    return self.reply(200, file.read_bytes(), 'image/png', cache=True)
                original = kind.startswith('original-')
                values = store.mask(identity, original)
                if 'overlay' in kind:
                    rgba = np.zeros((*values.shape, 4), np.uint8)
                    rgba[values == 1] = [57, 224, 145, 210]
                    rgba[values == 255] = [255, 172, 67, 220]
                    values = rgba
                return self.reply(200, png(values), 'image/png', cache=original)
            if path in ('/shared/core.js', '/shared/editing.js', '/shared/history.js'):
                file = APP / path.rsplit('/', 1)[1]
            elif path == '/favicon.ico':
                return self.reply(204, b'', 'image/x-icon')
            else:
                name = 'index.html' if path == '/' else path.lstrip('/')
                if name not in ('index.html', 'review.css', 'review.js'):
                    return self.reply(404, dict(error='Unknown route.'))
                file = UI / name
            content_type = mimetypes.guess_type(str(file))[0] or 'application/octet-stream'
            return self.reply(200, file.read_bytes(), content_type + '; charset=utf-8')
        except (ValueError, KeyError) as error:
            self.reply(400, dict(error=str(error)))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as error:
            traceback.print_exc()
            self.reply(500, dict(error=str(error)))

    def do_POST(self):
        origin = self.headers.get('Origin')
        expected = {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}
        if (not self.allowed_host() or (origin is not None and origin not in expected)
                or self.headers.get('X-Review-Token') != self.server.token):
            return self.reply(403, dict(error='Invalid reviewer session. Reload this page.'))
        try:
            if self.headers.get_content_type() != 'application/json':
                raise ValueError('Expected a JSON request.')
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= VALIDATION_REVIEW_DO_POST_0_THRESHOLD_2 * VALIDATION_REVIEW_DO_POST_0_THRESHOLD * VALIDATION_REVIEW_DO_POST_0_THRESHOLD:
                raise ValueError('Invalid request size.')
            data = json.loads(self.rfile.read(length))
            path = urlparse(self.path).path
            if path.startswith('/api/tile/'):
                result = self.server.store.update(unquote(path.rsplit('/', 1)[1]), data)
            elif path == '/api/session':
                self.server.store.save_session(data)
                result = dict(ok=True)
            elif path == '/api/export':
                result = self.server.store.start_export(data.get('mode', VALIDATION_REVIEW_PARAM_DO_POST_MODE))
            else:
                return self.reply(404, dict(error='Unknown operation.'))
            self.reply(200, result)
        except (ValueError, KeyError, TypeError) as error:
            self.reply(400, dict(error=str(error)))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as error:
            traceback.print_exc()
            self.reply(500, dict(error=str(error)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'datasets/Export v1.2 - ABC/Meta/C_QualityFilter/valid')
    parser.add_argument('--work', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--port', type=int, default=VALIDATION_REVIEW_PARAM_MAIN_PORT)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args(argv)
    root = args.source.resolve()
    if root.name == 'valid':
        root = root.parent
    url = f'http://127.0.0.1:{args.port}'
    try:
        running = read_service_status(args.port, '/api/info', timeout=2)
        if (running.get('schema') == 'validation-review.v1' and running.get('source') == str(root)
                and (args.work is None or running.get('work') == str(args.work.resolve()))
                and (args.output is None or running.get('output') == str(args.output.resolve()))):
            if args.open:
                webbrowser.open(url)
            print('Reviewer already running: ' + url, flush=True)
            return
    except Exception:
        pass
    store = ReviewStore(args.source, args.work, args.output)
    # Retain a process lock until exit, even when a different port is requested.
    import msvcrt
    lock_file = (store.work / 'server.lock').open('a+b')
    if lock_file.tell() == 0:
        lock_file.write(b'0')
        lock_file.flush()
    lock_file.seek(0)
    try:
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as error:
        raise ValueError('This review is already open in another server. Use its browser tab.') from error
    atexit.register(lock_file.close)
    try:
        server = ReviewServer(('127.0.0.1', args.port), store)
    except OSError:
        server = ReviewServer(('127.0.0.1', 0), store)
    url = f'http://127.0.0.1:{server.server_port}'
    (store.work / 'server-url.txt').write_text(url, encoding='utf-8')
    print(url, flush=True)
    if args.open:
        threading.Timer(VALIDATION_REVIEW_PARAM_MAIN_NUMERICAL_CONTROL_2, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever(poll_interval=VALIDATION_REVIEW_PARAM_MAIN_NUMERICAL_CONTROL)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        lock_file.close()


if __name__ == '__main__':
    main()
