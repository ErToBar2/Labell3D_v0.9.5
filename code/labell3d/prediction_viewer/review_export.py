"""Local-only reviewed ZIP downloads, independent of the projection itself."""
import json
from pathlib import Path
import shutil
import threading
from urllib.parse import quote

from .benchmark_selection import AREA, CONFIDENCE, PIXELS, validate_settings


def review_options():
    return dict(minPixels=PIXELS, minRegionConfidence=CONFIDENCE, minArea=AREA)


def export_prediction(project_root, job, settings=None):
    from ..benchmark3d import export_job
    from ..benchmark_submission import workspace_submission

    root = Path(project_root).resolve()
    if settings is not None:
        validate_settings(settings)
    destination = None
    if root.name == "BR-05-project" and root.parent.name == "Prediction":
        destination = workspace_submission(root.parent.parent, "3d-reviewed" if settings is not None else "3d")
    elif settings is not None:
        destination = Path(job) / "BR-05-reviewed-submission.zip"
    return export_job(root, job, destination, review_settings=settings)


class ReviewedDownload:
    """POST endpoint for the independent reviewer's single fixed job."""
    export_lock = threading.Lock()

    def do_POST(self):
        def error(status, text):
            body = json.dumps({"error": text}).encode()
            self.close_connection = True
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        if self.path != "/api/v3/export-reviewed":
            return error(404, "Unknown review action.")
        host = self.headers.get("Host")
        port = self.server.server_port
        if (host not in (f"127.0.0.1:{port}", f"localhost:{port}") or self.headers.get("Origin") != "http://" + host
                or self.headers.get_content_type() != "application/json"):
            return error(403, "Use the local prediction reviewer for this job.")
        if not self.export_lock.acquire(blocking=False):
            return error(409, "A reviewed export is already in progress.")
        try:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 256 * 1024:
                    raise ValueError("Invalid review request size.")
                settings = json.loads(self.rfile.read(length))
                validate_settings(settings)
                file = export_prediction(self.server.project_root, self.server.job, settings)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                return error(400, str(exc))
            with file.open("rb") as stream:
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(file.name))
                self.send_header("Content-Length", str(file.stat().st_size))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                shutil.copyfileobj(stream, self.wfile)
        finally:
            self.export_lock.release()
