"""Serve a completed prediction run for interactive 3D and 2D inspection."""
from labell3d.runtime import bootstrap
bootstrap()
from pathlib import Path
from http.client import HTTPException
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import argparse,json,mimetypes,os,shutil,urllib.parse,webbrowser
from project import Project,read_json,atomic_json
from loopback import project_key, read_service_status
from .build import build,latest_job,identity,package_hash
from .evidence import EvidenceService
from .locking import preparation_lock
from .review_export import ReviewedDownload


class ReviewEvidence(EvidenceService):
    """Include explicit group exclusions in the cached review overlays."""
    def _configuration(self, query):
        state, config = super()._configuration(query)
        excluded = query.get("excluded", [""])[0]
        if excluded:
            values = [int(i) for i in excluded.split(",")]
            if any(not 0 <= i < self.model.G for i in values):
                raise KeyError("Unknown group")
            config["excludedGroups"] = values
        return state, config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',required=True);parser.add_argument('--job')
    parser.add_argument('--port',type=int,default=0);parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args();project=Project(args.project)
    job=project.root/'jobs'/args.job if args.job else latest_job(project)
    if job.resolve().parent!=(project.root/'jobs').resolve():raise ValueError('Job must belong to this project')
    signature=identity(project,job)[0];application=package_hash()
    receipt=project.root/'supplement-review-service.json'
    with preparation_lock(project):
        if receipt.exists():
            old=read_json(receipt)
            try:
                status=read_service_status(old['port'],'/api/v3/status',timeout=2)
                if status.get('identity')==signature and status.get('application')==application and status.get('project_key')==project_key(project.root) and (not args.port or args.port==old['port']):
                    url=f"http://127.0.0.1:{old['port']}/ReviewerTool/ReviewerToolWACV_UBID-3D.html"
                    print(url,flush=True)
                    if not args.no_browser:webbrowser.open(url)
                    return 0
            except (OSError,ValueError,KeyError,HTTPException):pass
        out=build(project,job);service=ReviewEvidence(out)
        status=dict(identity=signature, project_key=project_key(project.root), job=job.name,
                    application=application, version=3, native_images=True, live_filters=True)
        class Handler(ReviewedDownload, SimpleHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def __init__(self,*a,**kw):super().__init__(*a,directory=str(out),**kw)
            def handle(self):
                try:super().handle()
                except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
            def send_file(self,path):
                with path.open('rb') as stream:
                    self.send_response(200);self.send_header('Content-Type',mimetypes.guess_type(str(path))[0] or 'application/octet-stream')
                    self.send_header('Content-Length',str(path.stat().st_size));self.send_header('Cache-Control','no-cache');self.end_headers();shutil.copyfileobj(stream,self.wfile)
            def do_GET(self):
                parsed=urllib.parse.urlsplit(self.path);path=urllib.parse.unquote(parsed.path);query=urllib.parse.parse_qs(parsed.query)
                if path in ('/','/viewer/index.html'):
                    self.send_response(302);self.send_header('Location','/ReviewerTool/ReviewerToolWACV_UBID-3D.html');self.send_header('Content-Length','0');self.end_headers();return
                if path in ('/api/v2/status','/api/v3/status'):
                    body=json.dumps(status).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body);return
                if path.startswith(('/api/v2/','/api/v3/')):
                    parts=path.strip('/').split('/')
                    try:
                        if len(parts)==4 and parts[2]=='regions':file=service.regions(parts[3])
                        elif len(parts)==4 and parts[2]=='image-options':file=service.image_options(parts[3])
                        elif len(parts)==5 and parts[1]=='v3' and parts[2]=='labels':file=service.all_labels(parts[3])
                        elif len(parts)==6 and parts[1]=='v3' and parts[2]=='surface':file=service.surface_polygons(parts[3],parts[4],query)
                        elif len(parts)==5 and parts[2]=='image':file=service.source_image(parts[3])
                        elif len(parts)==5 and parts[2] in ('prediction-mask','original-mask'):file=service.rgba_mask(parts[3],original=parts[2]=='original-mask')
                        elif len(parts)==6 and parts[2]=='surface':file=service.surface_mask(parts[3],parts[4],parts[5].split('.')[0])
                        else:raise KeyError('Unsupported evidence URL')
                        self.send_file(file)
                    except KeyError:self.send_error(404,'Unknown calibrated image or surface')
                    except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
                    except Exception as error:
                        print(f"Review data unavailable: {error}", flush=True)
                        self.send_error(500, "Review data unavailable. See the local terminal.")
                    return
                super().do_GET()
            def list_directory(self,path):self.send_error(403,'Directory listing disabled');return None
            def end_headers(self):
                self.send_header('Cache-Control','no-cache');super().end_headers()
            def log_message(self,format,*args):
                if args and str(args[1]) not in ('200','304'):print(format%args,flush=True)
        server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
        server.project_root, server.job = project.root, job
        url=f'http://127.0.0.1:{server.server_port}/ReviewerTool/ReviewerToolWACV_UBID-3D.html'
        atomic_json(receipt,dict(url=url,port=server.server_port,pid=os.getpid(),identity=signature,application=application,project=str(project.root)))
    print(url,flush=True)
    if not args.no_browser:webbrowser.open(url)
    try:server.serve_forever()
    finally:server.server_close();service.executor.shutdown(wait=False)


if __name__=='__main__':main()
