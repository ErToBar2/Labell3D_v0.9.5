"""One cache preparation per project, including repeated shortcut clicks."""
from contextlib import contextmanager
import os,time


@contextmanager
def preparation_lock(project):
    from .build import settings
    from pathlib import Path
    path=Path(settings(project).get('reviewerRoot',project.root/'reviewer'))/'prepare.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        if path.stat().st_size==0:stream.write(b'0');stream.flush()
        waiting=False
        while True:
            try:
                stream.seek(0)
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except OSError:
                if not waiting:print('Waiting for this project\'s reviewer cache preparation...',flush=True);waiting=True
                time.sleep(1)
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
