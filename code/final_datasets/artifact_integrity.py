"""Avoid rehashing unchanged local files and their NTFS hardlinks in one process.

The first encounter always reads SHA-256. Cache hits require the same volume,
file ID, length, modification time and creation/change time. A stat check after
reading detects concurrent changes. No hash is inferred from a manifest.
"""
from collections import OrderedDict
from pathlib import Path
import hashlib,threading

_CACHE=OrderedDict();_LOCK=threading.RLock();_LIMIT=400000
_COUNTS=dict(reads=0,hits=0,bytes=0)


def _identity(stat):
    return (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)


def sha(path):
    path=Path(path);before=path.stat();key=_identity(before)
    if before.st_ino:
        with _LOCK:
            if key in _CACHE:
                value=_CACHE.pop(key);_CACHE[key]=value;_COUNTS['hits']+=1
                return value
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    if _identity(path.stat())!=key:raise RuntimeError('Artifact changed during hashing: '+str(path))
    value=h.hexdigest()
    with _LOCK:
        _COUNTS['reads']+=1;_COUNTS['bytes']+=before.st_size
        if before.st_ino:
            _CACHE[key]=value
            while len(_CACHE)>_LIMIT:_CACHE.popitem(last=False)
    return value


def statistics():
    with _LOCK:return dict(_COUNTS,entries=len(_CACHE))
