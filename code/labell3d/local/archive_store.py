"""Read verified publication checkpoints from ZIPs without expanding them."""
from collections import OrderedDict
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import fnmatch
import hashlib
import io
import json
import threading
import zipfile

_STORES = {}
_LOCK = threading.RLock()
CACHE_BYTES = 64 * 1024 * 1024
MAX_INDEX_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 250_000
MAX_INVENTORY_BYTES = 32 * 1024 * 1024
MAX_READ_BYTES = 256 * 1024 * 1024
MAX_STREAM_BYTES = 16 * 1024**3


def _check_archive_index(path):
    # Inspect the directory size before ZipFile allocates and parses it.
    # Python's footer parser also resolves ZIP64 sizes.
    with path.open('rb') as stream:
        footer = zipfile._EndRecData(stream)
    if (not footer or not 0 <= footer[zipfile._ECD_SIZE] <= MAX_INDEX_BYTES
            or not 1 <= footer[zipfile._ECD_ENTRIES_TOTAL] <= MAX_ARCHIVE_MEMBERS):
        raise ValueError('The projection ZIP has an invalid or oversized directory.')


class Store:
    def __init__(self, project, record):
        self.project = Path(project).resolve()
        self.job = self.project / 'jobs' / record['job']
        self.archive = (self.project / record['archive']).resolve()
        if not self.archive.is_relative_to(self.project):
            raise ValueError('Projection archive must be inside its project.')
        stat = self.archive.stat()
        if stat.st_size != record['archiveBytes'] or stat.st_mtime_ns != record['archiveMtimeNs']:
            raise ValueError('Projection archive changed. Restart Labell3d to verify it again.')
        self.record = record
        _check_archive_index(self.archive)
        source = zipfile.ZipFile(self.archive)
        try:
            members = source.infolist()
            if (len(members) > MAX_ARCHIVE_MEMBERS
                    or len({member.filename for member in members}) != len(members)):
                raise ValueError('Invalid projection archive member list.')
            index = source.getinfo('CONTENTS.json')
            self._check_member(index, MAX_INVENTORY_BYTES)
            with source.open(index) as stream:
                contents = json.loads(stream.read(MAX_INVENTORY_BYTES + 1))
            self._validate_inventory(members, contents)
        except Exception:
            source.close()
            raise
        self.zip = source
        self.cache = OrderedDict()
        self.cache_size = 0
        self.verified = set()
        self.lock = threading.RLock()

    @staticmethod
    def _check_member(member, maximum):
        if (not 0 <= member.file_size <= maximum or member.flag_bits & 1
                or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
            raise ValueError('Unsupported or oversized projection archive member: ' + member.filename)

    def _validate_inventory(self, members, contents):
        if contents['job'] != self.record['job']:
            raise ValueError('Projection archive belongs to a different run.')
        self.entries = {item['path']: item for item in contents['files']}
        if len(self.entries) != len(contents['files']):
            raise ValueError('Duplicate projection archive entries.')
        names = {member.filename for member in members}
        if 'CONTENTS.json' in self.entries or names != set(self.entries) | {'CONTENTS.json'}:
            raise ValueError('Projection archive and file inventory disagree.')
        for member in members:
            name = member.filename
            if name == 'CONTENTS.json':
                continue
            self._check_member(member, MAX_STREAM_BYTES)
            path = PurePosixPath(name)
            if (path.is_absolute() or name != path.as_posix() or '..' in path.parts
                    or any(':' in part or '\\' in part for part in path.parts)):
                raise ValueError('Unsafe projection archive member: ' + name)
            proof = self.entries[name]
            if type(proof['bytes']) is not int or proof['bytes'] != member.file_size:
                raise ValueError('Projection archive and inventory sizes disagree: ' + name)

    def name(self, path):
        return Path(path).resolve().relative_to(self.job).as_posix()

    def read(self, name):
        with self.lock:
            if name in self.cache:
                self.cache.move_to_end(name)
                return self.cache[name]
        member = self.zip.getinfo(name)
        self._check_member(member, MAX_READ_BYTES)
        proof = self.entries[name]
        with self.open(name) as stream:
            data = stream.read(proof['bytes'] + 1)
        if len(data) != proof['bytes'] or hashlib.sha256(data).hexdigest() != proof['sha256']:
            raise ValueError('Archived checkpoint integrity failed: ' + name)
        with self.lock:
            self.verified.add(name)
            if len(data) <= CACHE_BYTES and name not in self.cache:
                self.cache[name] = data
                self.cache_size += len(data)
                while self.cache_size > CACHE_BYTES:
                    _, removed = self.cache.popitem(last=False)
                    self.cache_size -= len(removed)
        return data

    def open(self, name):
        entry = self.zip.getinfo(name)
        self._check_member(entry, MAX_STREAM_BYTES)
        if entry.file_size != self.entries[name]['bytes']:
            raise ValueError('Projection archive member size changed: ' + name)
        return self.zip.open(entry)

    def validate_quality(self):
        # Frozen archived results remain frozen. Changed inputs require an explicit
        # quality rebuild rather than being silently blessed as the old result.
        pointer = self.job / 'group-quality.json'
        original = json.loads(self.read('group-quality.json'))
        if pointer.is_file():
            current = json.loads(pointer.read_text(encoding='utf-8-sig'))
            if current.get('folder') != original.get('folder'):
                return
            ignored = {'signature', 'archiveSHA256'}
            if {k:v for k,v in current.items() if k not in ignored} != {k:v for k,v in original.items() if k not in ignored}:
                raise ValueError('Saved archive quality decisions were changed.')
        names = ('review-quality.json', 'config/quality.yaml',
                 'processing/runs/surface/labell3d_clean_surface_overlap_groups.json',
                 'processing/runs/spatial/checkpoints/candidate_learnability.manifest.json',
                 'processing/runs/spatial/checkpoints/source_learnability.manifest.json',
                 'review-identities.json', 'regrouped-identities.json')
        for name in names:
            path = self.job / name
            if path.is_file():
                expected = self.entries.get(name, {}).get('sha256')
                if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    raise ValueError('Archived quality inputs changed; explicitly rebuild quality before exporting.')


def register(project):
    project = Path(project).resolve()
    marker = project / 'archive-project.json'
    if not marker.is_file():
        return None
    record = json.loads(marker.read_text(encoding='utf-8-sig'))
    job = project / 'jobs' / record['job']
    if not job.resolve().is_relative_to(project / 'jobs'):
        raise ValueError('Invalid archived job path.')
    with _LOCK:
        store = _STORES.get(job)
        if store is None:
            store = Store(project, record)
            _STORES[job] = store
        return store


def locate(path):
    path = Path(path).resolve()
    for job, store in tuple(_STORES.items()):
        if path.is_relative_to(job):
            return store
    # Windows worker processes start with an empty module registry. Reopen the
    # already verified archive when a worker first reads its saved job.
    for ancestor in (path, *path.parents):
        if ancestor.parent.name == 'jobs':
            store = register(ancestor.parent.parent)
            if store and path.is_relative_to(store.job):
                return store
    return None


def exists(path):
    path = Path(path)
    if path.exists():
        return True
    store = locate(path)
    return bool(store and store.name(path) in store.entries)


def read_bytes(path):
    path = Path(path)
    if path.is_file():
        return path.read_bytes()
    store = locate(path)
    if store is None:
        return path.read_bytes()  # Keep the normal missing-file exception.
    return store.read(store.name(path))


def open_file(path, mode='r', encoding=None, errors=None, newline=None):
    path = Path(path)
    if path.is_file() or any(flag in mode for flag in 'wa+x'):
        return path.open(mode, encoding=encoding, errors=errors, newline=newline)
    store = locate(path)
    if store is None:
        return path.open(mode, encoding=encoding, errors=errors, newline=newline)
    stream = store.open(store.name(path))
    return stream if 'b' in mode else io.TextIOWrapper(stream, encoding=encoding or 'utf-8', errors=errors, newline=newline)


def stat(path):
    path = Path(path)
    if path.exists():
        return path.stat()
    store = locate(path)
    if store is None or store.name(path) not in store.entries:
        return path.stat()  # Preserve FileNotFoundError for ordinary missing assets.
    entry = store.entries[store.name(path)]
    stamp = store.archive.stat()
    return SimpleNamespace(st_size=entry['bytes'], st_mtime=stamp.st_mtime, st_mtime_ns=stamp.st_mtime_ns)


class ArchivePath(type(Path())):
    """A path adapter used only by the saved-run dataset reader."""
    def read_bytes(self):
        return read_bytes(Path(self))

    def read_text(self, encoding=None, errors=None):
        return self.read_bytes().decode(encoding or 'utf-8', errors or 'strict')

    def open(self, mode='r', buffering=-1, encoding=None, errors=None, newline=None):
        return open_file(Path(self), mode, encoding, errors, newline)

    def is_file(self):
        return exists(Path(self)) and not Path(self).is_dir()

    def exists(self, **kwargs):
        return exists(Path(self))

    def stat(self, **kwargs):
        return stat(Path(self))

    def glob(self, pattern, **kwargs):
        paths = {str(p): ArchivePath(p) for p in Path(self).glob(pattern)}
        store = locate(self)
        if store:
            prefix = store.name(self).rstrip('/') + '/'
            for name in store.entries:
                tail = name[len(prefix):] if name.startswith(prefix) else ''
                if tail and '/' not in tail and fnmatch.fnmatchcase(tail, pattern):
                    path = ArchivePath(store.job / name)
                    paths[str(path)] = path
        return iter(paths.values())


