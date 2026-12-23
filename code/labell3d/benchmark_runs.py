"""Lossless surface runs. Within a face, row u has 2*(n-u)-1 triangles.

A run never crosses a proposal or a face. Each proposal is sorted by
(face_id, u, v, orientation). The original grid and instances are preserved.
"""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
import shapely


MAX_RUNS = 24_000_000
MAX_SOURCE_ROWS = 2**32 - 1
RUN_MEMBERS = sorted(["face_id.npy", "resolution.npy", "gap_bytes.npy", "length_bytes.npy",
                      "proposal_offsets.npy"])


def _planes(values):
    # Separate the high, usually zero, bytes so DEFLATE can compress them.
    return np.ascontiguousarray(values, dtype="<u4").view("u1").reshape(-1, 4).T.ravel()


def encode(stream, count, dtype, offsets, *, chunk=1_000_000):
    """Stream a large sorted cells.npy after its header. Bound working memory by run count."""
    def blocks():
        for start in range(0, count, chunk):
            size = min(chunk, count - start)
            cells = np.frombuffer(stream.read(size * dtype.itemsize), dtype=dtype, count=size)
            local = offsets[(offsets >= start) & (offsets < start + size)] - start
            yield start, cells, local
    return _encode_blocks(blocks(), offsets)


def encode_selection(stream, dtype, offsets, selected, filter_cells, chunk=1_000_000):
    """Read the saved NPZ once. Keep only the selected cells, in original order."""
    boundaries = [0]

    def blocks():
        for index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            size = int(end - start)
            if index not in selected:
                # A compressed ZIP member cannot seek cheaply. Consume bounded blocks.
                while size:
                    take = min(size, chunk)
                    if len(stream.read(take * dtype.itemsize)) != take * dtype.itemsize:
                        raise ValueError("Incomplete saved surface.")
                    size -= take
                continue
            if filter_cells:
                original = np.frombuffer(stream.read(size * dtype.itemsize), dtype=dtype, count=size)
                data = filter_cells(index, original)
                size = len(data)
                if not size:
                    raise ValueError("A retained group has no surviving observation cells.")
            for at in range(0, size, chunk):
                take = min(chunk, size - at)
                cells = data[at:at + take] if filter_cells else np.frombuffer(
                    stream.read(take * dtype.itemsize), dtype=dtype, count=take)
                yield boundaries[-1] + at, cells, []
            boundaries.append(boundaries[-1] + size)

    return _encode_blocks(blocks(), boundaries)


def _encode_blocks(blocks, offsets):
    parts = []
    total = 0
    for start, cells, local in blocks:
        size = len(cells)
        f, u, v, side, n = (cells[k] for k in cells.dtype.names)
        if (np.any(n > 65535) or np.any(side > 1) or np.any(u >= n) or np.any(v >= n)
                or np.any(u + v + side >= n)):
            raise ValueError("A surface cell is outside its triangle.")
        index = u * (2 * n - u) + 2 * v + side
        new = np.ones(size, dtype=bool)
        new[1:] = (f[1:] != f[:-1]) | (index[1:] != index[:-1] + 1) | (n[1:] != n[:-1])
        new[local] = True
        first = np.flatnonzero(new)
        total += len(first)
        if total > MAX_RUNS:
            raise ValueError("More than 24 million surface runs. The saved projection is intact.")
        parts.append(np.column_stack((f[first], n[first], index[first],
                                      np.diff(np.r_[first, size]), first + start)).astype("<u4"))
    rows = np.concatenate(parts) if parts else np.empty((0, 5), "<u4")
    del parts
    faces, resolutions, positions, lengths, indices = rows.T
    boundaries = np.searchsorted(indices, np.asarray(offsets, dtype="<u8")).astype("<u8")
    first = np.zeros(total, dtype=bool)
    first[boundaries[:-1]] = True
    previous_end = positions[:-1] + lengths[:-1]
    same_face = faces[1:] == faces[:-1]
    invalid = ((faces[1:] < faces[:-1]) |
               (same_face & ((positions[1:] < previous_end) | (resolutions[1:] != resolutions[:-1]))))
    if np.any(invalid & ~first[1:]):
        raise ValueError("For compact export sort each group by face_id, u, v, orientation and remove duplicates.")
    first[1:] |= ~same_face
    gaps = positions.copy()
    gaps[1:] -= previous_end
    gaps[first] = positions[first]
    output = BytesIO()
    np.savez_compressed(output, face_id=faces, resolution=resolutions.astype("<u2"),
                        gap_bytes=_planes(gaps), length_bytes=_planes(lengths), proposal_offsets=boundaries)
    return output.getvalue()


@dataclass
class Runs:
    faces: np.ndarray
    resolution: np.ndarray
    start: np.ndarray
    length: np.ndarray

    def __len__(self):
        return len(self.faces)


def read(archive, offsets, read_array):
    """Validate all run bounds before using the arrays for indexing or scoring."""
    faces = read_array(archive, "face_id.npy", "<u4", MAX_RUNS)
    resolution = read_array(archive, "resolution.npy", "<u2", MAX_RUNS)
    size = len(faces)
    if len(resolution) != size or offsets[-1] != size:
        raise ValueError("Inconsistent surface run counts.")

    def values(name):
        data = read_array(archive, name, "u1", 4 * size)
        if len(data) != 4 * size:
            raise ValueError("Invalid surface run byte count.")
        return data.reshape(4, size).T.copy().reshape(-1).view("<u4")

    gap, length = values("gap_bytes.npy"), values("length_bytes.npy")
    if np.any(length == 0) or length.sum(dtype=np.uint64) > MAX_SOURCE_ROWS:
        raise ValueError("Invalid surface run lengths.")
    first = np.zeros(size, dtype=bool)
    first[offsets[:-1]] = True
    if np.any((faces[1:] < faces[:-1]) & ~first[1:]):
        raise ValueError("Expected sorted faces within each proposal.")
    first[1:] |= faces[1:] != faces[:-1]
    # The cumulative sum is bounded by 2 * MAX_RUNS * UINT32_MAX.
    end = np.cumsum(gap, dtype=np.uint64)
    end += np.cumsum(length, dtype=np.uint64)
    base = np.zeros_like(end)
    base[1:] = np.where(first[1:], end[:-1], 0)
    end -= np.maximum.accumulate(base)
    if np.any(end > resolution.astype(np.uint32)**2):
        raise ValueError("A run extends beyond the end of its face.")
    return Runs(faces, resolution, end.astype(np.uint32) - length, length)


def expand(indices, n, dtype):
    """Invert the triangular row index for occupied cells on one face."""
    cells = np.zeros(len(indices), dtype=dtype)
    u = n - 1 - np.sqrt(n*n - 1 - indices).astype(np.int64)
    column = indices - u * (2*n - u)
    cells["u"], cells["v"] = u, column // 2
    cells["orientation"], cells["resolution"] = column % 2, n
    return cells


def prepare(runs, offsets, resolution, areas, dtype, cell_uv):
    """Count all cells by area, materializing only cells on reference faces."""
    if np.any(runs.faces >= len(resolution)) or np.any(resolution[runs.faces] != runs.resolution):
        raise ValueError("One or more runs fall outside the benchmark mesh or grid.")
    owners = np.repeat(np.arange(len(offsets) - 1, dtype=np.int32), np.diff(offsets).astype(np.int64))
    weights = areas[runs.faces] / runs.resolution.astype(float)**2
    group_areas = np.bincount(owners, weights=weights * runs.length, minlength=len(offsets) - 1)
    # Sorted half-open intervals. Count only the suffix beyond all previous
    # ends for the union, even if several proposals occupy the same triangle.
    keys = (runs.faces.astype(np.uint64) << 32) + runs.start
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    ends = keys + runs.length[order]
    covered = np.maximum.accumulate(ends)
    keys[1:] = np.maximum(keys[1:], covered[:-1])
    unique = ends - np.minimum(keys, ends)
    union_area = float(np.sum(weights[order] * unique))
    del ends, covered, keys, unique, weights
    faces = runs.faces[order]

    def overlap(face, polygon, scale, pairs):
        lo, hi = np.searchsorted(faces, np.array([face, face + 1], dtype=faces.dtype))
        if lo == hi:
            return 0.0
        n = int(resolution[face])
        rows = order[lo:hi]
        start = runs.start[rows]
        end = start + runs.length[rows]
        # Each distinct cell is intersected once regardless of proposal overlap.
        delta = np.zeros(n*n + 1, dtype=np.int32)
        np.add.at(delta, start, 1)
        np.add.at(delta, end, -1)
        occupied = np.flatnonzero(np.cumsum(delta, dtype=np.int32))
        partial = np.zeros(n*n + 1, dtype=float)
        for begin in range(0, len(occupied), 50_000):
            indices = occupied[begin:begin + 50_000]
            triangles = shapely.polygons(cell_uv(expand(indices, n, dtype)))
            partial[indices + 1] = shapely.area(shapely.intersection(polygon, triangles)) * scale
        if pairs is None:
            return float(partial.sum())
        prefix = np.cumsum(partial)
        np.add.at(pairs, owners[rows], prefix[end] - prefix[start])
        return float(partial.sum())

    return union_area, group_areas, overlap
