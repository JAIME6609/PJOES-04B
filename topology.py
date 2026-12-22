"""Vietoris–Rips statistics for water-allocation point clouds.

compute(points) returns the four statistics, finite H1 bars and the count
of cycles still present at the filtration cutoff. batch(clouds) returns
one row per cloud, with columns phi, area, p0 and p1, in this order.

The first import compiles topology_core.cpp under __pycache__ when a g++
or clang++ C++17 compiler is on PATH. Windows users can install MinGW-w64
g++ and put its bin directory on PATH before starting Python. No compiler
is required for correctness. The slower fallback uses the original
simplicial reduction. Set WATER_TOPOLOGY_PYTHON=1 before import to force it.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

_TINY = 1e-9
_DOUBLE = ct.POINTER(ct.c_double)
_INT = ct.POINTER(ct.c_int)


def _load_native():
    if os.environ.get('WATER_TOPOLOGY_PYTHON') == '1':
        return None
    source = Path(__file__).resolve().with_name('topology_core.cpp')
    try:
        tag = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        cache = source.parent / '__pycache__'
        cache.mkdir(exist_ok=True)
        extension = '.dll' if os.name == 'nt' else '.dylib' if sys.platform == 'darwin' else '.so'
        target = cache / f'persistence_{platform.machine()}_{tag}{extension}'
        if not target.exists():
            compiler = shutil.which('g++') or shutil.which('clang++')
            if compiler is None:
                raise OSError('No C++ compiler found')
            flags = ['-std=c++17', '-O3', '-ffp-contract=off']
            if os.name == 'nt':
                flags.extend(['-shared', '-static-libgcc', '-static-libstdc++'])
            else:
                flags.extend(['-fPIC', '-dynamiclib' if sys.platform == 'darwin' else '-shared'])
            with tempfile.TemporaryDirectory(dir=cache) as directory:
                temporary = Path(directory) / target.name
                subprocess.run([compiler, *flags, str(source), '-o', str(temporary)],
                               check=True, capture_output=True, text=True, timeout=120)
                if not target.exists():
                    try:
                        os.replace(temporary, target)
                    except PermissionError:
                        if not target.exists():
                            raise
        lib = ct.CDLL(str(target))
        func = lib.water_persistence
        func.argtypes = [_DOUBLE, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int,
                         ct.c_double, _DOUBLE, _DOUBLE, _INT]
        func.restype = ct.c_int
        return func
    except (OSError, subprocess.SubprocessError) as exc:
        warnings.warn(f'Native topology acceleration unavailable ({exc}). Using Python.', RuntimeWarning)
        return None


_NATIVE = _load_native()
BACKEND = 'C++17' if _NATIVE is not None else 'Python'


def _validate(points, ndim, grid, cutoff):
    if not isinstance(grid, (int, np.integer)) or not 2 <= grid < 2**31:
        raise ValueError('grid must be an integer of at least two nodes.')
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError('cutoff must be finite and nonnegative.')
    data = np.ascontiguousarray(points, dtype=np.float64)
    if data.ndim != ndim or not 1 <= data.shape[-1] <= 100000 or data.shape[-2] < 1:
        raise ValueError('Expected a nonempty 2D point cloud or 3D batch of clouds.')
    if not np.isfinite(data).all():
        raise ValueError('Coordinates must be finite.')
    return data


def _python(points, grid, cutoff):
    if __package__:
        from . import original
    else:
        import original
    distances = original.pairwise_distance(points)
    diameter = distances.max()
    if not np.isfinite(diameter):
        raise ValueError('Euclidean distance overflow.')
    if diameter > 0:
        distances /= diameter
    _, bars, essential = original.vr_persistence_h0_h1(distances)
    finite = [[(b, d) for b, d in bars[k] if d <= cutoff and d > b + _TINY]
              for k in (0, 1)]
    p0, p1 = [float(sum(d-b for b, d in group)) for group in finite]
    active = sum(b <= cutoff < d for b, d in bars[1] + essential[1])
    upper = max(1.05 * max((d for _, d in finite[1]), default=1.0), 1e-6)
    xs = np.linspace(0.0, upper, grid)
    _, levels = original.persistence_landscape(finite[1], xs, k_max=3)
    area = float(np.trapezoid(levels.sum(axis=0), xs))
    return dict(phi=100*p1/(p0+_TINY), area=area, p0=p0, p1=p1,
                h1=finite[1], censored=active)


def _run(clouds, grid, cutoff, endpoints=None, counts=None):
    size, n, d = clouds.shape
    out = np.empty((size, 4), dtype=np.float64)
    status = _NATIVE(clouds.ctypes.data_as(_DOUBLE), size, n, d, grid, cutoff,
                     out.ctypes.data_as(_DOUBLE),
                     None if endpoints is None else endpoints.ctypes.data_as(_DOUBLE),
                     None if counts is None else counts.ctypes.data_as(_INT))
    if status:
        raise ArithmeticError(f'Invalid point cloud or numerical overflow, code {status}.')
    return out


def compute(points, grid=300, cutoff=1.0):
    """Describe one cloud. Finite-bar statistics exclude right-censored intervals."""
    points = _validate(points, 2, grid, cutoff)
    if _NATIVE is None or points.shape[0] > 18:
        return _python(points, grid, cutoff)
    endpoints = np.empty((64, 2))
    counts = np.empty(2, dtype=np.int32)
    phi, area, p0, p1 = _run(points[None, ...], grid, cutoff, endpoints, counts)[0]
    return dict(phi=float(phi), area=float(area), p0=float(p0), p1=float(p1),
                h1=[(float(b),float(d)) for b,d in endpoints[:counts[0]]],
                censored=int(counts[1]))


def batch(points_3d, grid=300, cutoff=1.0):
    """Return an (n, 4) array with phi, landscape area, Pi_0, Pi_1 per cloud."""
    clouds = _validate(points_3d, 3, grid, cutoff)
    if _NATIVE is not None and clouds.shape[1] <= 18:
        return _run(clouds, grid, cutoff)
    out = np.empty((len(clouds), 4))
    for i, points in enumerate(clouds):
        result = _python(points, grid, cutoff)
        out[i] = [result[key] for key in ('phi', 'area', 'p0', 'p1')]
    return out
