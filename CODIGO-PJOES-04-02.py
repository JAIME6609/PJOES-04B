#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PJOES-00752-2026-01  |  Urban water allocation  |  04-02

A Persistent Homology Audit of Post-Selection in Fuzzy Urban Water Allocation

Run the full study with Python 3.12 or 3.13:
    python CODIGO-PJOES-04-02.py
    python CODIGO-PJOES-04-02.py --workers 2 --output-dir my_results
Run checks only, without writing anything to the results folder:
    python CODIGO-PJOES-04-02.py --quick

One-time setup in a dedicated environment:
    python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 matplotlib==3.10.8 pillow==13.0.0 numba==0.63.1

This file contains all the project code. It generates its own monthly data
with seed 42. A full run starts with an empty folder and never reads old
results. Numba accelerates the numerical loops directly from Python. The
reference fingerprints at the end are used only after the calculations.

Sections
  1  Monthly series, scenarios, triangular inputs
  2  Reference calculations used in the repair audit
  3  Allocation model and four search strategies
  4  Persistent homology, landscape areas and kernel validation
  5  Candidate archives, post-selection and five reported methods
  6  Paired inference, bootstrap and Holm correction
  7  Sensitivity, robustness and replay of the original decoder
  8  Input reconstruction, numerical tables and figures
  9  Independent consistency and reproducibility checks
 10  Run settings and entry point

The original generator is derived from JAIME6609/WATER-MODELS,
CODIGO-PJOES-04-01.py, Git blob 0d1d955d52ce7be6d2f9cde805ca85888197c9b0.
The experiment represents one synthetic year. Search seeds quantify
variation among optimisation runs on that same year.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field as dataclass_field
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings

# When run from an interactive IDE, a clean interpreter allows Windows
# multiprocessing to import the main program and honours the BLAS limits.
SCRIPT = Path(__file__).resolve()
if __name__ == "__main__":
    for _thread_variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[_thread_variable] = "1"
    os.environ["MPLBACKEND"] = "Agg"

try:
    import numpy as np
    import pandas as pd
    import scipy
    from scipy.stats import rankdata, spearmanr
    import numba
    from numba import njit
    import matplotlib
    from matplotlib import ticker as mt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.colors import LinearSegmentedColormap, to_rgba
    import matplotlib.pyplot as plt
    import PIL
    from PIL import Image
except (ImportError, AttributeError) as exc:
    raise ImportError(
        f"Dependency error: {exc}\nPython: {sys.executable}\n"
        "Use a clean Python 3.12 or 3.13 environment and install the versions "
        "given at the top of this file. No additional project files are needed."
    ) from exc

OUT = SCRIPT.parent / "results"
SCENARIOS = ("baseline", "pollution", "compound")
METHODS = ["MS", "DE", "GA", "FHO", "TFHO"]
INDEPENDENT_METHODS = tuple(METHODS[:-1])  # TFHO shares the FHO candidates.
SEEDS = range(1, 31)
SEED = 42
BACKEND = "Numba (CPU, float64, fastmath disabled)"
_TINY = 1e-9
ORIGINAL_SHA256 = "7810a1b71291b2327a39e51eb3d0c735bbad4021c374e75d9fc8476bd4f887e1"


# ====================================================================================
# 1. Monthly synthetic system, six periods and scenario adjustments
# ====================================================================================


SOURCE_NAMES = ["Reservoir", "Aquifer", "Reclaimed", "Imported"]
SECTOR_NAMES = ["Residential", "Industrial", "Commercial", "Public services", "Urban green"]

COMPATIBILITY = np.array(
    [
        [1.00, 1.00, 1.00, 1.00, 1.00],
        [0.65, 0.85, 0.70, 0.60, 0.80],
        [0.08, 0.60, 0.25, 0.18, 0.95],
        [1.00, 1.00, 1.00, 1.00, 1.00],
    ],
    dtype=float,
)

QUALITY_LIMITS = np.array([0.45, 0.78, 0.62, 0.50, 0.95], dtype=float)
MIN_COVERAGE = np.array([0.96, 0.88, 0.90, 0.95, 0.72], dtype=float)
PRIORITY_ORDER = [0, 3, 2, 1, 4]
NONPOTABLE_IDX = [1, 4]

CAP_FACTOR = np.array(
    [
        [0.82, 0.82, 0.84, 0.88, 0.90, 0.88],
        [0.76, 0.74, 0.74, 0.78, 0.82, 0.80],
        [0.97, 0.97, 0.97, 0.97, 0.97, 0.97],
        [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
    ],
    dtype=float,
)

A_LOW = np.array([0.84, 0.90, 0.94, 0.96])[:, None]
A_UP = np.array([1.05, 1.03, 1.02, 1.01])[:, None]
D_LOW = np.array([0.97, 0.96, 0.97, 0.98, 0.95])[:, None]
D_UP = np.array([1.09, 1.06, 1.07, 1.04, 1.12])[:, None]
R_LOW = np.array([0.95, 0.97, 0.96, 0.98])[:, None]
R_UP = np.array([1.16, 1.10, 1.12, 1.05])[:, None]
C_LOW = np.array([0.98, 0.97, 0.98, 0.98])[:, None]
C_UP = np.array([1.06, 1.09, 1.07, 1.11])[:, None]


def generate_synthetic_system(seed=42):
    rng = np.random.default_rng(seed)
    months = np.arange(1, 13)
    rain = 72 + 42 * np.sin(2 * np.pi * (months - 4) / 12) + rng.gamma(2.0, 6.5, 12) - 13
    rain = np.clip(rain, 22, None)
    temp = 22.8 + 4.6 * np.sin(2 * np.pi * (months - 2) / 12) + rng.normal(0, 0.65, 12)
    lag_rain = np.r_[rain[0], rain[:-1]]

    residential = 9300 + 105 * (temp - 22.5) - 7.5 * (rain - 70) + rng.normal(0, 85, 12)
    industrial = 4760 + 18 * (temp - 22.5) + 0.20 * (rain - 70) + rng.normal(0, 55, 12)
    commercial = 3200 + 16 * (temp - 22.5) - 0.15 * (rain - 70) + rng.normal(0, 40, 12)
    public = 1900 + 8 * (temp - 22.5) + rng.normal(0, 22, 12)
    green = 1700 + 85 * (temp - 22.5) - 8.5 * (rain - 70) + rng.normal(0, 60, 12)
    demands = np.vstack([residential, industrial, commercial, public, green]).T
    demands = np.clip(demands, [8500, 4300, 2800, 1650, 900], None)
    wastewater_return = 0.58 * residential + 0.28 * industrial + 0.22 * commercial + 0.85 * public

    reservoir = (
        7600
        + 11.0 * rain
        + 18 * np.maximum(rain - 90, 0)
        - 55 * np.maximum(temp - 26, 0)
        + rng.normal(0, 120, 12)
    )
    aquifer = 6480 + 1.8 * lag_rain - 16 * np.maximum(temp - 25, 0) + rng.normal(0, 90, 12)
    reclaimed = (
        0.94 * 0.20 * wastewater_return + 300 + 0.4 * np.maximum(temp - 24, 0) + rng.normal(0, 80, 12)
    )
    imported = 2280 + 1.2 * np.maximum(75 - rain, 0) + rng.normal(0, 60, 12)
    avail = np.vstack([reservoir, aquifer, reclaimed, imported]).T
    avail = np.clip(avail, [5400, 5200, 4300, 1800], None)

    turbidity_shock = np.maximum(rain - 95, 0) / 25
    reservoir_risk = (
        0.42
        + 0.09 * np.maximum(rain - 85, 0) / 20
        + 0.02 * np.maximum(temp - 25, 0)
        + rng.normal(0, 0.025, 12)
    )
    aquifer_risk = (
        0.28
        + 0.02 * np.maximum(temp - 24, 0)
        + 0.015 * np.maximum(70 - rain, 0) / 20
        + rng.normal(0, 0.012, 12)
    )
    reclaimed_risk = (
        0.50
        + 0.015 * np.maximum(temp - 25, 0)
        + 0.010 * np.maximum(wastewater_return - np.median(wastewater_return), 0) / 600
        + rng.normal(0, 0.018, 12)
    )
    imported_risk = 0.14 + 0.008 * np.maximum(rain - 95, 0) / 20 + rng.normal(0, 0.008, 12)
    risk = np.vstack([reservoir_risk, aquifer_risk, reclaimed_risk, imported_risk]).T
    risk = np.clip(risk, [0.18, 0.20, 0.34, 0.08], [1.25, 0.65, 0.95, 0.28])

    energy_index = 1 + 0.025 * np.maximum(temp - 24, 0)
    reservoir_cost = 121 + 3.8 * turbidity_shock + rng.normal(0, 1.2, 12)
    aquifer_cost = 163 * energy_index + rng.normal(0, 1.5, 12)
    reclaimed_cost = (
        178
        + 2.1 * np.maximum(temp - 24, 0)
        + 3.0 * np.maximum(risk[:, 2] - 0.5, 0) * 10
        + rng.normal(0, 1.5, 12)
    )
    imported_cost = 240 + 1.8 * np.maximum(75 - rain, 0) / 10 + rng.normal(0, 2.0, 12)
    cost = np.vstack([reservoir_cost, aquifer_cost, reclaimed_cost, imported_cost]).T

    return dict(
        months=months, rain=rain, temp=temp, demands_m=demands, avail_m=avail, risk_m=risk, cost_m=cost
    )


def aggregate_bimonthly(arr, mode="sum"):
    arr = np.asarray(arr)
    chunks = []
    for k in range(0, 12, 2):
        block = arr[k : k + 2]
        chunks.append(block.sum(axis=0) if mode == "sum" else block.mean(axis=0))
    return np.array(chunks)


def defuzzify_tri(l, m, u):
    return (l + m + u) / 3.0


def apply_scenario(A, D, R, C, scenario):
    A = A.copy()
    D = D.copy()
    R = R.copy()
    C = C.copy()
    if scenario == "baseline":
        pass
    elif scenario == "pollution":
        R[0, 2:4] *= 1.28
        R[2, 2:4] *= 1.15
        C[0, 2:4] *= 1.06
        C[2, 2:4] *= 1.05
        A[0, 2:4] *= 0.96
    elif scenario == "compound":
        A[0, 1:5] *= np.array([0.96, 0.90, 0.86, 0.88])
        A[1, 1:5] *= np.array([0.95, 0.92, 0.90, 0.92])
        A[3, 2:5] *= 1.08
        D[:, 2:5] *= np.array([1.02, 1.04, 1.03])
        D[0, 2:5] *= 1.03
        D[4, 2:5] *= 1.07
        R[0, 2:5] *= np.array([1.18, 1.24, 1.15])
        R[2, 2:5] *= np.array([1.08, 1.10, 1.07])
        C[3, 2:5] *= 1.04
        C[2, 2:5] *= 1.03
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return A, D, R, C


def build_case_data(scenario="compound", use_fuzzy=True, seed=42):
    syn = generate_synthetic_system(seed)
    A = aggregate_bimonthly(syn["avail_m"], "sum").T
    D = aggregate_bimonthly(syn["demands_m"], "sum").T
    R = aggregate_bimonthly(syn["risk_m"], "mean").T
    C = aggregate_bimonthly(syn["cost_m"], "mean").T
    A, D, R, C = apply_scenario(A, D, R, C, scenario)
    if scenario == "compound":
        A[2, 1:4] *= 1.05
        A[3, :] *= 1.08
    if use_fuzzy:
        A = defuzzify_tri(A_LOW * A, A, A_UP * A)
        D = defuzzify_tri(D_LOW * D, D, D_UP * D)
        R = defuzzify_tri(R_LOW * R, R, np.minimum(R_UP * R, 1.60))
        C = defuzzify_tri(C_LOW * C, C, C_UP * C)
    L = A * CAP_FACTOR
    budget = D.sum(axis=0) * 165.0
    annual_gw_cap = 0.92 * A[1].sum()
    return {
        "A": A,
        "D": D,
        "R": R,
        "C": C,
        "L": L,
        "budget": budget,
        "annual_gw_cap": annual_gw_cap,
        "quality_limits": QUALITY_LIMITS,
        "min_coverage": MIN_COVERAGE,
        "compatibility": COMPATIBILITY,
        "nonpotable_idx": NONPOTABLE_IDX,
        "priority_order": PRIORITY_ORDER,
        "reuse_min_share": 0.18,
        "source_names": SOURCE_NAMES,
        "sector_names": SECTOR_NAMES,
        "synthetic": syn,
        "scenario": scenario,
        "seed": seed,
    }


# ====================================================================================
# 2. Reference implementation for the repair comparison and explicit simplex reduction
# ====================================================================================


# This path intentionally retains the earlier unbounded redistribution.
# It is used only to measure the effect of the correction. Main and sensitivity
# runs use the bounded decoder and search code in section 3.


def legacy_decode_preferences(z, data):
    A, D, U = data["A"], data["D"], data["compatibility"]
    S, T = A.shape
    J = D.shape[0]
    pref = np.asarray(z, dtype=float).reshape(S, J, T)
    pref = np.clip(pref, 1e-6, None)
    x = np.zeros((S, J, T), dtype=float)
    for t in range(T):
        for j in range(J):
            w = pref[:, j, t] * U[:, j] + 1e-9
            x[:, j, t] = D[j, t] * w / w.sum()
            max_alloc = U[:, j] * D[j, t]
            x[:, j, t] = np.minimum(x[:, j, t], max_alloc)
            if x[:, j, t].sum() < D[j, t]:
                rem = D[j, t] - x[:, j, t].sum()
                resid = np.maximum(0, max_alloc - x[:, j, t])
                if resid.sum() > 0:
                    x[:, j, t] += rem * resid / resid.sum()
        src_use = x[:, :, t].sum(axis=1)
        for s in range(S):
            if src_use[s] > A[s, t]:
                x[s, :, t] *= A[s, t] / src_use[s]
        for _ in range(3):
            deficits = np.maximum(0, D[:, t] - x[:, :, t].sum(axis=0))
            slacks = np.maximum(0, A[:, t] - x[:, :, t].sum(axis=1))
            if deficits.sum() < 1e-8 or slacks.sum() < 1e-8:
                break
            for j in data["priority_order"]:
                deficit = deficits[j]
                if deficit <= 1e-8:
                    continue
                desir = pref[:, j, t] * U[:, j]
                capacity = np.minimum(slacks, U[:, j] * D[j, t] - x[:, j, t])
                capacity = np.maximum(0, capacity)
                if capacity.sum() <= 1e-8:
                    continue
                w = desir * capacity + 1e-12
                add = deficit * w / w.sum()
                add = np.minimum(add, capacity)
                if add.sum() < deficit and capacity.sum() > add.sum():
                    rem = deficit - add.sum()
                    resid = np.maximum(0, capacity - add)
                    if resid.sum() > 0:
                        add += rem * resid / resid.sum()
                x[:, j, t] += add
                slacks -= add
        for s in range(S):
            su = x[s, :, t].sum()
            if su > A[s, t]:
                x[s, :, t] *= A[s, t] / su
        for j in range(J):
            dj = x[:, j, t].sum()
            if dj > D[j, t]:
                x[:, j, t] *= D[j, t] / dj
    return x


def legacy_evaluate_primary(x, data):
    A, D, R, C, L = data["A"], data["D"], data["R"], data["C"], data["L"]
    S, J, T = x.shape
    direct_cost = float((x * C[:, None, :]).sum())
    max_cost = float((D.sum(axis=0) * C.max(axis=0)).sum())
    cost_norm = direct_cost / max_cost

    supplied = x.sum(axis=0)
    coverage = supplied / np.maximum(D, 1e-9)
    shortage = np.maximum(0, 1 - coverage)
    shares = x / np.maximum(supplied[None, :, :], 1e-9)
    hhi = (shares**2).sum(axis=0)
    stress = x.sum(axis=1) / np.maximum(A, 1e-9)
    vulnerability = (
        0.56 * shortage.mean()
        + 0.24 * ((hhi - 1 / S) / (1 - 1 / S)).mean()
        + 0.20 * np.minimum(stress, 1.5).mean()
    )

    delivered_risk = (x * R[:, None, :]).sum(axis=0) / np.maximum(supplied, 1e-9)
    risk_ratio = delivered_risk / data["quality_limits"][:, None]
    pressure = x.sum(axis=1) / np.maximum(L, 1e-9)
    environment = 0.58 * np.average(
        np.minimum(risk_ratio, 2.0), weights=np.maximum(supplied, 1e-9)
    ) + 0.42 * np.mean(np.minimum(pressure, 2.0))
    environment /= 2.0

    penalty = 0.0
    vio = {}

    env_ex = np.maximum(0, x.sum(axis=1) - L)
    vio["env_cap"] = float(env_ex.sum() / np.maximum(L.sum(), 1e-9))
    penalty += 10.0 * float(np.mean((env_ex / np.maximum(L, 1e-9)) ** 2))

    period_cost = (x * C[:, None, :]).sum(axis=(0, 1))
    budget_ex = np.maximum(0, period_cost - data["budget"])
    vio["budget"] = float(budget_ex.sum() / np.maximum(data["budget"].sum(), 1e-9))
    penalty += 8.0 * float(np.mean((budget_ex / np.maximum(data["budget"], 1e-9)) ** 2))

    cov_floor_ex = np.maximum(0, data["min_coverage"][:, None] - coverage)
    vio["coverage_floor"] = float(cov_floor_ex.mean())
    penalty += 14.0 * float(np.mean(cov_floor_ex**2))

    qual_ex = np.maximum(0, delivered_risk - data["quality_limits"][:, None])
    vio["quality"] = float((qual_ex / np.maximum(data["quality_limits"][:, None], 1e-9)).mean())
    penalty += 11.0 * float(np.mean((qual_ex / np.maximum(data["quality_limits"][:, None], 1e-9)) ** 2))

    gw_use = float(x[1].sum())
    gw_ex = max(0.0, gw_use - float(data["annual_gw_cap"]))
    vio["gw_annual"] = gw_ex / max(float(data["annual_gw_cap"]), 1e-9)
    penalty += 6.0 * (gw_ex / max(float(data["annual_gw_cap"]), 1e-9)) ** 2

    np_served = float(x[:, data["nonpotable_idx"], :].sum())
    reuse_share = float(x[2, data["nonpotable_idx"], :].sum() / max(np_served, 1e-9))
    reuse_ex = max(0.0, data["reuse_min_share"] - reuse_share)
    vio["reuse_min_share"] = reuse_ex / max(float(data["reuse_min_share"]), 1e-9)
    penalty += 4.0 * (reuse_ex / max(float(data["reuse_min_share"]), 1e-9)) ** 2

    objective = 0.36 * cost_norm + 0.34 * vulnerability + 0.30 * environment + penalty

    return {
        "objective": float(objective),
        "direct_cost": direct_cost,
        "cost_norm": float(cost_norm),
        "vulnerability": float(vulnerability),
        "environment": float(environment),
        "penalty": float(penalty),
        "coverage_mean": float(coverage.mean()),
        "shortage_ratio": float(shortage.mean()),
        "hhi_mean": float(hhi.mean()),
        "pressure_mean": float(pressure.mean()),
        "quality_ratio_mean": float(risk_ratio.mean()),
        "reuse_share": reuse_share,
        "gw_use": gw_use,
        "period_cost": period_cost,
        "coverage": coverage,
        "delivered_risk": delivered_risk,
        "violations": vio,
        "x": x,
    }


def legacy_evaluate_preferences(z, data):
    x = legacy_decode_preferences(z, data)
    res = legacy_evaluate_primary(x, data)
    res["z"] = np.asarray(z).copy()
    return res


def pairwise_distance(points):
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt((diff * diff).sum(axis=2))


def vr_persistence_h0_h1(dist):
    n = dist.shape[0]
    simplices = []
    for i in range(n):
        simplices.append((0.0, (i,), 0))
    for i in range(n):
        for j in range(i + 1, n):
            simplices.append((float(dist[i, j]), (i, j), 1))
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                simplices.append((float(max(dist[i, j], dist[i, k], dist[j, k])), (i, j, k), 2))
    simplices.sort(key=lambda x: (x[0], x[2], x[1]))
    index = {s[1]: idx for idx, s in enumerate(simplices)}
    boundaries = []
    for _, verts, dim in simplices:
        if dim == 0:
            boundaries.append([])
        elif dim == 1:
            boundaries.append(sorted([index[(verts[0],)], index[(verts[1],)]]))
        else:
            faces = [(verts[0], verts[1]), (verts[0], verts[2]), (verts[1], verts[2])]
            boundaries.append(sorted([index[f] for f in faces]))
    reduced = {}
    pivot_to_col = {}
    pairs = []
    unpaired = set(range(len(simplices)))
    for j in range(len(simplices)):
        col = boundaries[j][:]
        while col and col[-1] in pivot_to_col:
            other = reduced[pivot_to_col[col[-1]]]
            col = sorted(set(col).symmetric_difference(other))
        reduced[j] = col
        if col:
            p = col[-1]
            pivot_to_col[p] = j
            pairs.append((p, j))
            unpaired.discard(p)
            unpaired.discard(j)
    intervals = {0: [], 1: [], 2: []}
    essential = {0: [], 1: [], 2: []}
    for b, d in pairs:
        dim = simplices[b][2]
        intervals[dim].append((simplices[b][0], simplices[d][0]))
    for idx in sorted(unpaired):
        dim = simplices[idx][2]
        essential[dim].append((simplices[idx][0], math.inf))
    return simplices, intervals, essential


def scenario_topology18(x, data):
    groups = [("Potable core", [0, 3]), ("Economic", [1, 2]), ("Urban green", [4])]
    _, _, T = x.shape
    pts = []
    for t in range(T):
        supplied_j = x[:, :, t].sum(axis=0)
        delivered_risk_j = (x[:, :, t] * data["R"][:, t][:, None]).sum(axis=0) / np.maximum(
            supplied_j, 1e-9
        )
        coverage_j = supplied_j / np.maximum(data["D"][:, t], 1e-9)
        for gi, (_, idx) in enumerate(groups):
            xg = x[:, idx, t].sum(axis=1)
            supplied = xg.sum()
            shares = xg / max(supplied, 1e-9)
            coverage = np.average(coverage_j[idx], weights=np.maximum(data["D"][idx, t], 1e-9))
            risk_slack = 1 - np.average(
                delivered_risk_j[idx] / data["quality_limits"][idx],
                weights=np.maximum(supplied_j[idx], 1e-9),
            )
            demand_share = data["D"][idx, t].sum() / max(data["D"][:, t].sum(), 1e-9)
            pts.append(np.r_[shares, coverage, risk_slack, demand_share, t / max(T - 1, 1), gi / 2.0])
    pts = np.array(pts)
    Dm = pairwise_distance(pts)
    if Dm.max() > 0:
        Dm = Dm / Dm.max()
    _, intervals, essential = vr_persistence_h0_h1(Dm)
    h0 = [(b, d) for b, d in intervals[0] if math.isfinite(d) and d > b + 1e-9]
    h1 = [(b, d) for b, d in intervals[1] if math.isfinite(d) and d > b + 1e-9]
    p0 = float(sum(d - b for b, d in h0))
    p1 = float(sum(d - b for b, d in h1))
    return {"dist": Dm, "h0": h0, "h1": h1, "p0": p0, "p1": p1, "pts": pts, "essential": essential}


def topo_fragility_from_topo(topo):
    return float(100.0 * topo["p1"] / (topo["p0"] + 1e-9))


def persistence_landscape(intervals, x_grid=None, k_max=3):
    if x_grid is None:
        max_d = max([d for _, d in intervals], default=1.0)
        x_grid = np.linspace(0, max(max_d * 1.05, 1e-6), 300)
    tents = []
    for b, d in intervals:
        vals = np.maximum(0, np.minimum(x_grid - b, d - x_grid))
        tents.append(vals)
    if len(tents) == 0:
        return x_grid, np.zeros((k_max, len(x_grid)))
    T = np.vstack(tents)
    lambdas = np.zeros((k_max, len(x_grid)))
    for i in range(len(x_grid)):
        col = np.sort(T[:, i])[::-1]
        for k in range(min(k_max, len(col))):
            lambdas[k, i] = col[k]
    return x_grid, lambdas


def landscape_area(intervals, k_max=3):
    xg, lams = persistence_landscape(intervals, None, k_max)
    return float(np.trapezoid(lams.sum(axis=0), xg))


@dataclass
class legacy_Evaluator:
    data: dict
    evals: int = 0
    best: dict = None
    history: list = dataclass_field(default_factory=list)
    archive: list = dataclass_field(default_factory=list)

    def evaluate(self, z):
        self.evals += 1
        res = legacy_evaluate_preferences(z, self.data)
        self.archive.append(res)
        if self.best is None or res["objective"] < self.best["objective"]:
            self.best = res
        self.history.append((self.evals, float(self.best["objective"])))
        return res


def legacy_heuristic_candidate(data, mode="balanced", rng=None):
    rng = np.random.default_rng() if rng is None else rng
    A, D, R, C = data["A"], data["D"], data["R"], data["C"]
    S, T = A.shape
    J = D.shape[0]
    z = np.zeros((S, J, T), dtype=float)
    for t in range(T):
        for j in range(J):
            if mode == "cost":
                score = 1.0 / (C[:, t] + 1e-6)
            elif mode == "risk":
                score = np.clip(1.05 - R[:, t], 0.05, None)
            elif mode == "reuse":
                score = np.clip(1.0 - R[:, t], 0.05, None) / (C[:, t] + 1e-6)
                if j in data["nonpotable_idx"]:
                    score[2] *= 1.5
            else:
                score = np.clip(1.05 - R[:, t], 0.05, None) / (C[:, t] + 1e-6)
                score *= (A[:, t] / A[:, t].max()) ** 0.4
                if j in data["nonpotable_idx"]:
                    score[2] *= 1.35
                if j in [0, 3]:
                    score[3] *= 1.15
                    score[1] *= 1.10
            score = score * data["compatibility"][:, j]
            z[:, j, t] = np.maximum(1e-4, score * (1 + 0.08 * rng.normal(size=S)))
    z = (z - z.min()) / (z.max() - z.min() + 1e-9)
    return z.ravel()


def legacy_local_improve(z, data, rng, ev, step=0.12, tries=2):
    best_z = z.copy()
    best = ev.evaluate(best_z)
    for _ in range(tries):
        cand = np.clip(best_z + rng.normal(0, step, size=best_z.size), 0, 1)
        res = ev.evaluate(cand)
        if res["objective"] < best["objective"]:
            best = res
            best_z = cand
            step *= 0.85
        else:
            step *= 0.92
    return best_z, best


def legacy_run_fho(data, seed=1, budget=600, pop_size=24):
    rng = np.random.default_rng(seed)
    d = data["A"].shape[0] * data["D"].shape[0] * data["A"].shape[1]
    ev = legacy_Evaluator(data)
    pop = []
    fit = []
    modes = ["balanced", "cost", "risk", "reuse"]
    for i in range(pop_size):
        mode = modes[i % len(modes)]
        base = legacy_heuristic_candidate(data, mode, rng)
        noise = rng.normal(0, 0.07 if i < len(modes) else 0.18, size=d)
        z = np.clip(base + noise, 0, 1) if i < pop_size // 2 else rng.random(d)
        res = ev.evaluate(z)
        pop.append(z)
        fit.append(res["objective"])
        if ev.evals >= budget:
            break
    pop = np.array(pop)
    fit = np.array(fit)
    archive = []
    gen = 0
    while ev.evals < budget:
        order = np.argsort(fit)
        pop = pop[order]
        fit = fit[order]
        archive.extend(
            [ev.archive[idx] for idx in range(max(0, len(ev.archive) - len(pop)), len(ev.archive))]
        )
        archive = sorted(archive, key=lambda r: r["objective"])[:40]
        elite = pop[: max(4, len(pop) // 4)]
        new_pop = [elite[0].copy(), elite[1].copy()]
        while len(new_pop) < len(pop) and ev.evals < budget:
            u = rng.random()
            if u < 0.40:
                ids = rng.choice(len(elite), 3, replace=False)
                a, b, c = elite[ids]
                cand = np.clip(a + 0.62 * (b - c) + rng.normal(0, 0.03, size=d), 0, 1)
            elif u < 0.75:
                p1, p2 = elite[rng.choice(len(elite), 2, replace=False)]
                alpha = rng.random()
                cand = np.clip(alpha * p1 + (1 - alpha) * p2 + rng.normal(0, 0.04, size=d), 0, 1)
            else:
                cand = np.clip(
                    0.75 * legacy_heuristic_candidate(data, "balanced", rng) + 0.25 * rng.random(d), 0, 1
                )
            if rng.random() < 0.30:
                cand = np.clip(cand + rng.normal(0, 0.12, size=d), 0, 1)
            new_pop.append(cand)
        pop = np.array(new_pop[: len(pop)])
        fit = np.zeros(len(pop))
        for i in range(len(pop)):
            if ev.evals >= budget:
                break
            res = ev.evaluate(pop[i])
            fit[i] = res["objective"]
        gen += 1
        if gen % 8 == 0:
            top_ids = np.argsort(fit)[:2]
            for idx in top_ids:
                if ev.evals >= budget:
                    break
                z_new, res_new = legacy_local_improve(pop[idx], data, rng, ev, step=0.10, tries=2)
                pop[idx] = z_new
                fit[idx] = res_new["objective"]
    archive = sorted(ev.archive, key=lambda r: r["objective"])[:80]
    ev.elite_archive = archive
    return ev


def legacy_select_topological_elite(archive, data, tol=1.03):
    best_obj = min(r["objective"] for r in archive)
    cand = [r for r in archive if r["objective"] <= best_obj * tol]
    best = None
    for r in cand:
        topo = scenario_topology18(r["x"], data)
        frag = topo_fragility_from_topo(topo)
        area = landscape_area(topo["h1"], 3)
        if best is None or (frag, area, r["objective"]) < (
            best["topo_fragility"],
            best["landscape_area"],
            best["objective"],
        ):
            rr = dict(r)
            rr["topo"] = topo
            rr["topo_fragility"] = frag
            rr["landscape_area"] = area
            best = rr
    return best


def legacy_run_fho_with_tfho(data, seed=1, budget=600, pop_size=24, tol=1.03):
    ev = legacy_run_fho(data, seed, budget, pop_size)
    tfho = legacy_select_topological_elite(ev.elite_archive, data, tol)
    return ev, tfho


# ====================================================================================
# 3. Bounded redistribution, objective evaluation and the four independent searches
# ====================================================================================


DEFAULT = np.array([0.36, 0.34, 0.30, 10, 8, 14, 11, 6, 4])
NAMES = [
    "cost",
    "vulnerability",
    "environment",
    "withdrawal",
    "budget",
    "floor",
    "quality",
    "aquifer",
    "reuse",
]


def case(scenario, variant="original"):
    """Retain the monthly generator and apply only explicitly labelled scenario checks."""
    d = build_case_data(scenario, True, 42)
    d["compatibility"] = COMPATIBILITY.copy()
    if variant == "single":
        if scenario != "compound":
            raise ValueError("Only compound has two import factors")
        d["A"][3, 2:5] /= 1.08
        d["L"] = d["A"] * CAP_FACTOR
    elif variant == "segregated":
        d["compatibility"][2, [0, 3]] = 0.0
    elif variant != "original":
        raise ValueError(variant)
    d["weights"] = DEFAULT.copy()
    d["templates"] = {}
    for mode in ["balanced", "cost", "risk", "reuse"]:
        R, C, A = d["R"], d["C"], d["A"]
        if mode == "cost":
            a = 1 / (C + 1e-6)
        elif mode == "risk":
            a = np.clip(1.05 - R, 0.05, None)
        elif mode == "reuse":
            a = np.clip(1 - R, 0.05, None) / (C + 1e-6)
        else:
            a = np.clip(1.05 - R, 0.05, None) / (C + 1e-6) * (A / A.max(axis=0)) ** 0.4
        sc = np.repeat(a[:, None, :], 5, axis=1)
        if mode in ("reuse", "balanced"):
            sc[2, [1, 4]] *= 1.5 if mode == "reuse" else 1.35
        if mode == "balanced":
            sc[3, [0, 3]] *= 1.15
            sc[1, [0, 3]] *= 1.10
        d["templates"][mode] = sc * d["compatibility"][:, :, None]
    return d


def pack(d):
    arr = np.concatenate(
        [
            d[k].ravel()
            for k in [
                "A",
                "D",
                "R",
                "C",
                "L",
                "compatibility",
                "quality_limits",
                "min_coverage",
                "budget",
            ]
        ]
        + [[d["annual_gw_cap"], d["reuse_min_share"]], d["weights"]]
    )
    assert arr.shape == (173,) and np.all(np.isfinite(arr))
    return np.ascontiguousarray(arr, dtype=float)


def heuristic_candidate(data, mode, rng):
    noise = rng.normal(size=(6, 5, 4)).transpose(2, 1, 0)
    z = np.maximum(1e-4, data["templates"][mode] * (1 + 0.08 * noise))
    return ((z - z.min()) / (z.max() - z.min() + 1e-9)).ravel()


def decode_preferences(z, data):
    A, D, U = data["A"], data["D"], data["compatibility"]
    S, T = A.shape
    J = D.shape[0]
    pref = np.asarray(z, dtype=float).reshape(S, J, T)
    pref = np.clip(pref, 1e-6, None)
    x = np.zeros((S, J, T), dtype=float)
    for t in range(T):
        for j in range(J):
            w = pref[:, j, t] * U[:, j] + 1e-9
            x[:, j, t] = D[j, t] * w / w.sum()
            max_alloc = U[:, j] * D[j, t]
            x[:, j, t] = np.minimum(x[:, j, t], max_alloc)
            if x[:, j, t].sum() < D[j, t]:
                rem = D[j, t] - x[:, j, t].sum()
                resid = np.maximum(0, max_alloc - x[:, j, t])
                if resid.sum() > 0:
                    x[:, j, t] += min(rem, resid.sum()) * resid / resid.sum()
        src_use = x[:, :, t].sum(axis=1)
        for s in range(S):
            if src_use[s] > A[s, t]:
                x[s, :, t] *= A[s, t] / src_use[s]
        for _ in range(3):
            deficits = np.maximum(0, D[:, t] - x[:, :, t].sum(axis=0))
            slacks = np.maximum(0, A[:, t] - x[:, :, t].sum(axis=1))
            if deficits.sum() < 1e-8 or slacks.sum() < 1e-8:
                break
            for j in data["priority_order"]:
                deficit = deficits[j]
                if deficit <= 1e-8:
                    continue
                desir = pref[:, j, t] * U[:, j]
                capacity = np.minimum(slacks, U[:, j] * D[j, t] - x[:, j, t])
                capacity = np.maximum(0, capacity)
                if capacity.sum() <= 1e-8:
                    continue
                w = desir * capacity + 1e-12
                add = deficit * w / w.sum()
                add = np.minimum(add, capacity)
                if add.sum() < deficit and capacity.sum() > add.sum():
                    rem = deficit - add.sum()
                    resid = np.maximum(0, capacity - add)
                    if resid.sum() > 0:
                        add += min(rem, resid.sum()) * resid / resid.sum()
                x[:, j, t] += add
                slacks -= add
        for s in range(S):
            su = x[s, :, t].sum()
            if su > A[s, t]:
                x[s, :, t] *= A[s, t] / su
        for j in range(J):
            dj = x[:, j, t].sum()
            if dj > D[j, t]:
                x[:, j, t] *= D[j, t] / dj
    return x


def evaluate_primary(x, data):
    A, D, R, C, L = data["A"], data["D"], data["R"], data["C"], data["L"]
    S, J, T = x.shape
    direct_cost = float((x * C[:, None, :]).sum())
    max_cost = float((D.sum(axis=0) * C.max(axis=0)).sum())
    cost_norm = direct_cost / max_cost

    supplied = x.sum(axis=0)
    coverage = supplied / np.maximum(D, 1e-9)
    shortage = np.maximum(0, 1 - coverage)
    shares = x / np.maximum(supplied[None, :, :], 1e-9)
    hhi = (shares**2).sum(axis=0)
    stress = x.sum(axis=1) / np.maximum(A, 1e-9)
    vulnerability = (
        0.56 * shortage.mean()
        + 0.24 * ((hhi - 1 / S) / (1 - 1 / S)).mean()
        + 0.20 * np.minimum(stress, 1.5).mean()
    )

    delivered_risk = (x * R[:, None, :]).sum(axis=0) / np.maximum(supplied, 1e-9)
    risk_ratio = delivered_risk / data["quality_limits"][:, None]
    pressure = x.sum(axis=1) / np.maximum(L, 1e-9)
    environment = 0.58 * np.average(
        np.minimum(risk_ratio, 2.0), weights=np.maximum(supplied, 1e-9)
    ) + 0.42 * np.mean(np.minimum(pressure, 2.0))
    environment /= 2.0

    penalty = 0.0
    vio = {}

    env_ex = np.maximum(0, x.sum(axis=1) - L)
    vio["env_cap"] = float(env_ex.sum() / np.maximum(L.sum(), 1e-9))
    penalty += data["weights"][3] * float(np.mean((env_ex / np.maximum(L, 1e-9)) ** 2))

    period_cost = (x * C[:, None, :]).sum(axis=(0, 1))
    budget_ex = np.maximum(0, period_cost - data["budget"])
    vio["budget"] = float(budget_ex.sum() / np.maximum(data["budget"].sum(), 1e-9))
    penalty += data["weights"][4] * float(np.mean((budget_ex / np.maximum(data["budget"], 1e-9)) ** 2))

    cov_floor_ex = np.maximum(0, data["min_coverage"][:, None] - coverage)
    vio["coverage_floor"] = float(cov_floor_ex.mean())
    penalty += data["weights"][5] * float(np.mean(cov_floor_ex**2))

    qual_ex = np.maximum(0, delivered_risk - data["quality_limits"][:, None])
    vio["quality"] = float((qual_ex / np.maximum(data["quality_limits"][:, None], 1e-9)).mean())
    penalty += data["weights"][6] * float(
        np.mean((qual_ex / np.maximum(data["quality_limits"][:, None], 1e-9)) ** 2)
    )

    gw_use = float(x[1].sum())
    gw_ex = max(0.0, gw_use - float(data["annual_gw_cap"]))
    vio["gw_annual"] = gw_ex / max(float(data["annual_gw_cap"]), 1e-9)
    penalty += data["weights"][7] * (gw_ex / max(float(data["annual_gw_cap"]), 1e-9)) ** 2

    np_served = float(x[:, data["nonpotable_idx"], :].sum())
    reuse_share = float(x[2, data["nonpotable_idx"], :].sum() / max(np_served, 1e-9))
    reuse_ex = max(0.0, data["reuse_min_share"] - reuse_share)
    vio["reuse_min_share"] = reuse_ex / max(float(data["reuse_min_share"]), 1e-9)
    penalty += data["weights"][8] * (reuse_ex / max(float(data["reuse_min_share"]), 1e-9)) ** 2

    objective = np.dot(data["weights"][:3], [cost_norm, vulnerability, environment]) + penalty

    return {
        "objective": float(objective),
        "direct_cost": direct_cost,
        "cost_norm": float(cost_norm),
        "vulnerability": float(vulnerability),
        "environment": float(environment),
        "penalty": float(penalty),
        "coverage_mean": float(coverage.mean()),
        "shortage_ratio": float(shortage.mean()),
        "hhi_mean": float(hhi.mean()),
        "pressure_mean": float(pressure.mean()),
        "quality_ratio_mean": float(risk_ratio.mean()),
        "reuse_share": reuse_share,
        "gw_use": gw_use,
        "period_cost": period_cost,
        "coverage": coverage,
        "delivered_risk": delivered_risk,
        "violations": vio,
        "x": x,
    }


@njit(inline="always")
def _allocation_square(value):
    """Use multiplication to match the reference evaluator without fast math."""
    return value * value


@njit(nogil=True)
def allocation_kernel(z, packed, x):
    """Decode 120 preferences, fill x[source, sector, period] and return F.

    Scalar sums preserve the operation order of the reference evaluator. The
    four sources, five sectors and six periods here are fixed by the study.
    The NumPy version of the decoder provides an independent cross-check.
    """
    # These slices are views. Their order must match pack().
    available = packed[0:24]
    demand = packed[24:54]
    risk = packed[54:78]
    unit_cost = packed[78:102]
    limits = packed[102:126]
    compatibility = packed[126:146]
    quality_limit = packed[146:151]
    coverage_floor = packed[151:156]
    budget = packed[156:162]
    aquifer_cap, reuse_floor = packed[162], packed[163]
    weights = packed[164:173]

    total_cost = cost_bound = shortage = concentration = stress = 0.0
    weighted_risk = pressure = delivered = 0.0
    aquifer_use = nonpotable = reclaimed = 0.0
    cap_error = budget_error = floor_error = quality_error = 0.0

    # Allocate working arrays once and reuse them over the six periods.
    volume = np.empty((4, 5))
    preference = np.empty((4, 5))
    supply = np.empty(4)
    requested = np.empty(5)
    deficit = np.empty(5)
    slack = np.empty(4)
    share = np.empty(4)
    capacity = np.empty(4)
    addition = np.empty(4)

    for t in range(6):
        cost = highest_cost = total_demand = 0.0
        for s in range(4):
            supply[s] = 0.0

        # Split each sector's demand under its source-specific upper bounds.
        for j in range(5):
            requested[j] = demand[6 * j + t]
            remaining = requested[j]
            total_demand += requested[j]
            share_sum = residual = 0.0
            for s in range(4):
                cell = 5 * s + j
                preference[s, j] = max(1e-6, z[6 * cell + t]) * compatibility[cell]
                share[s] = preference[s, j] + 1e-9
                share_sum += share[s]
            for s in range(4):
                limit = compatibility[5 * s + j] * requested[j]
                volume[s, j] = min(limit, requested[j] * share[s] / share_sum)
                remaining -= volume[s, j]
                capacity[s] = max(limit - volume[s, j], 0.0)
                residual += capacity[s]
            for s in range(4):
                if residual > 0.0 and remaining > 0.0:
                    volume[s, j] += min(remaining, residual) * capacity[s] / residual
                supply[s] += volume[s, j]

        for s in range(4):
            if supply[s] > available[6 * s + t]:
                ratio = available[6 * s + t] / supply[s]
                for j in range(5):
                    volume[s, j] *= ratio

        # Reallocate unused supply, respecting the priority order and joint
        # capacity. Any unmet demand beyond that capacity stays unserved.
        for _ in range(3):
            total_deficit = total_slack = 0.0
            for j in range(5):
                amount = 0.0
                for s in range(4):
                    amount += volume[s, j]
                deficit[j] = max(requested[j] - amount, 0.0)
                total_deficit += deficit[j]
            for s in range(4):
                amount = 0.0
                for j in range(5):
                    amount += volume[s, j]
                slack[s] = max(available[6 * s + t] - amount, 0.0)
                total_slack += slack[s]
            if total_deficit < 1e-8 or total_slack < 1e-8:
                break
            for j in (0, 3, 2, 1, 4):
                if deficit[j] <= 1e-8:
                    continue
                share_sum = capacity_sum = added = residual = 0.0
                for s in range(4):
                    limit = compatibility[5 * s + j] * requested[j]
                    capacity[s] = max(min(slack[s], limit - volume[s, j]), 0.0)
                    capacity_sum += capacity[s]
                    share[s] = preference[s, j] * capacity[s] + 1e-12
                    share_sum += share[s]
                if capacity_sum <= 1e-8:
                    continue
                for s in range(4):
                    addition[s] = min(deficit[j] * share[s] / share_sum, capacity[s])
                    added += addition[s]
                    residual += max(capacity[s] - addition[s], 0.0)
                extra = min(max(deficit[j] - added, 0.0), residual)
                for s in range(4):
                    if residual > 0.0:
                        addition[s] += extra * max(capacity[s] - addition[s], 0.0) / residual
                    volume[s, j] += addition[s]
                    slack[s] -= addition[s]

        # Correct roundoff before reporting the hard bounds and penalties.
        for s in range(4):
            amount = 0.0
            for j in range(5):
                amount += volume[s, j]
            if amount > available[6 * s + t]:
                ratio = available[6 * s + t] / amount
                for j in range(5):
                    volume[s, j] *= ratio
            supply[s] = 0.0

        for j in range(5):
            amount = hhi = risk_load = 0.0
            for s in range(4):
                amount += volume[s, j]
            if amount > requested[j]:
                ratio = requested[j] / amount
                for s in range(4):
                    volume[s, j] *= ratio
                amount = requested[j]
            coverage = amount / requested[j]
            shortage += max(1.0 - coverage, 0.0)
            floor_error += _allocation_square(max(coverage_floor[j] - coverage, 0.0))
            denominator = max(amount, 1e-9)
            for s in range(4):
                value = volume[s, j]
                i = 6 * s + t
                if not (-1e-7 <= value <= compatibility[5 * s + j] * requested[j] + 1e-7):
                    return np.nan
                x[s, j, t] = value
                cost += unit_cost[i] * value
                supply[s] += value
                hhi += _allocation_square(value / denominator)
                risk_load += risk[i] * value
                if j == 1 or j == 4:
                    nonpotable += value
                    if s == 2:
                        reclaimed += value
            concentration += (hhi - 0.25) / 0.75
            risk_ratio = risk_load / denominator / quality_limit[j]
            quality_error += _allocation_square(max(risk_ratio - 1.0, 0.0))
            weighted_risk += min(risk_ratio, 2.0) * denominator
            delivered += denominator

        for s in range(4):
            i = 6 * s + t
            if supply[s] > available[i] + 1e-7:
                return np.nan
            highest_cost = max(highest_cost, unit_cost[i])
            stress += min(supply[s] / available[i], 1.5)
            pressure += min(supply[s] / limits[i], 2.0)
            cap_error += _allocation_square(max(supply[s] / limits[i] - 1.0, 0.0))
        aquifer_use += supply[1]
        total_cost += cost
        cost_bound += highest_cost * total_demand
        budget_error += _allocation_square(max(cost / budget[t] - 1.0, 0.0))

    return (
        weights[0] * total_cost / cost_bound
        + weights[1] * (0.56 * shortage / 30 + 0.24 * concentration / 30 + 0.20 * stress / 24)
        + weights[2] * (0.58 * weighted_risk / delivered + 0.42 * pressure / 24) / 2
        + weights[3] * cap_error / 24
        + weights[4] * budget_error / 6
        + weights[5] * floor_error / 30
        + weights[6] * quality_error / 30
        + weights[7] * _allocation_square(max(aquifer_use / aquifer_cap - 1.0, 0.0))
        + weights[8] * _allocation_square(max(1.0 - reclaimed / max(nonpotable, 1e-9) / reuse_floor, 0.0))
    )


class Evaluator:
    """Store scores and volumes for every charged call, including rejected trials."""

    def __init__(self, data, budget):
        self.data = data
        self.budget = budget
        self.constants = pack(data)
        self.volumes = np.empty((budget, 4, 5, 6))
        self.scores = np.empty(budget)
        self.evals = 0

    def evaluate(self, z):
        k = self.evals
        if k >= self.budget:
            raise ValueError("Objective budget exhausted")
        z = np.ascontiguousarray(z, dtype=np.float64).reshape(-1)
        if z.size != 120:
            raise ValueError("Expected 120 preferences")
        y = allocation_kernel(z, self.constants, self.volumes[k])
        if not np.isfinite(y):
            raise ArithmeticError("Non-finite score or capacity error")
        self.scores[k] = y
        self.evals += 1
        return {"objective": y}


def run_ms(data, seed, budget, pop_size):
    """Multistart search cycling through four templates in blocks of eight."""
    rng = np.random.default_rng(seed)
    ev = Evaluator(data, budget)
    for k in range(budget):
        mode = ["balanced", "cost", "risk", "reuse"][(k // 8) % 4]
        z = heuristic_candidate(data, mode, rng)
        ev.evaluate(np.clip(z + rng.normal(0, 0.04, 120), 0, 1))
    return ev


def run_de(data, seed=1, budget=600, pop_size=24):
    """Differential evolution with an immediate update and parameter refresh."""
    rng = np.random.default_rng(seed)
    d = data["A"].shape[0] * data["D"].shape[0] * data["A"].shape[1]
    ev = Evaluator(data, budget)
    pop = []
    fit = []
    heur_modes = ["balanced", "cost", "risk", "reuse"]
    for i in range(pop_size):
        if i < len(heur_modes):
            z = heuristic_candidate(data, heur_modes[i], rng)
            z = np.clip(z + rng.normal(0, 0.05, size=d), 0, 1)
        else:
            z = rng.random(d)
        res = ev.evaluate(z)
        pop.append(z)
        fit.append(res["objective"])
        if ev.evals >= budget:
            break
    pop = np.array(pop)
    fit = np.array(fit)
    F = 0.65
    CR = 0.85
    gen = 0
    while ev.evals < budget:
        for i in range(len(pop)):
            if ev.evals >= budget:
                break
            ids = [idx for idx in range(len(pop)) if idx != i]
            a, b, c = pop[rng.choice(ids, 3, replace=False)]
            mutant = np.clip(a + F * (b - c), 0, 1)
            mask = rng.random(d) < CR
            mask[rng.integers(d)] = True
            trial = np.where(mask, mutant, pop[i])
            res = ev.evaluate(trial)
            if res["objective"] < fit[i]:
                pop[i] = trial
                fit[i] = res["objective"]
        gen += 1
        if gen % 10 == 0:
            F = 0.55 + 0.25 * rng.random()
            CR = 0.75 + 0.20 * rng.random()
    return ev


def run_ga(data, seed=1, budget=600, pop_size=24):
    """Rank selection, elitism, crossover and Gaussian mutation."""
    rng = np.random.default_rng(seed)
    d = data["A"].shape[0] * data["D"].shape[0] * data["A"].shape[1]
    ev = Evaluator(data, budget)
    pop = []
    fit = []
    heur_modes = ["balanced", "cost", "risk", "reuse"]
    for i in range(pop_size):
        if i < len(heur_modes):
            z = heuristic_candidate(data, heur_modes[i], rng)
            z = np.clip(z + rng.normal(0, 0.05, size=d), 0, 1)
        else:
            z = rng.random(d)
        res = ev.evaluate(z)
        pop.append(z)
        fit.append(res["objective"])
        if ev.evals >= budget:
            break
    pop = np.array(pop)
    fit = np.array(fit)
    while ev.evals < budget:
        ranks = np.argsort(np.argsort(fit))
        sel_prob = (len(fit) - ranks) / (len(fit) * (len(fit) + 1) / 2)
        new_pop = []
        elite_idx = np.argsort(fit)[:2]
        new_pop.extend(pop[elite_idx])
        while len(new_pop) < len(pop) and ev.evals < budget:
            p1, p2 = pop[rng.choice(len(pop), 2, replace=False, p=sel_prob)]
            cut = rng.integers(1, d - 1)
            child = np.r_[p1[:cut], p2[cut:]]
            mut_mask = rng.random(d) < 0.08
            child[mut_mask] = np.clip(child[mut_mask] + rng.normal(0, 0.18, mut_mask.sum()), 0, 1)
            if rng.random() < 0.25:
                child = 0.85 * child + 0.15 * heuristic_candidate(data, "balanced", rng)
                child = np.clip(child, 0, 1)
            new_pop.append(child)
        pop = np.array(new_pop[: len(pop)])
        fit = np.array([ev.evaluate(ind)["objective"] for ind in pop[: budget - ev.evals]])
    return ev


def local_improve(z, data, rng, ev, step=0.12, tries=2):
    best_z = z.copy()
    best = ev.evaluate(best_z)
    for _ in range(tries):
        if ev.evals >= ev.budget:
            break
        cand = np.clip(best_z + rng.normal(0, step, size=best_z.size), 0, 1)
        res = ev.evaluate(cand)
        if res["objective"] < best["objective"]:
            best = res
            best_z = cand
            step *= 0.85
        else:
            step *= 0.92
    return best_z, best


def run_fho(data, seed=1, budget=600, pop_size=24):
    """Fuzzy hybrid search with bounded local refinement every eight generations."""
    rng = np.random.default_rng(seed)
    d = data["A"].shape[0] * data["D"].shape[0] * data["A"].shape[1]
    ev = Evaluator(data, budget)
    pop = []
    fit = []
    modes = ["balanced", "cost", "risk", "reuse"]
    for i in range(pop_size):
        mode = modes[i % len(modes)]
        base = heuristic_candidate(data, mode, rng)
        noise = rng.normal(0, 0.07 if i < len(modes) else 0.18, size=d)
        z = np.clip(base + noise, 0, 1) if i < pop_size // 2 else rng.random(d)
        res = ev.evaluate(z)
        pop.append(z)
        fit.append(res["objective"])
        if ev.evals >= budget:
            break
    pop = np.array(pop)
    fit = np.array(fit)
    gen = 0
    while ev.evals < budget:
        order = np.argsort(fit)
        pop = pop[order]
        fit = fit[order]
        elite = pop[: max(4, len(pop) // 4)]
        new_pop = [elite[0].copy(), elite[1].copy()]
        while len(new_pop) < len(pop) and ev.evals < budget:
            u = rng.random()
            if u < 0.40:
                ids = rng.choice(len(elite), 3, replace=False)
                a, b, c = elite[ids]
                cand = np.clip(a + 0.62 * (b - c) + rng.normal(0, 0.03, size=d), 0, 1)
            elif u < 0.75:
                p1, p2 = elite[rng.choice(len(elite), 2, replace=False)]
                alpha = rng.random()
                cand = np.clip(alpha * p1 + (1 - alpha) * p2 + rng.normal(0, 0.04, size=d), 0, 1)
            else:
                cand = np.clip(
                    0.75 * heuristic_candidate(data, "balanced", rng) + 0.25 * rng.random(d), 0, 1
                )
            if rng.random() < 0.30:
                cand = np.clip(cand + rng.normal(0, 0.12, size=d), 0, 1)
            new_pop.append(cand)
        pop = np.array(new_pop[: len(pop)])
        fit = np.zeros(len(pop))
        for i in range(len(pop)):
            if ev.evals >= budget:
                break
            res = ev.evaluate(pop[i])
            fit[i] = res["objective"]
        gen += 1
        if gen % 8 == 0:
            top_ids = np.argsort(fit)[:2]
            for idx in top_ids:
                if ev.evals >= budget:
                    break
                z_new, res_new = local_improve(pop[idx], data, rng, ev, step=0.10, tries=2)
                pop[idx] = z_new
                fit[idx] = res_new["objective"]
    return ev


def search(data, method, seed, budget=600, pop=24):
    if budget < pop or pop < 8:
        raise ValueError("Budget or population too small")
    fn = {"MS": run_ms, "DE": run_de, "GA": run_ga, "FHO": run_fho}[method]
    t = time.perf_counter()
    ev = fn(data, seed, budget, pop)
    elapsed = time.perf_counter() - t
    assert ev.evals == budget
    return ev, elapsed


def top(ev, budget, n):
    """Return the first n distinct allocations within the specified call budget."""
    idx = []
    seen = set()
    for i in np.argsort(ev.scores[:budget], kind="stable"):
        # Collapse numerically identical decisions, retaining the best encountered.
        key = ev.volumes[i].round(8).tobytes()
        if key in seen:
            continue
        idx.append(i)
        seen.add(key)
        if len(idx) >= n:
            break
    return ev.scores[idx], ev.volumes[idx]


# ====================================================================================
# 4. Vietoris–Rips persistence, landscape integrals and independent numerical tests
# ====================================================================================


@njit(nogil=True)
def _persistence_area(bars, count, grid):
    """Trapezoidal integral of the top three tent heights over the grid."""
    if count == 0:
        return 0.0
    upper = max(1.0e-6, 1.05 * bars[count - 1, 1])
    step = upper / (grid - 1)
    integral = previous = previous_x = 0.0
    for j in range(1, grid):
        x = upper if j == grid - 1 else j * step
        first = second = third = 0.0
        for i in range(count):
            height = min(x - bars[i, 0], bars[i, 1] - x)
            if height > first:
                third, second, first = second, first, height
            elif height > second:
                third, second = second, height
            elif height > third:
                third = height
        value = first + second + third
        integral += (value + previous) * (x - previous_x) / 2.0
        previous_x, previous = x, value
    return integral


@njit(nogil=True)
def _persistence_root(parent, vertex):
    """Find the connected component representative, shortening the path."""
    while parent[vertex] != vertex:
        parent[vertex] = parent[parent[vertex]]
        vertex = parent[vertex]
    return vertex


@njit(nogil=True)
def _persistence_lengths(points, left, right, lengths):
    """Euclidean distances in the original eight-lane summation order."""
    width = points.shape[1]
    stop = width - width % 8
    lanes = np.empty(8)
    diameter = 0.0
    for i in range(len(lengths)):
        u, v = left[i], right[i]
        total = 0.0
        if stop:
            lanes[:] = 0.0
            for start in range(0, stop, 8):
                for k in range(8):
                    delta = points[u, start + k] - points[v, start + k]
                    lanes[k] += delta * delta
            total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + (
                (lanes[4] + lanes[5]) + (lanes[6] + lanes[7])
            )
        for j in range(stop, width):
            delta = points[u, j] - points[v, j]
            total += delta * delta
        distance = math.sqrt(total)
        if not math.isfinite(distance):
            raise ValueError("Euclidean distance overflow.")
        lengths[i] = distance
        diameter = max(diameter, distance)
    return diameter


@njit(nogil=True)
def topology_kernel(clouds, grid, cutoff, endpoints, counts):
    """Vietoris–Rips persistence through dimension one over the two-element field.

    Each row contains phi, landscape area and total finite H0 and H1 persistence.
    For one cloud, optional buffers return finite H1 bars and censoring counts.
    Pass empty arrays for batch evaluation. No state persists between runs.
    """
    batch_size, n, width = clouds.shape
    if n < 1 or n > 18 or width < 1 or grid < 2 or cutoff < 0:
        raise ValueError("Expected 1 to 18 vertices, positive width and a valid filtration.")
    save_bars = counts.size > 0 or endpoints.size > 0
    if save_bars and (batch_size != 1 or endpoints.size < 128 or counts.size < 2):
        raise ValueError("Use a single cloud and buffers for 64 pairs and two counts.")
    tiny = 1.0e-9
    n_edges = n * (n - 1) // 2
    out = np.empty((batch_size, 4))
    lengths = np.empty(n_edges)
    left = np.empty(n_edges, dtype=np.int64)
    right = np.empty(n_edges, dtype=np.int64)
    edge_number = 0
    for u in range(n):
        for v in range(u + 1, n):
            left[edge_number], right[edge_number] = u, v
            edge_number += 1

    # Edges without an earlier common neighbour form a triangle-free graph.
    # At n=18 at most 81 edges qualify. Removing the 17 forest edges leaves
    # at most 64 cycle births, so a single unsigned word stores each column.
    parent = np.empty(n, dtype=np.int64)
    neighbours = np.empty(n, dtype=np.int64)
    edge_class = np.empty((n, n), dtype=np.uint64)
    relation = np.empty(64, dtype=np.uint64)
    birth = np.empty(64)
    bars = np.empty((64, 2))
    for row in range(batch_size):
        diameter = _persistence_lengths(clouds[row], left, right, lengths)
        for vertex in range(n):
            parent[vertex] = vertex
        neighbours[:] = 0
        edge_class[:, :] = 0
        relation[:] = 0
        births = live = finite = 0
        p0 = p1 = 0.0
        # The input order is lexicographic in (u, v). Stable sorting therefore
        # breaks distance ties in exactly that order, before normalization.
        for i in np.argsort(lengths, kind="mergesort"):
            u, v = left[i], right[i]
            level = lengths[i] / diameter if diameter > 0 else 0.0
            if level > cutoff:
                break
            common = neighbours[u] & neighbours[v]
            neighbours[u] |= 1 << v
            neighbours[v] |= 1 << u
            if common == 0:
                ru = _persistence_root(parent, u)
                rv = _persistence_root(parent, v)
                if ru != rv:
                    parent[rv] = ru
                    if level > tiny:
                        p0 += level
                else:
                    if births >= 64:
                        raise ArithmeticError("Exceeded the cycle bound for 18 vertices.")
                    birth[births] = level
                    bit = np.uint64(1) << np.uint64(births)
                    edge_class[u, v] = edge_class[v, u] = bit
                    births += 1
                    live += 1
                continue

            # Every triangle enters with its last edge. Its first common
            # neighbour determines this edge's class by the triangle relation.
            k = 0
            while (common & (1 << k)) == 0:
                k += 1
            common &= common - 1
            edge = edge_class[u, k] ^ edge_class[v, k]
            edge_class[u, v] = edge_class[v, u] = edge
            # Additional triangles give relations. Eliminate the most recent
            # birth first, discarding bars of numerical length at most tiny.
            while common and live:
                k += 1
                while (common & (1 << k)) == 0:
                    k += 1
                common &= common - 1
                column = edge ^ edge_class[u, k] ^ edge_class[v, k]
                while column != 0:
                    pivot = births - 1
                    while (column >> np.uint64(pivot)) == 0:
                        pivot -= 1
                    if relation[pivot] != 0:
                        column ^= relation[pivot]
                    else:
                        relation[pivot] = column
                        live -= 1
                        if level > birth[pivot] + tiny:
                            bars[finite, 0] = birth[pivot]
                            bars[finite, 1] = level
                            finite += 1
                            p1 += level - birth[pivot]
                        break
        if save_bars:
            counts[0], counts[1] = finite, live
            for j in range(finite):
                endpoints.flat[2 * j] = bars[j, 0]
                endpoints.flat[2 * j + 1] = bars[j, 1]
        out[row, 0] = 100.0 * p1 / (p0 + tiny)
        out[row, 1] = _persistence_area(bars, finite, grid)
        out[row, 2] = p0
        out[row, 3] = p1
    return out


def _validate(points, ndim, grid, cutoff):
    if not isinstance(grid, (int, np.integer)) or not 2 <= grid < 2**31:
        raise ValueError("grid must be an integer of at least two nodes.")
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff must be finite and nonnegative.")
    data = np.ascontiguousarray(points, dtype=np.float64)
    if data.ndim != ndim or not 1 <= data.shape[-1] <= 100000 or data.shape[-2] < 1:
        raise ValueError("Expected a nonempty 2D point cloud or 3D batch of clouds.")
    if not np.isfinite(data).all():
        raise ValueError("Coordinates must be finite.")
    return data


def simplex_reference(points, grid, cutoff):
    """Independent check using explicit boundaries for all edges and triangles."""
    distances = pairwise_distance(points)
    diameter = distances.max()
    if not np.isfinite(diameter):
        raise ValueError("Euclidean distance overflow.")
    if diameter > 0:
        distances /= diameter
    _, bars, essential = vr_persistence_h0_h1(distances)
    finite = [[(b, d) for b, d in bars[k] if d <= cutoff and d > b + _TINY] for k in (0, 1)]
    p0, p1 = [float(sum(d - b for b, d in group)) for group in finite]
    active = sum(b <= cutoff < d for b, d in bars[1] + essential[1])
    upper = max(1.05 * max((d for _, d in finite[1]), default=1.0), 1e-6)
    xs = np.linspace(0.0, upper, grid)
    _, levels = persistence_landscape(finite[1], xs, k_max=3)
    area = float(np.trapezoid(levels.sum(axis=0), xs))
    return dict(phi=100 * p1 / (p0 + _TINY), area=area, p0=p0, p1=p1, h1=finite[1], censored=active)


def topology_one(points, grid=300, cutoff=1.0):
    """Describe one cloud. Finite-bar statistics exclude right-censored intervals."""
    points = _validate(points, 2, grid, cutoff)
    if points.shape[0] > 18:
        return simplex_reference(points, grid, cutoff)
    endpoints = np.empty((64, 2))
    counts = np.empty(2, dtype=np.int64)
    phi, area, p0, p1 = topology_kernel(points[None, ...], int(grid), float(cutoff), endpoints, counts)[0]
    return dict(
        phi=float(phi),
        area=float(area),
        p0=float(p0),
        p1=float(p1),
        h1=[(float(b), float(d)) for b, d in endpoints[: counts[0]]],
        censored=int(counts[1]),
    )


def topology_batch(points_3d, grid=300, cutoff=1.0):
    """Return an (n, 4) array with phi, landscape area, Pi_0, Pi_1 per cloud."""
    clouds = _validate(points_3d, 3, grid, cutoff)
    if clouds.shape[1] <= 18:
        return topology_kernel(
            clouds, int(grid), float(cutoff), np.empty((0, 2)), np.empty(0, dtype=np.int64)
        )
    out = np.empty((len(clouds), 4))
    for i, points in enumerate(clouds):
        result = simplex_reference(points, grid, cutoff)
        out[i] = [result[key] for key in ("phi", "area", "p0", "p1")]
    return out


def validate_model():
    rng = np.random.default_rng(173)
    dx = dy = 0.0
    n = 0
    for sc in ["compound", "pollution", "baseline"]:
        for mode in ["original", "segregated"]:
            d = case(sc, mode)
            d["weights"] *= rng.uniform(0.8, 1.2, 9)
            ev = Evaluator(d, 34)
            for z in [np.zeros(120), np.ones(120), *rng.random((32, 120))]:
                f = ev.evaluate(z)["objective"]
                x = decode_preferences(z, d)
                dx = max(dx, np.max(abs(x - ev.volumes[ev.evals - 1])))
                dy = max(dy, abs(evaluate_primary(x, d)["objective"] - f))
                n += 1
    for meth in ["MS", "DE", "GA", "FHO"]:
        for budget in [200, 217]:
            ev, _ = search(d, meth, 12, budget, 24)
            assert len(ev.scores) == ev.evals == budget
    assert dx < 1e-7 and dy < 1e-10
    return dict(
        checked=n,
        native=not numba.config.DISABLE_JIT,
        backend=BACKEND,
        max_allocation_difference=float(dx),
        max_objective_difference=float(dy),
        budget_checks=8,
    )


def validate_topology():
    rng = np.random.default_rng(33419)
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    full = topology_one(square)
    np.testing.assert_allclose(full["h1"], [[1 / math.sqrt(2), 1]], atol=2e-14)
    np.testing.assert_allclose(full["p0"], 3 / math.sqrt(2), atol=2e-14)
    np.testing.assert_allclose(
        full["area"], (1 - 1 / math.sqrt(2)) ** 2 / 4, rtol=0, atol=(1.05 / 299) ** 2
    )
    middle = topology_one(square, cutoff=0.8)
    if middle["censored"] != 1 or middle["h1"] or middle["area"] != 0:
        raise AssertionError("Expected one right-censored square loop at cutoff 0.8.")
    if topology_one(square, cutoff=0.6)["censored"] != 0:
        raise AssertionError("The square loop cannot be born by cutoff 0.6.")
    if topology_one(np.zeros((18, 9)))["phi"] != 0:
        raise AssertionError("Identical points should produce no positive persistence.")
    # Nine orthogonal simplex vertices in each of two orthogonal spaces.
    # All 81 cross edges appear before internal edges, giving K(9,9).
    simplex = np.eye(9) - np.ones((9, 9)) / 9
    blocks = np.kron(np.eye(2), simplex)
    extreme = topology_one(blocks)
    if len(extreme["h1"]) != 64 or topology_one(blocks, cutoff=0.97)["censored"] != 64:
        raise AssertionError("The complete bipartite example must have 64 loops.")
    example_data = build_case_data("compound", use_fuzzy=True, seed=42)
    preference = legacy_heuristic_candidate(example_data, mode="balanced", rng=rng)
    allocation = legacy_decode_preferences(preference, example_data)
    source = scenario_topology18(allocation, example_data)
    sample = topology_one(source["pts"])
    np.testing.assert_allclose(
        [sample["phi"], sample["area"]],
        [topo_fragility_from_topo(source), landscape_area(source["h1"])],
        rtol=1e-12,
        atol=2e-13,
    )
    records = [square, blocks, np.zeros((18, 9)), np.zeros((1, 2)), source["pts"]]
    for i in range(200):
        n = 18 if i % 3 else rng.integers(2, 18)
        d = rng.choice([2, 4, 7, 8, 9, 11])
        if i % 4 == 0:
            points = rng.integers(0, 3, size=(n, d)).astype(float)
        else:
            points = rng.standard_normal((n, d))
        if i % 5 == 1:
            points[-1] = points[0]
        records.append(points)
    maximum = np.zeros(4)
    keys = ("phi", "area", "p0", "p1")
    for i, points in enumerate(records):
        cutoff = (1.0, 0.8, 0.5, 1.0, 0.37, 0.95)[i % 6]
        grid = (150, 300, 600)[(i // 3) % 3]
        test = topology_one(points, grid=grid, cutoff=cutoff)
        reference = simplex_reference(points, grid, cutoff)
        actual = np.array([test[key] for key in keys])
        expected = np.array([reference[key] for key in keys])
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=2e-13)
        np.testing.assert_allclose(sorted(test["h1"]), sorted(reference["h1"]), rtol=1e-12, atol=2e-13)
        if test["censored"] != reference["censored"]:
            raise AssertionError(f"Censoring mismatch on cloud {i}.")
        rows = topology_batch(np.stack((points, points[::-1])), grid, cutoff)
        np.testing.assert_allclose(rows, np.stack((expected, expected)), rtol=1e-12, atol=2e-13)
        maximum = np.maximum(maximum, np.abs(actual - expected))
    return {
        "backend": BACKEND,
        "status": "pass",
        "random_seed": 33419,
        "comparisons_against_full_simplex_reduction": len(records),
        "maximum_absolute_error": dict(zip(keys, maximum.tolist())),
        "unit_square_h1": full["h1"],
        "square_censored_at_0.8": middle["censored"],
        "bipartite_finite_bars": len(extreme["h1"]),
    }


# ====================================================================================
# 5. Search archives, point clouds and post-selection on the fixed synthetic instance
# ====================================================================================


GROUP = np.array([[1, 0, 0, 1, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 1.0]])


def clouds(X, d):
    """Vectorised version of the original state representation. Group order nested in time."""
    x = np.asarray(X).reshape(-1, 4, 5, 6)
    q = d["quality_limits"]
    D = d["D"]
    groupvol = x.transpose(0, 1, 3, 2) @ GROUP.T  # plan, source, period, group
    delivered = groupvol.sum(1)
    groupdem = D.T @ GROUP.T
    risk = ((x * d["R"][None, :, None, :]).sum(1) / q[None, :, None]).transpose(0, 2, 1) @ GROUP.T
    p = np.empty((len(x), 6, 3, 9))
    p[:, :, :, :4] = groupvol.transpose(0, 2, 3, 1) / np.maximum(delivered[:, :, :, None], 1e-9)
    p[:, :, :, 4] = delivered / groupdem
    p[:, :, :, 5] = 1 - risk / np.maximum(delivered, 1e-9)
    p[:, :, :, 6] = groupdem / groupdem.sum(1, keepdims=True)
    p[:, :, :, 7] = np.arange(6)[:, None] / 5
    p[:, :, :, 8] = np.arange(3) / 2
    return p.reshape(-1, 18, 9)


def violations(X, d):
    """Per-cell positive exceedances. Coverage is fractional, others relative to their bounds."""
    x = np.asarray(X).reshape(-1, 4, 5, 6)
    supplied = x.sum(1)
    used = x.sum(2)
    r = (x * d["R"][None, :, None, :]).sum(1) / np.maximum(supplied, 1e-9)
    qs = d["quality_limits"][:, None]
    u = x[:, 2, [1, 4], :].sum((1, 2)) / np.maximum(supplied[:, [1, 4]].sum((1, 2)), 1e-9)
    v = {
        "withdrawal": used / d["L"] - 1,
        "budget": (x * d["C"][None, :, None, :]).sum((1, 2)) / d["budget"] - 1,
        "floor": d["min_coverage"][:, None] - supplied / d["D"],
        "quality": r / qs - 1,
        "aquifer": used[:, 1].sum(1) / d["annual_gw_cap"] - 1,
        "reuse": 1 - u / d["reuse_min_share"],
    }
    hard = {
        "negative": -x,
        "compatibility": x - d["compatibility"][:, :, None] * d["D"],
        "supply": used - d["A"],
        "demand": supplied - d["D"],
    }
    return {k: np.maximum(0, a.reshape(len(x), -1)) for k, a in {**hard, **v}.items()}


def diagnostics(X, d):
    v = violations(X, d)
    ans = {}
    for k, a in v.items():
        hard = k in ["negative", "compatibility", "supply", "demand"]
        ans[k + "_count"] = (a > (1e-7 if hard else 1e-10)).sum(1)
        ans[k + "_max"] = a.max(1)
        ans[k + "_mean"] = a.mean(1)
        if hard and ans[k + "_count"].max():
            raise ArithmeticError(k)
    return ans


def features(X, d, pts=None, topo=None):
    x = np.asarray(X).reshape(-1, 4, 5, 6)
    pts = clouds(x, d) if pts is None else pts
    P = pts.reshape(-1, 6, 3, 9)[:, :, :, :4]
    T = topology_batch(pts) if topo is None else topo
    cov = x.sum(1) / d["D"]
    reuse = x[:, 2, [1, 4], :].sum((1, 2)) / np.maximum(x[:, :, [1, 4], :].sum((1, 2, 3)), 1e-9)
    return dict(
        phi=T[:, 0],
        area=T[:, 1],
        p0=T[:, 2],
        p1=T[:, 3],
        switches=(np.diff(P.argmax(-1), axis=1) != 0).sum((1, 2)),
        distance=np.linalg.norm(np.diff(P, axis=1), axis=-1).mean((1, 2)),
        coverage=cov.mean((1, 2)),
        reuse=reuse,
        shortage=np.maximum(0, 1 - cov).mean((1, 2)),
        worst=1 - cov.min((1, 2)),
        import_share=x[:, 3].sum((1, 2)) / x.sum((1, 2, 3)),
    )


def pick(f, top):
    """Select by structural index, then landscape area, then objective value."""
    return int(np.lexsort((f, top[:, 1], top[:, 0]))[0])


def study_one(job):
    sc, seed = job
    data = case(sc)
    tag = dict(scenario=sc, seed=seed)
    plans = {}
    main = []
    history = []
    bars = []
    viol = []
    counts = []
    selectors = []
    archives = []
    for method in INDEPENDENT_METHODS:
        ev, elapsed = search(data, method, seed)
        history.extend(
            [(sc, seed, method, i, v) for i, v in enumerate(np.minimum.accumulate(ev.scores), 1)]
        )
        # Every evaluation, including every rejected trial, must respect all hard bounds.
        checks = diagnostics(ev.volumes, data)
        counts.append(
            dict(
                **tag,
                method=method,
                calls=ev.evals,
                **{
                    k: checks[k + "_max"].max() for k in ["negative", "compatibility", "supply", "demand"]
                },
            )
        )
        if method == "FHO":
            tic = time.perf_counter()
            f, x = top(ev, 600, 80)
            n = int(np.sum(f <= 1.03 * f[0]))
            P = clouds(x[:n], data)
            T = topology_batch(P)
            winner = pick(f[:n], T)
            audit = time.perf_counter() - tic
            plans["TFHO"] = (x[winner], elapsed, audit, f[winner])
            f, x = top(ev, 600, 160)
            assert len(f) == 160
            feats = features(x, data)
            frontier = feats["phi"] < np.r_[np.inf, np.minimum.accumulate(feats["phi"])[:-1]]
            for i in range(len(f)):
                archives.append(
                    dict(
                        **tag,
                        rank=i + 1,
                        F=f[i],
                        **{k: v[i] for k, v in feats.items()},
                        pareto=int(frontier[i]),
                        eligible=int(i < n),
                    )
                )
            choices = {
                "FHO": 0,
                "TFHO": winner,
                "Coverage": np.argmax(feats["coverage"][:n]),
                "Reuse": np.argmax(feats["reuse"][:n]),
                "Median": (n - 1) // 2,
                "Random": np.random.default_rng(seed + 235000).integers(n, size=100),
                "Shortfall": np.argmin(feats["worst"][:n]),
            }
            for label, i in choices.items():
                selectors.append(
                    dict(
                        **tag,
                        method=label,
                        eligible=n,
                        rank=(int(i) + 1 if label != "Random" else np.nan),
                        F=f[i].mean(),
                        **{k: v[i].mean() for k, v in feats.items()},
                    )
                )
            np.savez_compressed(OUT / "archives" / f"{sc}_{seed}.npz", x=x, f=f)
        i = int(ev.scores.argmin())
        plans[method] = (ev.volumes[i], elapsed, 0.0, ev.scores[i])
    for method, (vol, elapsed, audit, score) in plans.items():
        r = evaluate_primary(vol, data)
        assert abs(r["objective"] - score) < 1e-10
        rec = features(vol, data)
        c = data
        phi = topology_one(clouds(vol, c)[0])
        assert abs(phi["phi"] - rec["phi"][0]) < 1e-8
        for birth, death in phi["h1"]:
            bars.append(dict(**tag, method=method, birth=birth, death=death, lifetime=death - birth))
        main.append(
            dict(
                **tag,
                method=method,
                F=score,
                **{k: v[0] for k, v in rec.items()},
                **{
                    k: r[k]
                    for k in [
                        "cost_norm",
                        "vulnerability",
                        "environment",
                        "penalty",
                        "direct_cost",
                        "gw_use",
                    ]
                },
                search_s=elapsed,
                audit_s=audit,
                total_s=elapsed + audit,
            )
        )
        viol.append(dict(**tag, method=method, **{k: v[0] for k, v in diagnostics(vol, data).items()}))
    return (
        main,
        history,
        selectors,
        archives,
        bars,
        viol,
        counts,
        {f"{sc}_{seed}_{name}": row[0] for name, row in plans.items()},
    )


def primary_study():
    OUT.mkdir(exist_ok=True)
    (OUT / "archives").mkdir(exist_ok=True)
    rows = [[] for i in range(7)]
    plans = {}
    # Serial timing, with both JIT kernels already compiled.
    for sc in SCENARIOS:
        for s in SEEDS:
            ans = study_one((sc, s))
            for a, b in zip(rows, ans):
                a.extend(b)
            plans.update(ans[-1])
        print("Finished", sc, flush=True)
    for i, (r, name) in enumerate(
        zip(
            rows,
            [
                "main",
                "history",
                "selectors",
                "archive",
                "intervals",
                "violations",
                "hard_constraint_checks",
            ],
        )
    ):
        df = pd.DataFrame(
            r, columns=["scenario", "seed", "method", "evaluation", "F"] if i == 1 else None
        )
        df.to_csv(OUT / (name + ".csv"), index=False)
    np.savez_compressed(OUT / "allocations.npz", **plans)


# ====================================================================================
# 6. Seed-level bootstrap, sign permutations, multiplicity and paired summaries
# ====================================================================================


BOOTSTRAP_DRAWS = 10_000
SIGN_DRAWS = 99_999
BOOTSTRAP_SEED = 260_107
SIGN_SEED = 260_108


def ci(draws: np.ndarray) -> tuple[float, float]:
    """Pointwise two-sided percentile interval, ignoring undefined resamples."""
    valid = draws[np.isfinite(draws)]
    if valid.size < 2:
        return np.nan, np.nan
    low, high = np.quantile(valid, (0.025, 0.975), method="linear")
    return float(low), float(high)


def describe(values: np.ndarray, blocks: np.ndarray) -> dict[str, float]:
    """Sample dispersion and percentile bootstrap intervals for mean and median."""
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected one finite observation for each seed.")
    resamples = values[blocks]
    mean_lo, mean_hi = ci(resamples.mean(axis=1))
    med_lo, med_hi = ci(np.median(resamples, axis=1))
    return {
        "n": len(values),
        "mean": values.mean(),
        "sd": values.std(ddof=1),
        "mean_ci_low": mean_lo,
        "mean_ci_high": mean_hi,
        "median": np.median(values),
        "median_ci_low": med_lo,
        "median_ci_high": med_hi,
        "q25": np.quantile(values, 0.25),
        "q75": np.quantile(values, 0.75),
        "min": values.min(),
        "max": values.max(),
    }


def paired_summary(left: np.ndarray, right: np.ndarray, blocks: np.ndarray) -> dict[str, float]:
    """Differences use left minus right. Relative changes divide by the right mean."""
    delta = left - right
    result = describe(delta, blocks)
    tol = 1e-12 * max(1.0, np.abs(left).max(), np.abs(right).max())
    result.update(
        {
            "left_mean": left.mean(),
            "right_mean": right.mean(),
            "left_below_right": int(np.count_nonzero(delta < -tol)),
            "left_equal_right": int(np.count_nonzero(np.abs(delta) <= tol)),
            "left_above_right": int(np.count_nonzero(delta > tol)),
        }
    )
    den = right.mean()
    ratio = 100 * delta.mean() / den if abs(den) > tol else np.nan
    denominators = right[blocks].mean(axis=1)
    boot_ratio = np.divide(
        100 * delta[blocks].mean(axis=1),
        denominators,
        where=np.abs(denominators) > tol,
        out=np.full(len(blocks), np.nan),
    )
    low, high = ci(boot_ratio)
    result.update(
        {
            "pct_change": ratio,
            "pct_ci_low": low,
            "pct_ci_high": high,
            "pct_valid_resamples": np.isfinite(boot_ratio).sum(),
        }
    )
    return result


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Re-rank each row, including ties created by bootstrap resampling."""
    x_rank = rankdata(x, method="average", axis=1)
    y_rank = rankdata(y, method="average", axis=1)
    x_rank -= x_rank.mean(axis=1, keepdims=True)
    y_rank -= y_rank.mean(axis=1, keepdims=True)
    scale = np.sqrt((x_rank**2).sum(axis=1) * (y_rank**2).sum(axis=1))
    return np.divide(
        (x_rank * y_rank).sum(axis=1), scale, where=scale > 0, out=np.full(len(scale), np.nan)
    )


def correlate(x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> dict[str, float]:
    """The correlation unit is a pre-selection FHO plan, one per search seed."""
    rho = spearman_rows(x[None, :], y[None, :])[0]
    distribution = spearman_rows(x[blocks], y[blocks])
    low, high = ci(distribution)
    return {
        "n": len(x),
        "spearman_rho": rho,
        "ci_low": low,
        "ci_high": high,
        "valid_bootstrap_draws": np.isfinite(distribution).sum(),
    }


def paired_permutations(deltas: np.ndarray, n_draws: int = SIGN_DRAWS) -> np.ndarray:
    """Two-sided paired sign permutations of the mean difference by scenario.

    Columns are separate contrasts. Each row is a complete search seed.
    Common Monte Carlo signs across columns preserve the seed grouping. The
    columns are never pooled, and Holm requires no independence across them.
    Per comparison, the reference null is within-seed label exchangeability,
    equivalently sign invariance of the paired differences under the null.
    """
    if deltas.ndim != 2 or not np.isfinite(deltas).all() or n_draws <= 0:
        raise ValueError("Invalid permutation matrix or number of draws.")
    rng = np.random.default_rng(SIGN_SEED)
    observed = np.abs(deltas.mean(axis=0))
    tie_tol = 64 * np.finfo(float).eps * np.abs(deltas).mean(axis=0)
    hits = np.zeros(deltas.shape[1], dtype=np.int64)
    for start in range(0, n_draws, 4096):
        count = min(n_draws - start, 4096)
        signs = 2 * rng.integers(0, 2, (count, len(deltas)), dtype=np.int8) - 1
        null = np.abs(signs @ deltas / len(deltas))
        hits += (null >= observed - tie_tol).sum(axis=0)
    return (hits + 1.0) / (n_draws + 1.0)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values returned in the input order."""
    if p.ndim != 1 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected a vector of p-values in [0, 1].")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p, dtype=float)
    adjusted[order] = np.minimum(
        np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)),
        1.0,
    )
    return adjusted


SEARCH_METHODS = ("MS", "DE", "GA", "FHO", "TFHO")
RULES = ("FHO", "TFHO", "Coverage", "Reuse", "Median", "Random", "Shortfall")
COMMON = ("F", "phi", "area", "switches", "distance", "coverage", "reuse", "shortage")
COMMON += ("p0", "p1", "worst", "import_share")
MAIN_METRICS = COMMON + (
    "cost_norm",
    "vulnerability",
    "environment",
    "penalty",
    "search_s",
    "audit_s",
    "total_s",
    "direct_cost",
    "gw_use",
)
# Fixed family chosen before reading outcome values. No tests on selection-ordered
# FHO/TFHO comparisons for the objective or the topological structural index.
TESTS = (
    ("TFHO", "area"),
    ("TFHO", "switches"),
    ("TFHO", "distance"),
    ("DE", "F"),
    ("GA", "F"),
    ("MS", "F"),
)


def read_complete(path: Path, methods: tuple[str, ...], metrics: tuple[str, ...]) -> pd.DataFrame:
    """Prevent row duplication, hidden seed exclusion and unmatched comparisons."""
    data = pd.read_csv(path, float_precision="round_trip")
    keys = ["scenario", "method", "seed"]
    missing = set([*keys, *metrics]) - set(data.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    data = data.set_index(keys, verify_integrity=True)
    expected = pd.MultiIndex.from_product([SCENARIOS, methods, range(1, 31)], names=keys)
    absent = expected.difference(data.index)
    extra = data.index.difference(expected)
    if len(absent) or len(extra):
        raise ValueError(
            f"{path}: incomplete or unexpected design. "
            f"First missing records {absent[:4].tolist()}. "
            f"First unexpected records {extra[:4].tolist()}."
        )
    data = data.loc[expected, list(metrics)].sort_index().astype(float)
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError(f"{path}: non-finite value. No seeds may be silently removed.")
    return data


def summary_table(data: pd.DataFrame, methods: tuple[str, ...], blocks: np.ndarray) -> pd.DataFrame:
    """One row per scenario, method and outcome, with pointwise 95% intervals."""
    rows = []
    for scenario in SCENARIOS:
        for method in methods:
            panel = data.loc[(scenario, method)]
            for metric, values in panel.items():
                rows.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "metric": metric,
                        **describe(values.to_numpy(), blocks),
                    }
                )
    return pd.DataFrame(rows)


def contrasts(data: pd.DataFrame, comparisons: list[tuple[str, str]], blocks: np.ndarray) -> pd.DataFrame:
    """Paired summaries for all outcomes. The 18-test family is handled separately."""
    rows = []
    for scenario in SCENARIOS:
        for left, right in comparisons:
            for metric in data:
                x = data.loc[(scenario, left)][metric].to_numpy()
                y = data.loc[(scenario, right)][metric].to_numpy()
                rows.append(
                    {
                        "scenario": scenario,
                        "left": left,
                        "right": right,
                        "metric": metric,
                        **paired_summary(x, y, blocks),
                    }
                )
    return pd.DataFrame(rows)


def test_family(data: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    """All 18 contrasts, including the nominal and multiplicity-adjusted p-values."""
    metadata, columns = [], []
    cols = ["scenario", "left", "right", "metric"]
    lookup = paired.set_index(cols, verify_integrity=True)
    for scenario in SCENARIOS:
        for method, metric in TESTS:
            key = (scenario, method, "FHO", metric)
            record = lookup.loc[key]
            delta = data.loc[(scenario, method)][metric] - data.loc[(scenario, "FHO")][metric]
            columns.append(delta.to_numpy())
            metadata.append(
                {
                    **dict(zip(cols, key)),
                    "n": len(delta),
                    "mean": record["mean"],
                    "mean_ci_low": record["mean_ci_low"],
                    "mean_ci_high": record["mean_ci_high"],
                }
            )
    tests = pd.DataFrame(metadata)
    tests["p_raw"] = paired_permutations(np.column_stack(columns))
    tests["p_holm"] = holm(tests["p_raw"].to_numpy())
    tests["family_size"] = len(tests)
    tests["reject_at_0.05"] = tests["p_holm"] <= 0.05
    return tests


def correlations(data: pd.DataFrame, blocks: np.ndarray) -> pd.DataFrame:
    """Two external measures computed on the FHO optimum before topological filtering."""
    rows = []
    for scenario in SCENARIOS:
        primary = data.loc[(scenario, "FHO")]
        for metric in ("switches", "distance"):
            rows.append(
                {
                    "scenario": scenario,
                    "method": "FHO",
                    "metric": metric,
                    **correlate(primary["phi"].to_numpy(), primary[metric].to_numpy(), blocks),
                }
            )
    return pd.DataFrame(rows)


def seed_pairs(data: pd.DataFrame) -> pd.DataFrame:
    """Wide table of matched FHO and TFHO outcomes at the original seed resolution."""
    rows = []
    for scenario in SCENARIOS:
        fho, tfho = (data.loc[(scenario, m)] for m in ("FHO", "TFHO"))
        frame = pd.DataFrame({"scenario": scenario, "seed": fho.index.to_numpy()})
        for metric in COMMON:
            frame[f"{metric}_FHO"] = fho[metric].to_numpy()
            frame[f"{metric}_TFHO"] = tfho[metric].to_numpy()
            frame[f"{metric}_difference"] = (tfho[metric] - fho[metric]).to_numpy()
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


PROTOCOL = f"""Statistical protocol for the fixed synthetic instance

The unit of replication is a search seed, conditional on a single system generated
with synthetic seed 42. The same 30 search seeds, 1 through 30, are used for each
method and scenario. Each paired analysis is stratified by scenario. The three
scenarios never supply 90 independent system observations. All outcome and
interval estimates describe variation across repeated searches on this instance.

Summary and paired tables
summary.csv and selector_summary.csv give scenario-specific arithmetic means,
sample standard deviations (ddof=1), medians, quartiles and extreme values.
Each paired comparison is left minus right within seed. Its median is the median
of the paired differences. Percentage change is 100 times the difference of
the two sample means divided by the mean on the right. A negative percentage
denotes a reduction. Percentage changes are omitted if the denominator is
numerically zero. With very small denominators, prefer absolute differences.
The numerical tie threshold for counts is 1e-12 times the greater of one and
the largest absolute input in the two series. Estimates use unrounded data.
Random summarises one within-archive mean over 100 random draws per seed.
These draws never enter the bootstrap or permutation analysis as new seeds.

Pointwise intervals
For each CI the 2.5th and 97.5th percentiles of {BOOTSTRAP_DRAWS:,} bootstrap estimates
use linear quantile interpolation. The same complete-seed index matrix is used
for all outcomes, scenarios and methods (NumPy default_rng, seed {BOOTSTRAP_SEED}).
Indices are drawn uniformly with replacement and paired values move together.
These are marginal 95% intervals, not simultaneous confidence regions. The
reported standard deviation is the spread of observed seeds, not a standard
error. Runtime intervals additionally reflect the execution environment.

Paired permutation comparisons
tests.csv records a single 18-comparison Holm family fixed for this revision.
Within each of the three scenarios, TFHO is contrasted with FHO on landscape
area, dominant-source switches and mean consecutive share distance. MS, DE
and GA are each contrasted with FHO on the primary objective. The statistic
is the absolute paired mean difference. Under within-pair exchangeability,
swap labels by independent equiprobable signs on seed differences. A common
sign vector is used for each Monte Carlo draw across all columns, preserving
the seed pairing. There are {SIGN_DRAWS:,} draws (NumPy default_rng, seed {SIGN_SEED}).
Count ties in the tail, add one to the extreme count and to the draw count,
then apply Holm's step-down correction across all 18 p-values. The smallest
attainable Monte Carlo p-value is 0.00001. The chosen adjusted threshold is 0.05.
Holm control does not require the tests to be independent. Exchangeability is
an assumption of the reference null. These paired tests do not guard against
departures from that assumption, nor do they establish differences in cities.

The rule mechanically orders the FHO/TFHO comparison on the structural index
and objective. Both receive descriptive intervals only. Landscape area is a
secondary tie-breaker and shares the same H1 intervals as the index. Its paired
test describes a selection effect, not an independent validation of the index.
The remaining archive-rule contrasts and their intervals are descriptive.

External checks and seed-level table
correlations.csv describes Spearman correlations on the FHO best-objective
plan before selection in each scenario. The two external measures are switch
count and mean Euclidean distance between successive source-share vectors.
Each bootstrap draw is reranked, assigning average ranks to ties. Constant
resamples have undefined correlations and are counted separately via the
reported number of valid draws. Intervals are exploratory and pointwise.
a4_pairs.csv gives the seed-level FHO and TFHO outcomes and their paired
differences in the direction TFHO minus FHO.
"""


def statistical_report(results_dir: Path, output_dir: Path | None = None) -> None:
    results_dir = Path(results_dir)
    out = Path(output_dir) if output_dir is not None else results_dir / "stats"
    main = read_complete(results_dir / "main.csv", SEARCH_METHODS, MAIN_METRICS)
    rules = read_complete(results_dir / "selectors.csv", RULES, COMMON)
    for name in ("FHO", "TFHO"):
        for sc in SCENARIOS:
            np.testing.assert_allclose(
                main.loc[(sc, name)][list(COMMON)].to_numpy(),
                rules.loc[(sc, name)].to_numpy(),
                rtol=1e-8,
                atol=1e-10,
                err_msg=f"Main and selector outcomes must match for {sc}, {name}",
            )
    blocks = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 30, size=(BOOTSTRAP_DRAWS, 30))
    main_comparisons = [(m, "FHO") for m in SEARCH_METHODS if m != "FHO"]
    rule_comparisons = [("TFHO", m) for m in RULES if m != "TFHO"]
    paired = contrasts(main, main_comparisons, blocks)
    tables = {
        "summary": summary_table(main, SEARCH_METHODS, blocks),
        "paired": paired,
        "tests": test_family(main, paired),
        "correlations": correlations(main, blocks),
        "a4_pairs": seed_pairs(main),
        "selector_summary": summary_table(rules, RULES, blocks),
        "selector_pairs": contrasts(rules, rule_comparisons, blocks),
    }
    out.mkdir(exist_ok=True, parents=True)
    for name, values in tables.items():
        tmp = out / f".{name}.csv.tmp"
        values.to_csv(tmp, index=False, float_format="%.15g")
        tmp.replace(out / f"{name}.csv")
    (out / "analysis_protocol.txt").write_text(PROTOCOL, encoding="utf-8")
    print(f"Wrote {len(tables)} statistical tables to {out}")


# ====================================================================================
# 7. Re-optimisation, robustness of the geometry and the original repair audit
# ====================================================================================


def configure_worker(output_folder):
    """Spawned processes receive only the destination and deterministic task inputs."""
    global OUT
    OUT = Path(output_folder)


def ordered_jobs(pool, function, tasks):
    """Keep the row order independent of how the operating system schedules jobs."""
    return map(function, tasks) if pool is None else pool.map(function, tasks)


def run_case(args):
    sc, seed, variant, factor, mult, pop, maximum = args
    d = case(sc, variant)
    if factor != "none":
        i = NAMES.index(factor)
        w = d["weights"]
        w[i] *= mult
        if i < 3:
            w[:3] /= w[:3].sum()
    rows = []
    for meth in INDEPENDENT_METHODS:
        if meth == "MS" and pop != 24:
            continue
        ev, _ = search(d, meth, seed, maximum, pop)
        for budget in ([600, 1200, 5000] if maximum == 5000 else [600]):
            f, x = top(ev, budget, 80 if meth == "FHO" else 1)
            indices = {meth: 0}
            if meth == "FHO":
                n = (f <= 1.03 * f[0]).sum()
                indices["TFHO"] = pick(f[:n], topology_batch(clouds(x[:n], d)))
            for name, k in indices.items():
                v = x[k]
                a = evaluate_primary(v, d)
                assert abs(f[k] - a["objective"]) < 1e-9
                features1 = features(v, d)
                diag = diagnostics(v, d)
                row = dict(
                    scenario=sc,
                    seed=seed,
                    variant=variant,
                    weight=factor,
                    factor=mult,
                    population=pop if name != "MS" else 0,
                    budget=budget,
                    method=name,
                    F=f[k],
                    **{key: t[0] for key, t in features1.items()},
                    **{key: t[0] for key, t in diag.items() if key.endswith("_count")},
                    penalty=a["penalty"],
                )
                if variant == "segregated":
                    assert np.max(v[2, [0, 3]]) < 1e-7
                    # Construct an illustrative nitrate-N scale, with residential
                    # reference 0.45 mapped to 11 mg N/L. No empirical calibration.
                    conc = 11.0 * d["R"] / 0.45
                    drinking = (v[:, [0, 3], :] * conc[:, None, :]).sum(0) / np.maximum(
                        1e-9, v[:, [0, 3], :].sum(0)
                    )
                    row.update(
                        nitrate_exceedances=int(np.sum(drinking > 11 + 1e-9)),
                        nitrate_peak=drinking.max(),
                        nitrate_mean=drinking.mean(),
                    )
                    for sector, pos in [("res", 0), ("public", 1)]:
                        for t in range(6):
                            row[f"{sector}_P{t+1}_mg_N_L"] = drinking[pos, t]
                rows.append(row)
    return rows


def sensitivity_analysis(pool):
    tasks = []
    for sc in SCENARIOS:
        for seed in SEEDS:
            for pop in (12, 24, 48):
                tasks.append((sc, seed, "original", "none", 1, pop, 5000))
            for name in NAMES:
                for mul in (0.8, 1.2):
                    tasks.append((sc, seed, "original", name, mul, 24, 600))
            tasks.append((sc, seed, "segregated", "none", 1, 24, 600))
            if sc == "compound":
                tasks.append((sc, seed, "single", "none", 1, 24, 600))
    rows = []
    for i, res in enumerate(ordered_jobs(pool, run_case, tasks)):
        rows.extend(res)
        if (i + 1) % 200 == 0:
            print(i + 1, "of", len(tasks), flush=True)
    a = pd.DataFrame(rows)
    for fn, mask in [
        ("budget_population", (a.weight == "none") & (a.variant == "original")),
        ("weight_sensitivity", a.weight != "none"),
        ("single_import", a.variant == "single"),
        ("nitrate_screen", a.variant == "segregated"),
    ]:
        df = a[mask].dropna(axis=1, how="all")
        df.to_csv(OUT / (fn + ".csv"), index=False)
        df.groupby(["scenario", "weight", "factor", "population", "budget", "method"]).mean(
            numeric_only=True
        ).drop(columns="seed").to_csv(OUT / (fn + "_means.csv"))
    base = pd.read_csv(OUT / "main.csv")
    check = a[
        (a.budget == 600)
        & (a.weight == "none")
        & (a.variant == "original")
        & (a.population.isin([24, 0]))
    ].merge(base, on=["method", "seed", "scenario"])
    assert len(check) == 450
    for metric in ["F", "phi", "area"]:
        assert np.allclose(check[metric + "_x"], check[metric + "_y"], atol=1e-9)
    print("Matched all 450 primary plans at the 600-evaluation checkpoint.")


def analyse_archive(job):
    sc, seed = job
    d = case(sc)
    with np.load(OUT / "archives" / f"{sc}_{seed}.npz", allow_pickle=False) as data:
        x, f = data["x"], data["f"]
    pts = clouds(x, d)
    T = topology_batch(pts)
    feats = features(x, d, pts, T)
    tag = dict(scenario=sc, seed=seed)
    choice = []
    sensitivity = []
    null = []
    stability = []
    ranges = []
    for size in [20, 40, 80, 160]:
        for eps in [0.01, 0.03, 0.05, 0.10]:
            n = int((f[:size] <= f[0] * (1 + eps)).sum())
            k = pick(f[:n], T[:n])
            choice.append(
                dict(
                    **tag,
                    size=size,
                    epsilon=eps,
                    eligible=n,
                    rank=k + 1,
                    F=f[k],
                    F_base=f[0],
                    phi_base=T[0, 0],
                    **{a: b[k] for a, b in feats.items()},
                )
            )
    n = int((f[:80] <= 1.03 * f[0]).sum())
    pts, f, T = pts[:n], f[:n], T[:n]
    ref = pick(f, T)
    for j, lab in enumerate(
        [
            "reservoir",
            "aquifer",
            "reclaimed",
            "imported",
            "coverage",
            "slack",
            "demand_fraction",
            "time",
            "group",
        ]
    ):
        ranges.append(dict(**tag, coordinate=lab, low=pts[:, :, j].min(), high=pts[:, :, j].max()))
    z = pts - pts.mean(1, keepdims=True)
    z = z / np.maximum(1e-12, z.std(1, keepdims=True))
    mm = (pts - pts.min(1, keepdims=True)) / np.maximum(1e-12, np.ptp(pts, axis=1, keepdims=True))
    clr = pts.copy()
    log = np.log(np.maximum(pts[:, :, :4], 1e-6))
    clr[:, :, :4] = log - log.mean(2, keepdims=True)
    cat = np.concatenate(
        [pts[:, :, :8], np.eye(3)[np.arange(18) % 3][None, :, :].repeat(n, 0) / np.sqrt(2)], axis=2
    )
    for name, p, g, c in [
        ("default", pts, 300, 1),
        ("no_group", pts[:, :, :8], 300, 1),
        ("no_time", np.delete(pts, 7, axis=2), 300, 1),
        ("neither", pts[:, :, :7], 300, 1),
        ("one_hot", cat, 300, 1),
        ("z_score", z, 300, 1),
        ("min_max", mm, 300, 1),
        ("CLR", clr, 300, 1),
        ("grid150", pts, 150, 1),
        ("grid600", pts, 600, 1),
        ("cut040", pts, 300, 0.4),
        ("cut050", pts, 300, 0.5),
        ("cut075", pts, 300, 0.75),
    ]:
        t = topology_batch(p, g, c)
        k = pick(f, t)
        cens = topology_one(p[k], g, c)["censored"]
        rho = (
            spearmanr(T[:, 0], t[:, 0]).statistic
            if np.ptp(t[:, 0]) > 0 and np.ptp(T[:, 0]) > 0
            else np.nan
        )
        sensitivity.append(
            dict(
                **tag,
                setting=name,
                rank=k + 1,
                changed=int(k != ref),
                F=f[k],
                phi=t[k, 0],
                area=t[k, 1],
                phi_FHO=t[0, 0],
                fixed_TFHO=t[ref, 0],
                rho=rho,
                censored=cens,
                switches=feats["switches"][k],
                distance=feats["distance"][k],
            )
        )
    # One time permutation per group and draw, shared across all competing archive plans.
    rng = np.random.default_rng(88700 + seed)
    perm = np.argsort(rng.random((199, 3, 6)), axis=2).transpose(0, 2, 1)
    ids = (3 * perm + np.arange(3)).reshape(199, 18)
    pp = np.broadcast_to(pts, (199, n, 18, 9)).copy()
    pp[:, :, :, :4] = pts[:, ids, :4].transpose(1, 0, 2, 3)
    nt = topology_batch(pp.reshape(-1, 18, 9)).reshape(199, n, 4)
    for b, t in enumerate(nt):
        for label, j in [("FHO", 0), ("TFHO", pick(f, t))]:
            maxlife = max((v - u for u, v in topology_one(pp[b, j])["h1"]), default=0.0)
            null.append(
                dict(
                    **tag,
                    method=label,
                    rep=b + 1,
                    phi=t[j, 0],
                    area=t[j, 1],
                    max_life=maxlife,
                    rank=j + 1,
                )
            )
    # Perturb the compositional block only. Preserve its unit sum and group/period labels.
    rng = np.random.default_rng(76200 + seed)
    for sd in [0.01, 0.05]:
        pp = np.broadcast_to(pts, (100, n, 18, 9)).copy()
        a = pp[:, :, :, :4]
        a *= np.exp(rng.normal(0, sd, size=(100, 1, 18, 4)))
        a /= a.sum(3, keepdims=True)
        nt = topology_batch(pp.reshape(-1, 18, 9)).reshape(100, n, 4)
        ranks = rankdata(nt[:, :, 0], axis=1)
        ranks -= ranks.mean(1, keepdims=True)
        observed = rankdata(T[:, 0])
        observed -= observed.mean()
        denom = np.linalg.norm(ranks, axis=1) * np.linalg.norm(observed)
        rho = (ranks @ observed) / np.where(denom > 0, denom, np.nan)
        for b, t in enumerate(nt):
            j = pick(f, t)
            stability.append(
                dict(
                    **tag,
                    log_sd=sd,
                    rep=b + 1,
                    rank=j + 1,
                    changed=int(j != ref),
                    rho=rho[b],
                    phi=t[j, 0],
                    area=t[j, 1],
                    fixed_phi=t[ref, 0],
                    fixed_area=t[ref, 1],
                    original_phi=T[ref, 0],
                    original_area=T[ref, 1],
                )
            )
    return choice, sensitivity, null, stability, ranges


def robustness_analysis(pool):
    rows = [[] for _ in range(5)]
    for i, res in enumerate(
        ordered_jobs(pool, analyse_archive, [(s, i) for s in SCENARIOS for i in SEEDS])
    ):
        for a, b in zip(rows, res):
            a.extend(b)
        if i % 10 == 9:
            print("Archives processed", i + 1, flush=True)
    for vals, name in zip(rows, ["tolerance", "geometry", "null", "perturbation", "coordinate_ranges"]):
        pd.DataFrame(vals).to_csv(OUT / (name + ".csv"), index=False)
    mdf = pd.read_csv(OUT / "main.csv")
    null = pd.DataFrame(rows[2])
    control = []
    for (sc, s, met), g in null.groupby(["scenario", "seed", "method"]):
        a = mdf[(mdf.scenario == sc) & (mdf.seed == s) & (mdf.method == met)].iloc[0]
        for key in ["phi", "area"]:
            l, u = np.quantile(g[key], [0.025, 0.975])
            control.append(
                dict(
                    scenario=sc,
                    seed=s,
                    method=met,
                    metric=key,
                    observed=a[key],
                    low=l,
                    high=u,
                    inside=int(l <= a[key] <= u),
                    below=int(a[key] < l),
                    above=int(a[key] > u),
                )
            )
    pd.DataFrame(control).to_csv(OUT / "null_envelopes.csv", index=False)


HARD = ("negative", "compatibility", "supply", "demand")
ATOL = 1e-7
REPLAY_SEEDS = range(1, 6)


def audit(x, data):
    """Return violations in the original volume units, using the benchmark tolerance."""
    return {key: v for key, v in violations(x, data).items() if key in HARD}


def describe_replay(x, data):
    """Use the original scorer and topology code for both versions."""
    a = audit(x, data)
    y = legacy_evaluate_primary(x, data)
    cloud = scenario_topology18(x, data)
    u = a["compatibility"][0].reshape(4, 5, 6)
    s, j, t = np.unravel_index(u.argmax(), u.shape)
    fail = u.max() > ATOL
    return {
        "hard_fail": int(any(v.max() > ATOL for v in a.values())),
        **{k + "_count": int((v > ATOL).sum()) for k, v in a.items()},
        **{k + "_max_1000m3": v.max() for k, v in a.items()},
        "compatibility_total_excess_1000m3": u[u > ATOL].sum(),
        "worst_compatibility_source": data["source_names"][s] if fail else "",
        "worst_compatibility_sector": data["sector_names"][j] if fail else "",
        "worst_compatibility_period": t + 1 if fail else "",
        "worst_compatibility_volume_1000m3": x[s, j, t] if fail else "",
        "worst_compatibility_limit_1000m3": data["compatibility"][s, j] * data["D"][j, t] if fail else "",
        "F": y["objective"],
        "phi": topo_fragility_from_topo(cloud),
        "area": landscape_area(cloud["h1"], 3),
        "n_H1": len(cloud["h1"]),
        "coverage": y["coverage_mean"],
        "reuse": y["reuse_share"],
        **{
            "coverage_" + name.lower().replace(" ", "_"): val
            for name, val in zip(data["sector_names"], y["coverage"].mean(axis=1))
        },
    }


def search_audit(x, data):
    v = audit(x, data)
    return dict(
        calls=len(x),
        calls_with_any_hard_failure=int(
            np.logical_or.reduce([p.max(axis=1) > ATOL for p in v.values()]).sum()
        ),
        calls_with_compatibility_failure=int((v["compatibility"].max(axis=1) > ATOL).sum()),
        largest_search_compatibility_excess_1000m3=v["compatibility"].max(),
    )


def replay(sc, seed):
    data = build_case_data(sc, True, 42)
    source, selected = legacy_run_fho_with_tfho(data, seed, 600, 24, 1.03)
    old_all = np.stack([r["x"] for r in source.archive])
    oldchecks = search_audit(old_all, data)
    if len(old_all) != 600:
        raise ValueError("Unexpected original number of calls")
    corrected_data = case(sc)
    for key in (
        "A",
        "D",
        "C",
        "R",
        "L",
        "compatibility",
        "quality_limits",
        "min_coverage",
        "budget",
        "annual_gw_cap",
        "reuse_min_share",
    ):
        np.testing.assert_array_equal(corrected_data[key], data[key])
    for method, r in [("FHO", source.best), ("TFHO", selected)]:
        row = describe_replay(r["x"], data)
        fixed = decode_preferences(r["z"], corrected_data)
        check = audit(fixed, data)
        if any(v.max() > ATOL for v in check.values()):
            raise ArithmeticError("Corrected decoder violated a hard constraint")
        yield dict(
            scenario=sc,
            seed=seed,
            version="original",
            method=method,
            **row,
            **oldchecks,
            same_preference_after_fix_max_excess_1000m3=max(v.max() for v in check.values()),
        )

    new, _ = search(corrected_data, "FHO", seed, 600, 24)
    newchecks = search_audit(new.volumes, data)
    if newchecks["calls_with_any_hard_failure"]:
        raise ArithmeticError("Corrected search violated a hard constraint")
    ranked = np.argsort(new.scores, kind="stable")[:80]
    for version, (f, x) in [
        ("bounded_repair", (new.scores[ranked], new.volumes[ranked])),
        ("revised", top(new, 600, 80)),
    ]:
        candidates = [dict(objective=score, x=v) for score, v in zip(f, x)]
        chosen = legacy_select_topological_elite(candidates, data, 1.03)
        for method, vol in [("FHO", x[0]), ("TFHO", chosen["x"])]:
            yield dict(
                scenario=sc,
                seed=seed,
                version=version,
                method=method,
                **describe_replay(vol, data),
                **newchecks,
                same_preference_after_fix_max_excess_1000m3="",
            )


def replay_pair(job):
    return list(replay(*job))


def repair_comparison(pool):
    OUT.mkdir(exist_ok=True)
    jobs = [(sc, seed) for sc in SCENARIOS for seed in REPLAY_SEEDS]
    rows = pd.DataFrame(r for group in ordered_jobs(pool, replay_pair, jobs) for r in group)
    if len(rows) != 90:
        raise ArithmeticError("Missing seed or scenario")
    main_csv = OUT / "main.csv"
    if main_csv.is_file():
        keys = ["scenario", "seed", "method"]
        cols = ["F", "phi", "area", "coverage", "reuse"]
        matched = rows.loc[rows.version == "revised"].set_index(keys)
        study = pd.read_csv(main_csv).set_index(keys).loc[matched.index]
        np.testing.assert_allclose(study[cols], matched[cols], rtol=1e-8, atol=1e-10)
        print("Revised plans agree with the first five study seeds.")
    rows.to_csv(OUT / "repair_check.csv", index=False)


# ====================================================================================
# 8. Synthetic input files, manuscript tables and seven figures
# ====================================================================================


FUZZY_FACTORS = {"A": (A_LOW, A_UP), "D": (D_LOW, D_UP), "R": (R_LOW, R_UP), "C": (C_LOW, C_UP)}
KINDS = {
    "A": ("avail_m", SOURCE_NAMES, "1000 m3", "sum"),
    "D": ("demands_m", SECTOR_NAMES, "1000 m3", "sum"),
    "R": ("risk_m", SOURCE_NAMES, "dimensionless", "mean"),
    "C": ("cost_m", SOURCE_NAMES, "USD per 1000 m3", "mean"),
}
VOLUME = "1000m3"


def factor_tables(scenario, base):
    """First-stage, within-stage sector, and additional availability multipliers."""
    f, g, h = [{k: np.ones_like(v) for k, v in base.items()} for _ in range(3)]
    if scenario == "pollution":
        f["R"][0, 2:4] = 1.28
        f["R"][2, 2:4] = 1.15
        f["C"][0, 2:4] = 1.06
        f["C"][2, 2:4] = 1.05
        f["A"][0, 2:4] = 0.96
    elif scenario == "compound":
        f["A"][0, 1:5] = [0.96, 0.90, 0.86, 0.88]
        f["A"][1, 1:5] = [0.95, 0.92, 0.90, 0.92]
        f["A"][3, 2:5] = 1.08
        h["A"][2, 1:4] = 1.05
        h["A"][3, :] = 1.08
        f["D"][:, 2:5] = [1.02, 1.04, 1.03]
        g["D"][0, 2:5] = 1.03
        g["D"][4, 2:5] = 1.07
        f["R"][0, 2:5] = [1.18, 1.24, 1.15]
        f["R"][2, 2:5] = [1.08, 1.10, 1.07]
        f["C"][3, 2:5] = 1.04
        f["C"][2, 2:5] = 1.03
    elif scenario != "baseline":
        raise ValueError(scenario)
    return f, g, h


def controls():
    """Units for hard and soft constraints, objective and penalty definitions."""
    soft = [
        ("withdrawal", "source-period", "source use <= L", "L", "mean of squared relative excesses"),
        ("budget", "period", "total cost <= B", "B", "mean of squared relative excesses"),
        ("floor", "sector-period", "coverage >= coverage floor", "1", "mean of squared shortfalls"),
        (
            "quality",
            "sector-period",
            "delivered risk <= quality limit",
            "quality limit",
            "mean of squared relative excesses",
        ),
        ("aquifer", "year", "aquifer use <= Gmax", "Gmax", "squared relative excess"),
        (
            "reuse",
            "year",
            "reclaimed share for nonpotable set >= rmin",
            "rmin",
            "squared relative shortfall",
        ),
    ]
    hard = [
        ("nonnegativity", "source-sector-period", "x >= 0"),
        ("compatibility", "source-sector-period", "x <= U * D"),
        ("availability", "source-period", "sum over sectors of x <= A"),
        ("demand", "sector-period", "sum over sources of x <= D"),
    ]
    if [r[0] for r in soft] != list(NAMES[3:]):
        raise ValueError("Unexpected penalty order")
    limits = [(key, "hard", level, rule, "none", "bounded repair", 0) for key, level, rule in hard]
    limits += [
        (key, "soft", level, rule, denominator, statistic, weight)
        for (key, level, rule, denominator, statistic), weight in zip(soft, DEFAULT[3:])
    ]
    weights = [("F", k, w) for k, w in zip(NAMES[:3], DEFAULT[:3])]
    weights += [
        ("F", "total penalty", 1),
        ("vulnerability", "mean shortage", 0.56),
        ("vulnerability", "normalised mean HHI", 0.24),
        ("vulnerability", "mean stress capped at 1.5", 0.20),
        ("environment before division by 2", "supply-weighted mean risk ratio capped at 2", 0.58),
        ("environment before division by 2", "mean withdrawal pressure capped at 2", 0.42),
    ]
    return (
        pd.DataFrame(
            limits,
            columns=[
                "constraint",
                "type",
                "scope",
                "condition",
                "normaliser",
                "aggregation_or_enforcement",
                "penalty_weight",
            ],
        ),
        pd.DataFrame(weights, columns=["block", "term", "weight"]),
    )


def export_inputs():
    inputs = OUT / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    checks, counts = [], {}

    def verify(sc, stage, name, actual, ref):
        a, b = np.asarray(actual), np.asarray(ref)
        if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError((sc, stage, name, a.shape, b.shape))
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-12)
        checks.append((sc, stage, name, int(a.size), float(np.abs(a - b).max()), "pass"))

    def save(name, data):
        df = pd.DataFrame(data)
        if df.empty or df.isnull().any().any():
            raise ValueError("Missing data: " + name)
        path = inputs / (name + ".csv")
        df.to_csv(path, index=False)
        result = pd.read_csv(path, float_precision="round_trip", keep_default_na=False)
        pd.testing.assert_frame_equal(result, df, check_dtype=False, check_exact=True)
        counts[path.name] = len(df)

    raw = generate_synthetic_system(SEED)
    monthly = pd.DataFrame(
        {
            "month": raw["months"],
            "period": (raw["months"] + 1) // 2,
            "rain_mm": raw["rain"],
            "air_temperature_C": raw["temp"],
        }
    )
    base = {}
    for k, (rawkey, labels, unit, op) in KINDS.items():
        blocks = raw[rawkey].reshape(6, 2, len(labels))
        for i, label in enumerate(labels):
            monthly[k + "_" + label.lower().replace(" ", "_")] = raw[rawkey][:, i]
        base[k] = getattr(blocks, op)(axis=1).T
        verify("all", "two-month aggregation", k, base[k], aggregate_bimonthly(raw[rawkey], op).T)
    save("monthly", monthly)
    save(
        "compatibility",
        pd.DataFrame(COMPATIBILITY, columns=SECTOR_NAMES).assign(source=SOURCE_NAMES)[
            ["source", *SECTOR_NAMES]
        ],
    )
    save(
        "sector_policy",
        dict(
            sector=SECTOR_NAMES,
            quality_limit=QUALITY_LIMITS,
            coverage_floor=MIN_COVERAGE,
            nonpotable=[int(j in NONPOTABLE_IDX) for j in range(5)],
            repair_priority=[1 + list(PRIORITY_ORDER).index(j) for j in range(5)],
            topology_group=["Potable core", "Economic", "Economic", "Potable core", "Urban green"],
            group_code=[0.0, 0.5, 0.5, 0.0, 1.0],
        ),
    )
    constraints, weights = controls()
    save("constraints", constraints)
    save("weights", weights)
    verify("all", "objective and penalties", "weights", DEFAULT, [0.36, 0.34, 0.30, 10, 8, 14, 11, 6, 4])
    triangles, volumes, demands, periods, annual, summaries = [], [], [], [], [], []
    for sc in SCENARIOS:
        modal_ref = build_case_data(sc, False, SEED)
        final_ref = build_case_data(sc, True, SEED)
        revised = case(sc)
        for key, values in raw.items():
            verify(sc, "monthly generator", key, values, final_ref["synthetic"][key])
        f, g, h = factor_tables(sc, base)
        transformed = apply_scenario(*[base[k] for k in KINDS], sc)
        y, mod = {}, {}
        for (k, (_, labels, unit, op)), stage1 in zip(KINDS.items(), transformed):
            z = base[k] * f[k] * g[k]
            verify(sc, "apply_scenario", k, z, stage1)
            mod[k] = mode = z * h[k]
            verify(sc, "modal after both adjustments", k, mode, modal_ref[k])
            lf, uf = FUZZY_FACTORS[k]
            low, high = lf * mode, uf * mode
            if k == "R":
                high = np.minimum(high, 1.60)
            if not (np.all(low <= mode) and np.all(mode <= high)):
                raise ValueError("Unordered triangular number")
            y[k] = (low + mode + high) / 3
            verify(sc, "centroid", k, y[k], final_ref[k])
            for i, name in enumerate(labels):
                summaries.append(
                    dict(
                        scenario=sc,
                        variable=k,
                        entity=name,
                        unit=unit,
                        mean_modal=mode[i].mean(),
                        mean_centroid=y[k][i].mean(),
                        fuzzy_lower_factor=lf[i, 0],
                        fuzzy_upper_factor=uf[i, 0],
                    )
                )
                for t in range(6):
                    triangles.append(
                        dict(
                            scenario=sc,
                            period=t + 1,
                            variable=k,
                            entity=name,
                            unit=unit,
                            aggregation=op,
                            baseline_modal=base[k][i, t],
                            factor_primary=f[k][i, t],
                            factor_extra_demand=g[k][i, t],
                            factor_extra_supply=h[k][i, t],
                            factor_net=f[k][i, t] * g[k][i, t] * h[k][i, t],
                            fuzzy_lower_factor=lf[i, 0],
                            fuzzy_upper_factor=uf[i, 0],
                            lower=low[i, t],
                            modal=mode[i, t],
                            upper=high[i, t],
                            centroid=y[k][i, t],
                        )
                    )
        A, D, R, C = [y[k] for k in KINDS]
        L = A * CAP_FACTOR
        B = D.sum(axis=0) * 165.0
        G = 0.92 * A[1].sum()
        for k, v in {"L": L, "budget": B, "annual_gw_cap": G, "reuse_min_share": 0.18}.items():
            verify(sc, "policy reconstruction", k, v, final_ref[k])
        for k in [
            "A",
            "D",
            "R",
            "C",
            "L",
            "budget",
            "annual_gw_cap",
            "reuse_min_share",
            "compatibility",
            "quality_limits",
            "min_coverage",
            "priority_order",
            "nonpotable_idx",
        ]:
            verify(sc, "revised vs original", k, revised[k], final_ref[k])
        # Compare both scoring functions at the same non-zero allocation.
        x = decode_preferences(np.linspace(0.01, 1.0, 120), revised)
        r1, r2 = legacy_evaluate_primary(x, final_ref), evaluate_primary(x, revised)
        for k in ["cost_norm", "vulnerability", "environment", "penalty", "objective"]:
            verify(sc, "fixed-plan score", k, r2[k], r1[k])
        for t in range(6):
            for s, name in enumerate(SOURCE_NAMES):
                volumes.append(
                    dict(
                        scenario=sc,
                        period=t + 1,
                        source=name,
                        A_1000m3=A[s, t],
                        R_index=R[s, t],
                        C_USD_per_1000m3=C[s, t],
                        cap_factor=CAP_FACTOR[s, t],
                        L_1000m3=L[s, t],
                    )
                )
            for j, name in enumerate(SECTOR_NAMES):
                demands.append(
                    dict(
                        scenario=sc,
                        period=t + 1,
                        sector=name,
                        D_1000m3=D[j, t],
                        floor_volume_1000m3=D[j, t] * MIN_COVERAGE[j],
                    )
                )
            periods.append(
                dict(
                    scenario=sc,
                    period=t + 1,
                    month_from=2 * t + 1,
                    month_to=2 * t + 2,
                    time_coordinate=t / 5,
                    A_1000m3=A[:, t].sum(),
                    D_1000m3=D[:, t].sum(),
                    L_1000m3=L[:, t].sum(),
                    budget_USD=B[t],
                )
            )
        annual.append(
            dict(
                scenario=sc,
                A_modal_1000m3=mod["A"].sum(),
                D_modal_1000m3=mod["D"].sum(),
                A_centroid_1000m3=A.sum(),
                D_centroid_1000m3=D.sum(),
                L_1000m3=L.sum(),
                demand_minus_withdrawal_cap_1000m3=D.sum() - L.sum(),
                Gmax_1000m3=G,
                aquifer_cap_factor=0.92,
                rmin=0.18,
                budget_USD_per_1000m3_demand=165.0,
                total_budget_USD=B.sum(),
            )
        )
    for key, rows in [
        ("triangles", triangles),
        ("sources", volumes),
        ("demands", demands),
        ("periods", periods),
        ("annual", annual),
        ("period_means", summaries),
    ]:
        save(key, rows)
    save(
        "verification",
        pd.DataFrame(
            checks, columns=["scenario", "stage", "variable", "n_values", "max_abs_error", "result"]
        ),
    )
    manifest = dict(
        synthetic_data_seed=SEED,
        original_sha256=ORIGINAL_SHA256,
        current_script_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        scenarios=SCENARIOS,
        rows=counts,
        csv_round_trip_check="pass",
        comparisons=len(checks),
        max_absolute_discrepancy=max(v[4] for v in checks),
        rtol=1e-13,
        atol=1e-12,
    )
    (inputs / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (inputs / "README.txt").write_text(
        """Primary synthetic inputs. All source and sector labels follow the original generator.
The monthly random stream uses NumPy default_rng(42). These are generated
values, without measurements or city calibration. Month and period start at 1.

monthly.csv contains all 12 monthly records. A and D are availability and
demand in 1,000 m3. R is a dimensionless risk index. C is USD per 1,000 m3.
Each pair of consecutive months contributes volume sums and mean cost and risk.
triangles.csv lists each scenario, variable, entity and period. Starting with
the baseline modal value, multiply by the primary, extra demand and extra
supply factors in order. The compound imported availability multiplier is
1.08 twice in periods 3–5. Apply the fuzzy factors to the adjusted mode.
The upper endpoint for R is capped at 1.60. The centroid averages the three
endpoints. Scenario factors precede defuzzification in the supplied code.

sources.csv, demands.csv and periods.csv give centroid inputs, withdrawal
caps L and budgets by period. annual.csv reconciles annual modal and centroid
volumes and reports the annual aquifer target Gmax and reuse minimum rmin.
period_means.csv reports means over six periods at both stages. No summation
of unit costs or dimensionless indices over time is implied.

compatibility.csv gives U by source and sector. sector_policy.csv gives quality
and service targets, group labels, repair priority (1 first), and membership
of the nonpotable reuse set (1 yes). constraints.csv and weights.csv specify
the base model. The hard constraints apply to revised allocations. Use only
the positive violation of each soft target before normalising and squaring.
The six penalty terms are additive. Regional or legal limits are not inferred.

verification.csv checks numerical agreement with the original model. The monthly
generator is reused. Aggregation, scenario factors, triangle centroids and
derived bounds are recalculated. The fixed-plan score check compares scorers
on a single common tensor in each scenario. It does not compare optimisers.
manifest.json records the source digest, CSV row counts and error tolerances.
""",
        encoding="utf-8",
    )


KEYS = ["scenario", "seed", "method"]
SOFT = ("withdrawal", "budget", "floor", "quality", "aquifer", "reuse")
CELLS = dict(zip(HARD + SOFT, (120, 120, 24, 30, 24, 6, 30, 30, 1, 1)))
W = dict(zip(NAMES, DEFAULT))


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_close(actual, expected, detail, tolerance=1.0e-10):
    if not np.allclose(actual, expected, rtol=1.0e-12, atol=tolerance):
        raise ValueError(detail)


def read_table(name):
    file = OUT / (name + ".csv")
    if not file.exists():
        raise FileNotFoundError(f"Missing {file}. Complete the primary and statistical stages first.")
    return pd.read_csv(file, float_precision="round_trip")


def save_table(name, rows, columns=None):
    frame = pd.DataFrame(rows, columns=columns)
    check(len(frame) > 0 and not frame.columns.duplicated().any(), name)
    for column in frame.select_dtypes(include="object"):
        check(not frame[column].map(callable).any(), f"Invalid value in {name}.{column}")
    values = frame.select_dtypes(include="number").to_numpy()
    check(not np.isinf(values).any(), f"Unexpected infinity in {name}")
    frame.to_csv(OUT / "tables" / (name + ".csv"), index=False, float_format="%.15g")


def baseline_tables(data, modal):
    """Compute the means of period modes separately from centroid totals."""
    for key, name, names, lo, hi in (
        ("A", "table_1_sources", SOURCE_NAMES, A_LOW, A_UP),
        ("D", "table_2_sectors", SECTOR_NAMES, D_LOW, D_UP),
    ):
        x = modal[key]
        central = data[key]
        check_close(defuzzify_tri(lo * x, x, hi * x), central, name)
        rows = []
        for i, label in enumerate(names):
            m = x[i].mean()
            row = {
                "source" if key == "A" else "sector": label,
                "periods": x.shape[1],
                "lower_factor": lo[i, 0],
                "upper_factor": hi[i, 0],
                "mean_lower_1000m3_per_period": lo[i, 0] * m,
                "mean_mode_1000m3_per_period": m,
                "mean_upper_1000m3_per_period": hi[i, 0] * m,
                "mean_centroid_1000m3_per_period": central[i].mean(),
                "annual_modal_1000m3": x[i].sum(),
                "annual_centroid_1000m3": central[i].sum(),
            }
            if key == "A":
                row.update(
                    mean_modal_risk=modal["R"][i].mean(),
                    mean_modal_cost_USD_per_1000m3=modal["C"][i].mean(),
                    mean_centroid_risk=data["R"][i].mean(),
                    mean_centroid_cost_USD_per_1000m3=data["C"][i].mean(),
                    annual_withdrawal_target_1000m3=data["L"][i].sum(),
                )
            else:
                row.update(
                    quality_limit=data["quality_limits"][i],
                    policy_coverage_floor=data["min_coverage"][i],
                    repair_priority=1 + data["priority_order"].index(i),
                    in_reuse_denominator=int(i in data["nonpotable_idx"]),
                )
            rows.append(row)
        save_table(name, rows)


def scenario_tables(cases):
    """Report source and sector factors before defuzzification, including both import multipliers."""
    base = build_case_data("baseline", False, 42)
    annual, periods, factors = [], [], []
    for scenario, d in cases.items():
        # The single-factor sensitivity changes only imported availability.
        sc = d["scenario"]
        modal = build_case_data(sc, False, 42)
        if scenario == "compound_single_import":
            modal["A"][3, 2:5] /= 1.08
        a, demand, limit = [d[k].sum(axis=0) for k in ("A", "D", "L")]
        check_close(d["budget"], 165 * demand, "Period budget")
        check_close(d["annual_gw_cap"], 0.92 * d["A"][1].sum(), "Annual groundwater target")
        check_close(d["L"], d["A"] * CAP_FACTOR, "Withdrawal targets")
        annual.append(
            dict(
                scenario=scenario,
                data_seed=d["seed"],
                main_case=int(sc == scenario),
                modal_availability_1000m3=modal["A"].sum(),
                modal_demand_1000m3=modal["D"].sum(),
                availability_1000m3=a.sum(),
                demand_1000m3=demand.sum(),
                withdrawal_target_1000m3=limit.sum(),
                demand_minus_availability_1000m3=demand.sum() - a.sum(),
                demand_minus_target_1000m3=demand.sum() - limit.sum(),
                imported_availability_1000m3=d["A"][3].sum(),
                annual_aquifer_target_1000m3=d["annual_gw_cap"],
                minimum_reuse_share=d["reuse_min_share"],
                sum_period_budgets_USD=d["budget"].sum(),
            )
        )
        for j in range(6):
            row = dict(
                scenario=scenario,
                period=j + 1,
                availability_1000m3=a[j],
                demand_1000m3=demand[j],
                withdrawal_target_1000m3=limit[j],
                demand_minus_availability_1000m3=demand[j] - a[j],
                demand_minus_target_1000m3=demand[j] - limit[j],
                budget_USD=d["budget"][j],
            )
            for s, label in enumerate(SOURCE_NAMES):
                row[label + "_withdrawal_fraction"] = CAP_FACTOR[s, j]
                row[label + "_target_1000m3"] = d["L"][s, j]
            periods.append(row)
        for key, quantity, low, high, unit in (
            ("A", "availability", A_LOW, A_UP, "1000 m3"),
            ("R", "risk", R_LOW, R_UP, "index"),
            ("C", "unit_cost", C_LOW, C_UP, "USD/1000 m3"),
            ("D", "demand", D_LOW, D_UP, "1000 m3"),
        ):
            names = SECTOR_NAMES if key == "D" else SOURCE_NAMES
            for i, entity in enumerate(names):
                for t in range(6):
                    ref = base[key][i, t]
                    mode = modal[key][i, t]
                    # Distinguish a common factor from the additional period/entity factor.
                    common = 1.0
                    if sc == "compound" and key == "D":
                        common = [1.0, 1.0, 1.02, 1.04, 1.03, 1.0][t]
                    if sc == "compound" and key == "A" and i == 3:
                        common = 1.08
                    lower = low[i, 0] * mode
                    upper = high[i, 0] * mode
                    if key == "R":
                        upper = min(1.60, upper)
                    check_close((lower + mode + upper) / 3, d[key][i, t], "Centroid mismatch")
                    factors.append(
                        dict(
                            scenario=scenario,
                            period=t + 1,
                            quantity=quantity,
                            entity=entity,
                            unit=unit,
                            baseline_mode=ref,
                            common_factor=common,
                            additional_factor=mode / ref / common,
                            net_factor=mode / ref,
                            lower_factor=low[i, 0],
                            upper_factor_before_risk_cap=high[i, 0],
                            lower=lower,
                            mode=mode,
                            upper=upper,
                            centroid=d[key][i, t],
                        )
                    )
    save_table("table_3_scenario_totals", annual[: len(SCENARIOS)])
    save_table("table_A2_annual_totals", annual)
    save_table("table_A2_period_totals_and_budgets", periods)
    save_table("table_A2_scenario_factors", factors)


def parameter_tables(d):
    """All weights are the primary experimental settings, not empirical estimates."""
    save_table(
        "table_A1_compatibility",
        [
            {"source": name, **dict(zip(SECTOR_NAMES, d["compatibility"][i]))}
            for i, name in enumerate(SOURCE_NAMES)
        ],
    )
    save_table(
        "table_A1_nomenclature",
        [
            ("s, j, t", "Source, demand sector, two-month period", "4, 5, 6"),
            ("x_sjt", "Allocated volume", "1000 m3"),
            ("A_st, D_jt, L_st", "Available supply, demand, withdrawal target", "1000 m3"),
            ("U_sj", "Maximum fraction of sector demand from one source", "fraction"),
            ("c_st, B_t", "Unit cost, two-month budget", "USD/1000 m3, USD"),
            ("r_st, q_j_max", "Source risk score, sector limit", "dimensionless"),
            ("cov_jt, gamma_j", "Delivered volume divided by demand, policy floor", "fraction"),
            ("G_max", "Annual aquifer target, 0.92 times annual availability", "1000 m3"),
            (
                "N, r_min",
                "Industrial and urban green sectors, minimum reuse share of their deliveries",
                "set, fraction",
            ),
            (
                "rho_jt, psi_st",
                "Delivered risk divided by sector limit, withdrawal divided by target",
                "ratio",
            ),
            (
                "C_n, V, E, P",
                "Normalised cost, vulnerability, environmental score, penalty",
                "dimensionless",
            ),
            ("F", "Primary objective to minimise", "dimensionless"),
            (
                "eta_L, eta_B, eta_gamma, eta_q, eta_G, eta_r",
                "Positive violations as specified in the constraints table",
                "fraction or relative excess",
            ),
            ("Pi_k", "Sum of finite persistence lifetimes in dimension k", "normalised distance"),
            ("phi", "100 times Pi_1 divided by (Pi_0 + 1e-9)", "structural index"),
            (
                "lambda_k, area",
                "Landscape level k, integral of summed first three H1 levels",
                "normalised distance, squared distance",
            ),
            ("epsilon", "Relative objective allowance for post-selection", "0.03"),
        ],
        ["symbol", "definition", "unit_or_value"],
    )
    bounds = [
        ("negative", "x_sjt >= 0", "Non-negative delivery"),
        ("compatibility", "x_sjt <= U_sj * D_jt", "Admissible source share"),
        ("supply", "sum_j x_sjt <= A_st", "Physical source availability"),
        ("demand", "sum_s x_sjt <= D_jt", "No excess supply to a sector"),
        ("withdrawal", "sum_j x_sjt / L_st - 1", "Limit pressure on sources"),
        ("budget", "sum_sj c_st * x_sjt / B_t - 1", "Control period cost, B_t = 165 * sum_j D_jt"),
        ("floor", "gamma_j - cov_jt", "Limit service deficits"),
        ("quality", "delivered_risk_jt / q_j_max - 1", "Limit relative risk"),
        ("aquifer", "sum_jt x_aquifer,jt / G_max - 1", "Limit annual pumping"),
        ("reuse", "1 - reuse_share / r_min", "Encourage non-potable reuse, r_min = 0.18"),
    ]
    save_table(
        "table_A1_constraints",
        [
            dict(
                constraint=k,
                status="hard" if k in HARD else "soft",
                bound_or_signed_violation=expression,
                treatment="repair" if k in HARD else "weight * mean(square(max(0, signed violation)))",
                cells_per_plan=CELLS[k],
                penalty_weight=W.get(k, ""),
                rationale=reason,
            )
            for k, expression, reason in bounds
        ],
    )
    save_table(
        "table_3a_weights",
        [
            dict(component=k, block="linear objective" if k not in SOFT else "squared penalty", weight=w)
            for k, w in W.items()
        ]
        + [
            dict(component=k, block=block, weight=w)
            for block, components in (
                (
                    "vulnerability",
                    [
                        ("shortage", 0.56),
                        ("normalised concentration", 0.24),
                        ("source stress capped at 1.5", 0.20),
                    ],
                ),
                (
                    "environment before division by 2",
                    [
                        ("supply-weighted risk ratio capped at 2", 0.58),
                        ("mean withdrawal ratio capped at 2", 0.42),
                    ],
                ),
            )
            for k, w in components
        ],
    )


def algorithm_tables(hard_checks, selected, raw):
    """Separate calls spent on a search from calls shared with its post-selector."""
    save_table(
        "table_A3_algorithm_settings",
        [
            (
                "MS",
                "none",
                "Cycle through balanced, cost, risk and reuse in blocks of 8",
                "Template perturbation with Gaussian SD 0.08, then normalised preferences with additive SD 0.04",
                "No local search, take lowest F",
            ),
            (
                "DE",
                "24",
                "Four noisy templates (SD 0.05), remainder uniform",
                "DE/rand/1/bin, scale 0.65 and CR 0.85 initially, redraw in [0.55,0.80) and [0.75,0.95) every 10 generations",
                "One forced coordinate, strict improvement, immediate update",
            ),
            (
                "GA",
                "24",
                "Four noisy templates (SD 0.05), remainder uniform",
                "Rank selection, 2 elites, single cut for each child, mutation probability 0.08 per variable with SD 0.18",
                "Probability 0.25 of mixing in 15% balanced template",
            ),
            (
                "FHO",
                "24",
                "Half templates, SD 0.07 for first four then 0.18, half uniform",
                "Top six parents, two retained, differential (0.40, scale 0.62, SD 0.03), blend (0.35, SD 0.04), restart (0.25), extra noise probability 0.30 with SD 0.12",
                "Every 8 generations refine top two. Per elite count one re-evaluation and up to two trials, initial SD 0.10",
            ),
            (
                "TFHO",
                "shared FHO",
                "Use the same FHO evaluation history",
                "Keep top 80 distinct allocations by F, deduplicated at 8 decimals. For sensitivity retain up to 160",
                "Filter F <= 1.03 * best F, then minimise (phi, area, F) lexicographically",
            ),
        ],
        ["method", "population", "initialisation", "operators", "selection_or_refinement"],
    )
    check((hard_checks.calls == 600).all(), "Evaluation budget mismatch")
    check((hard_checks[list(HARD)].max() <= 1e-7).all(), "Hard-bound violation")
    selectors = selected[selected.method == "TFHO"].set_index(["scenario", "seed"])
    # A 24-member initial population plus 8 generations between each
    # refinement. Two elites each use one current score and two trials.
    remaining = 600 - 24
    refinement_calls = 0
    while remaining > 8 * 24:
        remaining -= 8 * 24
        step = min(remaining, 2 * (1 + 2))
        remaining -= step
        refinement_calls += step
    records = []
    for sc in SCENARIOS:
        for method in METHODS:
            shared = method == "TFHO"
            calls = hard_checks[
                (hard_checks.scenario == sc) & (hard_checks.method == ("FHO" if shared else method))
            ]
            check(sorted(calls.seed.tolist()) == list(SEEDS), "Missing search counts")
            plans = raw.loc[(sc, slice(None), method), :]
            pool = selectors.loc[sc, "eligible"]
            records.append(
                dict(
                    scenario=sc,
                    method=method,
                    search_seeds=len(plans),
                    search_calls_per_seed=int(calls.calls.iloc[0]),
                    shared_search_with="FHO" if shared else "",
                    additional_objective_calls_for_postselection=0,
                    included_local_calls_per_search=refinement_calls if method in ("FHO", "TFHO") else 0,
                    independently_charged_calls_total=0 if shared else int(calls.calls.sum()),
                    max_hard_excess_1000m3=calls[list(HARD)].to_numpy().max(),
                    min_plans_audited=int(pool.min()) if shared else 0,
                    max_plans_audited=int(pool.max()) if shared else 0,
                    mean_search_s=plans.search_s.mean(),
                    mean_audit_s=plans.audit_s.mean(),
                    mean_total_s=plans.total_s.mean(),
                )
            )
    check(
        sum(r["independently_charged_calls_total"] for r in records) == hard_checks.calls.sum(),
        "Search calls counted twice",
    )
    save_table("table_A3_evaluations_and_timing", records)


def performance_tables(raw, stats, pairs, tests):
    """Use the bootstrap results directly and verify alignment with the plan records."""
    summaries, decomposed, estimates, paired = [], [], [], []
    for sc in SCENARIOS:
        ref = raw.loc[(sc, slice(None), "FHO"), :].mean()
        for method in METHODS:
            block = raw.loc[(sc, slice(None), method), :]
            avg = block.mean()
            out = dict(scenario=sc, method=method, n=len(block))
            for metric in ("F", "phi", "area", "coverage", "reuse", "direct_cost", "total_s"):
                s = stats.loc[(sc, method, metric)]
                check_close(s["mean"], avg[metric], "Stale summary for " + metric, 1e-9)
                check(int(s.n) == len(block), "Stale seed count")
                for field in ("mean", "sd", "mean_ci_low", "mean_ci_high"):
                    out[metric + "_" + field] = s[field]
            estimates.append(out)
            # Average scores and average contributions are distinct quantities.
            linear = block[["cost_norm", "vulnerability", "environment"]].to_numpy() @ DEFAULT[:3]
            reconstructed = linear + block.penalty.to_numpy()
            check_close(reconstructed, block.F, "Objective decomposition")
            decomposed.append(
                dict(
                    scenario=sc,
                    method=method,
                    n=len(block),
                    cost_norm=avg.cost_norm,
                    vulnerability=avg.vulnerability,
                    environment=avg.environment,
                    penalty=avg.penalty,
                    weighted_cost=avg.cost_norm * W["cost"],
                    weighted_vulnerability=avg.vulnerability * W["vulnerability"],
                    weighted_environment=avg.environment * W["environment"],
                    recorded_F=avg.F,
                    reconstructed_F=reconstructed.mean(),
                    max_abs_error_per_seed=np.abs(reconstructed - block.F).max(),
                )
            )
            row = dict(scenario=sc, method=method, n=len(block))
            row.update({"mean_" + k: v for k, v in avg.items()})
            row.update(
                {
                    "pct_change_" + k + "_vs_FHO": 100 * (avg[k] - ref[k]) / ref[k]
                    for k in ("F", "phi", "area", "direct_cost")
                }
            )
            row.update(
                {
                    "delta_" + k + "_vs_FHO": avg[k] - ref[k]
                    for k in ("coverage", "reuse", "switches", "distance")
                }
            )
            summaries.append(row)
        for metric in ("F", "phi", "area", "coverage", "reuse", "switches", "distance", "direct_cost"):
            diff = pairs.loc[(sc, "TFHO", "FHO", metric)]
            test_key = (sc, "TFHO", "FHO", metric)
            result = dict(
                scenario=sc,
                metric=metric,
                n=int(diff.n),
                FHO_mean=diff.right_mean,
                TFHO_mean=diff.left_mean,
                TFHO_minus_FHO=diff["mean"],
                difference_ci_low=diff.mean_ci_low,
                difference_ci_high=diff.mean_ci_high,
                pct_change_vs_FHO=diff["pct_change"],
                pct_ci_low=diff.pct_ci_low,
                pct_ci_high=diff.pct_ci_high,
            )
            check_close(
                result["pct_change_vs_FHO"],
                100 * result["TFHO_minus_FHO"] / result["FHO_mean"],
                "Incorrect paired percentage",
            )
            if test_key in tests.index:
                result.update(p_raw=tests.loc[test_key, "p_raw"], p_holm=tests.loc[test_key, "p_holm"])
            paired.append(result)
    save_table("table_3_benchmark_with_95pct_intervals", estimates)
    save_table("table_3a_objective_decomposition", decomposed)
    save_table("table_4_performance_means", summaries)
    save_table("table_4_paired_changes", paired)


def coverage_tables(data, raw, violations, allocations):
    sc, seed = "compound", 2
    cov, annual, metrics = {}, {}, []
    for method in ("FHO", "TFHO"):
        x = allocations[f"{sc}_{seed}_{method}"]
        cov[method] = x.sum(axis=0) / data["D"]
        annual[method] = x.sum(axis=2)
        plan = raw.loc[(sc, seed, method)]
        check_close(cov[method].mean(), plan.coverage, "Compound coverage")
        check_close(evaluate_primary(x, data)["objective"], plan.F, "Compound seed 2")
        check(
            (cov[method] < data["min_coverage"][:, None] - 1e-10).sum()
            == violations.loc[(sc, seed, method), "floor_count"],
            "Policy floor count",
        )
    rows, periods, volumes = [], [], []
    for j, label in enumerate(SECTOR_NAMES):
        floor = data["min_coverage"][j]
        a, b = cov["FHO"][j], cov["TFHO"][j]
        rows.append(
            dict(
                scenario=sc,
                seed=seed,
                sector=label,
                policy_coverage_floor=floor,
                FHO_mean=a.mean(),
                TFHO_mean=b.mean(),
                TFHO_minus_FHO=b.mean() - a.mean(),
                delta_percentage_points=100 * (b.mean() - a.mean()),
                FHO_periods_below_floor=int((a < floor - 1.0e-10).sum()),
                TFHO_periods_below_floor=int((b < floor - 1.0e-10).sum()),
                periods=len(a),
                FHO_min=a.min(),
                TFHO_min=b.min(),
            )
        )
        for t in range(len(a)):
            periods.append((sc, seed, label, t + 1, floor, a[t], b[t], b[t] - a[t]))
        for s, origin in enumerate(SOURCE_NAMES):
            left, right = annual["TFHO"][s, j], annual["FHO"][s, j]
            volumes.append((sc, seed, origin, label, right, left, left - right))
    for k in raw.columns:
        f, tf = [raw.loc[(sc, seed, method), k] for method in ("FHO", "TFHO")]
        metrics.append((sc, seed, k, f, tf, tf - f))
    save_table("table_5_coverage", rows)
    save_table(
        "table_5_period_detail",
        periods,
        ["scenario", "seed", "sector", "period", "policy_floor", "FHO", "TFHO", "TFHO_minus_FHO"],
    )
    save_table(
        "table_5_annual_allocations",
        volumes,
        ["scenario", "seed", "source", "sector", "FHO_1000m3", "TFHO_1000m3", "TFHO_minus_FHO_1000m3"],
    )
    save_table(
        "table_5_plan_metrics", metrics, ["scenario", "seed", "metric", "FHO", "TFHO", "TFHO_minus_FHO"]
    )


def appendix_tables(raw, stats, pairs, violations):
    rows, checks = [], []
    for sc in SCENARIOS:
        for metric in ("phi", "area"):
            for plan in ("FHO", "TFHO", "TFHO minus FHO"):
                s = (
                    stats.loc[(sc, plan, metric)]
                    if plan in METHODS
                    else pairs.loc[(sc, "TFHO", "FHO", metric)]
                )
                rows.append(
                    dict(
                        scenario=sc,
                        metric=metric,
                        estimate=plan,
                        n=int(s.n),
                        **{
                            key: s[key]
                            for key in (
                                "mean",
                                "mean_ci_low",
                                "mean_ci_high",
                                "median",
                                "median_ci_low",
                                "median_ci_high",
                            )
                        },
                    )
                )
        for method in METHODS:
            z = violations.loc[(sc, slice(None), method), :]
            for bound in HARD + SOFT:
                count = z[bound + "_count"]
                checks.append(
                    dict(
                        scenario=sc,
                        method=method,
                        constraint=bound,
                        n=len(z),
                        plans_violating=int((count > 0).sum()),
                        cells_violating=int(count.sum()),
                        cells_examined=len(z) * CELLS[bound],
                        mean_positive_part_all_cells=z[bound + "_mean"].mean(),
                        max_positive_part=z[bound + "_max"].max(),
                        unit=(
                            "1000 m3"
                            if bound in HARD
                            else ("fractional gap" if bound == "floor" else "relative")
                        ),
                        count_threshold=1.0e-7 if bound in HARD else 1.0e-10,
                    )
                )
    save_table("table_A1_violations", checks)
    save_table("table_A4_topology_with_95pct_intervals", rows)
    seed_pairs = read_table("stats/a4_pairs").set_index(["scenario", "seed"], verify_integrity=True)
    check(len(seed_pairs) == 90, "Incomplete paired data")
    for method in ("FHO", "TFHO"):
        for metric in ("phi", "area"):
            actual = raw.xs(method, level="method")[metric]
            check_close(seed_pairs.loc[actual.index, metric + "_" + method], actual, "Stale A4 pairs")
    save_table(
        "table_A4_seed_pairs",
        seed_pairs.reset_index()[
            [
                "scenario",
                "seed",
                "phi_FHO",
                "phi_TFHO",
                "phi_difference",
                "area_FHO",
                "area_TFHO",
                "area_difference",
            ]
        ],
    )
    compound = raw.loc[["compound"]].copy()
    counts = [k + "_count" for k in HARD + SOFT]
    save_table("table_A5_compound_by_seed", compound.join(violations[counts]).reset_index())


def export_tables():
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    index = pd.MultiIndex.from_product([SCENARIOS, SEEDS, METHODS], names=KEYS)
    raw = read_table("main").set_index(KEYS, verify_integrity=True)
    vio = read_table("violations").set_index(KEYS, verify_integrity=True)
    for frame in (raw, vio):
        check(len(frame) == len(index) and index.isin(frame.index).all(), "Expected 450 matched plans")
        check(np.isfinite(frame.to_numpy()).all(), "Non-finite plan data")
    raw, vio = raw.reindex(index), vio.reindex(index)
    check_close(100 * raw.p1 / (raw.p0 + 1.0e-9), raw.phi, "Structural index")
    check_close(raw.audit_s + raw.search_s, raw.total_s, "Timing")
    summary = read_table("stats/summary").set_index(
        ["scenario", "method", "metric"], verify_integrity=True
    )
    contrast_keys = ["scenario", "left", "right", "metric"]
    paired = read_table("stats/paired").set_index(contrast_keys, verify_integrity=True)
    tests = read_table("stats/tests").set_index(contrast_keys, verify_integrity=True)
    cases = {sc: case(sc) for sc in SCENARIOS}
    cases["compound_single_import"] = case("compound", "single")
    baseline_tables(cases["baseline"], build_case_data("baseline", False, 42))
    scenario_tables(cases)
    parameter_tables(cases["baseline"])
    algorithm_tables(read_table("hard_constraint_checks"), read_table("selectors"), raw)
    performance_tables(raw, summary, paired, tests)
    with np.load(OUT / "allocations.npz") as allocations:
        coverage_tables(cases["compound"], raw, vio, allocations)
    appendix_tables(raw, summary, paired, vio)
    print("Validated 450 plans, 90 matched pairs and 150 compound-scenario records.")


INK, MUTED, LIGHT, GRID = "#172F43", "#42576A", "#A1AFB8", "#DCE3EA"
BLUE, TEAL, RUST, GOLD, SLATE = "#124770", "#04766F", "#B24A29", "#976203", "#5C627A"

SCNAMES = ["Baseline", "Pollution", "Compound"]
PAIR = ["FHO", "TFHO"]
WIDTH = 7.2
DPI = 450
VOL = r"$10^3$ m$^3$"

FIGURE_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "font.weight": "normal",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": LIGHT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlepad": 7.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.pad": 3,
    "ytick.major.pad": 3,
    "axes.axisbelow": True,
    "grid.linewidth": 0.6,
    "grid.color": GRID,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "legend.labelcolor": INK,
    "legend.handlelength": 2.0,
    "legend.handletextpad": 0.55,
    "legend.columnspacing": 1.25,
    "legend.borderaxespad": 0.3,
    "lines.solid_capstyle": "round",
    "lines.linewidth": 1.5,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
    "axes.formatter.useoffset": False,
    "hatch.linewidth": 0.55,
}


def save_figure(fig, number):
    """Write both a Word-ready raster and an editable vector original."""
    (OUT / "figures").mkdir(exist_ok=True, parents=True)
    for suffix in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else {}
        fig.savefig(
            OUT / "figures" / f"figure_{number}.{suffix}",
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=0.055,
            metadata=metadata,
        )
    plt.close(fig)


def panel(ax, key, title, grid="y"):
    ax.set_title(f"({key})  {title}" if key else title, loc="left")
    if grid:
        ax.grid(axis=grid)
    return ax


def read(name, required):
    frame = pd.read_csv(OUT / name)
    missing = set(required.split()) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"{name}: empty table or missing fields {sorted(missing)}")
    return frame


def fig1(base):
    """One synthetic year. Volumes below are modal two-month totals."""
    syn = base["synthetic"]
    months = np.array(syn["months"])
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 4.9), gridspec_kw={"height_ratios": [1, 1.25]})
    fig.subplots_adjust(top=0.94, bottom=0.09, left=0.09, right=0.97, wspace=0.31, hspace=0.58)
    left, right = ax[0]
    panel(left, "a", "Monthly rainfall")
    panel(right, "b", "Monthly air temperature")
    for a, head, unit, ticks, limits in [
        (left, "rain", "mm", [0, 40, 80, 120], (0, 130)),
        (right, "temp", "°C", [18, 21, 24, 27, 30], (17, 30.5)),
    ]:
        a.set(
            xticks=months,
            xticklabels=list("JFMAMJJASOND"),
            ylim=limits,
            yticks=ticks,
            ylabel=unit,
            xlim=(0.4, 12.6),
        )
        peak = int(np.argmax(syn[head]))
        if head == "rain":
            a.bar(
                months, syn[head], width=0.72, color=[BLUE if i == peak else "#6D97AC" for i in range(12)]
            )
        else:
            a.plot(months, syn[head], color=RUST, marker="o", ms=5, mec="white", mew=0.75, linewidth=1.8)
            a.fill_between(months, 17, syn[head], color=RUST, alpha=0.065)
    series = [
        (BLUE, "-", "o"),
        (RUST, "--", "s"),
        (TEAL, "-.", "^"),
        (SLATE, ":", "D"),
        (GOLD, (0, (4, 1, 1, 1)), "v"),
    ]
    for j, (title, key, labels) in enumerate(
        [("Demand by sector", "D", SECTOR_NAMES), ("Availability by source", "A", SOURCE_NAMES)]
    ):
        a = panel(ax[1, j], "cd"[j], title)
        a.set(
            xticks=np.arange(1, 7),
            xlim=(0.7, 9.45),
            xlabel="Two-month period",
            ylabel=VOL,
            ylim=(0, 20700),
            yticks=np.arange(0, 20001, 5000),
        )
        a.yaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}"))
        a.tick_params(axis="y", labelsize=8)
        a.spines["bottom"].set_bounds(0.7, 6.16)
        a.grid(False)
        a.hlines(a.get_yticks(), 0.7, 6.10, color=GRID, lw=0.65, zorder=0)
        for i, row in enumerate(base[key]):
            col, style, marker = series[i]
            a.plot(
                np.arange(1, 7),
                row,
                color=col,
                marker=marker,
                ms=4,
                ls=style,
                linewidth=1.25,
                mec="white",
                mew=0.4,
            )
            y = row[-1]
            if key == "D":
                y += [0, 0, 100, 600, -850][i]
            a.plot([6.08, 6.42], [row[-1], y], color=col, lw=0.65)
            a.text(6.48, y, labels[i], ha="left", va="center", fontsize=8, color=col)
    save_figure(fig, 1)


def fig2(base):
    """Plot the two triangular memberships used as worked examples."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.27, top=0.89, wspace=0.26)
    for ax, key, title, suffix, low_factor, high_factor in [
        (axes[0], "a", "Reservoir availability", "A", A_LOW[0, 0], A_UP[0, 0]),
        (axes[1], "b", "Residential demand", "D", D_LOW[0, 0], D_UP[0, 0]),
    ]:
        panel(ax, key, title)
        modal = float(base[suffix][0, 2])
        low, high = modal * low_factor, modal * high_factor
        center = (low + modal + high) / 3
        span = high - low
        ax.plot(
            [low - 0.09 * span, low, modal, high, high + 0.09 * span], [0, 0, 1, 0, 0], color=BLUE, lw=1.8
        )
        ax.fill([low, modal, high], [0, 1, 0], color=BLUE, alpha=0.12)
        ax.axvline(center, color=RUST, ls=(0, (3.4, 2)), lw=1.6)
        ax.scatter([modal], [1], color=BLUE, edgecolor="white", s=30, linewidth=0.75, zorder=4)
        ax.set(
            xlim=(low - 0.09 * span, high + 0.09 * span),
            ylim=(-0.02, 1.1),
            xticks=[low, modal, high],
            yticks=[0, 0.5, 1],
            xlabel=f"Period 3 volume ({VOL})",
        )
        ax.xaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_formatter(mt.StrMethodFormatter("{x:.1f}"))
        ax.tick_params(axis="x", labelsize=8)
        if suffix == "A":
            ax.set_ylabel("Membership")
        ax.text(
            0.02 if suffix == "A" else 0.98,
            0.88,
            f"Centroid\n{center:,.2f}",
            va="top",
            ha="left" if suffix == "A" else "right",
            transform=ax.transAxes,
            color=RUST,
            fontsize=8.7,
        )
    fig.legend(
        [
            Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=4.5),
            Line2D([], [], color=RUST, lw=1.5, ls=(0, (3, 2))),
        ],
        ["Membership and mode", "Centroid"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.026),
    )
    save_figure(fig, 2)


COLORS = dict(zip(METHODS, [SLATE, TEAL, GOLD, BLUE, RUST]))
MARKERS = dict(zip(METHODS, ["s", "^", "P", "o", "D"]))


def fig3(main):
    """Each evaluation is attached to the incumbent after that very evaluation."""
    history = read("history.csv", "scenario seed method evaluation F")
    history = history.loc[history.scenario.eq("compound")]
    case = main.loc[main.scenario.eq("compound")]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.28), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.90, bottom=0.16, left=0.09, right=0.98, wspace=0.13, hspace=0.48)
    for index, method in enumerate(METHODS[:-1]):
        series = (
            history.loc[history.method.eq(method)]
            .pivot(index="evaluation", columns="seed", values="F")
            .sort_index()
            .sort_index(axis=1)
        )
        x = series.index.to_numpy()
        if not np.array_equal(x, np.arange(1, 601)) or series.isna().any().any():
            raise ValueError(f"Incomplete call-by-call history for {method}.")
        if np.any(np.diff(series.to_numpy(), axis=0) > 1e-10):
            raise ValueError(f"{method}: incumbent loss increases.")
        final = case.loc[case.method.eq(method)].set_index("seed").F.reindex(series.columns)
        np.testing.assert_allclose(series.iloc[-1], final, atol=1e-9, rtol=1e-8)
        q1, med, q3 = np.quantile(series.to_numpy(), [0.25, 0.5, 0.75], axis=1)
        color = COLORS[method]
        a = panel(axes.ravel()[index], "abcd"[index], method)
        a.fill_between(x, q1, q3, step="post", alpha=0.19, color=color, linewidth=0)
        a.step(x, med, where="post", color=color, lw=1.55)
        a.scatter([x[-1]], [med[-1]], color=color, s=18, zorder=3, lw=0.5, edgecolor="white")
        a.set_xscale("log")
        a.set_xticks([1, 5, 20, 100, 600], labels=["1", "5", "20", "100", "600"])
        a.set_xlim(0.95, 680)
        a.xaxis.set_minor_locator(mt.NullLocator())
        a.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
        a.text(
            1,
            1.045,
            f"Final median  {med[-1]:.4f}",
            ha="right",
            va="bottom",
            transform=a.transAxes,
            fontsize=8.2,
            color=color,
        )
        if index % 2 == 0:
            a.set_ylabel(r"Best $F_0$ so far")
        if index >= 2:
            a.set_xlabel("Objective evaluations (log scale)")
    fig.legend(
        [Line2D([], [], color=INK, lw=1.8), Patch(facecolor="#BDCFDA", edgecolor="none")],
        ["Median", "Interquartile range"],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.53, -0.021),
    )
    save_figure(fig, 3)


def _point_labels(ax, x, y, labels):
    """Find room for short direct labels without obscuring the other markers."""
    ax.figure.canvas.draw()
    points = ax.transData.transform(np.c_[x, y])
    frame = ax.bbox
    chosen = []
    for (xx, yy), label in zip(points, labels):
        w = max(21, 7.2 * len(label) + 2)
        h = 14
        candidates = [
            (11, -h / 2),
            (-w - 11, -h / 2),
            (-0.5 * w, 11),
            (-0.5 * w, -h - 11),
            (8, 8),
            (8, -h - 8),
            (-w - 8, 8),
            (-w - 8, -h - 8),
        ]

        def cost(xy):
            x0, y0 = xx + xy[0], yy + xy[1]
            x1, y1 = x0 + w, y0 + h
            boundary = sum(
                [
                    max(frame.xmin - x0, 0),
                    max(x1 - frame.xmax, 0),
                    max(frame.ymin - y0, 0),
                    max(y1 - frame.ymax, 0),
                ]
            )
            collision = sum(
                (min(x1, bx1) - max(x0, bx0) > -3 and min(y1, by1) - max(y0, by0) > -2)
                for bx0, by0, bx1, by1 in chosen
            )
            occupied = np.count_nonzero(
                (points[:, 0] > x0 - 7)
                & (points[:, 0] < x1 + 7)
                & (points[:, 1] > y0 - 7)
                & (points[:, 1] < y1 + 7)
            )
            return boundary * 20 + 100 * (collision + occupied)

        dx, dy = min(candidates, key=cost)
        chosen.append((xx + dx, yy + dy, xx + dx + w, yy + dy + h))
        point = ax.transData.inverted().transform([xx, yy])
        ax.annotate(
            label,
            xy=point,
            xytext=((dx + w / 2) * 72 / ax.figure.dpi, (dy + h / 2) * 72 / ax.figure.dpi),
            ha="center",
            va="center",
            textcoords="offset points",
            color=INK,
            fontsize=8.1,
            fontweight="bold",
        )


def fig4(main):
    """Show method means separately from the objective–index frontier for one run."""
    compound = main.loc[main.scenario.eq("compound")]
    summary = (
        compound.groupby("method")[["F", "phi", "total_s", "search_s", "audit_s"]].mean().loc[METHODS]
    )
    catalogue = read("archive.csv", "scenario seed rank F phi pareto eligible")
    records = catalogue.loc[(catalogue.scenario == "compound") & (catalogue.seed == 2)].copy()
    if records["rank"].nunique() != 160:
        raise ValueError("Expected 160 distinct archive ranks.")
    frontier = records.loc[records.pareto == 1].sort_values("phi")
    eligible = records.eligible == 1
    fig = plt.figure(figsize=(WIDTH, 4.82))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.24, 0.80],
        left=0.105,
        right=0.98,
        top=0.935,
        bottom=0.095,
        wspace=0.37,
        hspace=0.85,
    )
    a = panel(fig.add_subplot(gs[0, 0]), "a", "Compound means", "both")
    b = panel(fig.add_subplot(gs[0, 1]), "b", "Compound archive, seed 2", "both")
    c = panel(fig.add_subplot(gs[1, :]), "c", "Mean elapsed time per plan", "x")
    for key, row in summary.iterrows():
        a.scatter(
            row.phi,
            row.F,
            color=COLORS[key],
            marker=MARKERS[key],
            s=45,
            edgecolor="white",
            linewidth=0.55,
            zorder=3,
        )
    a.margins(x=0.16, y=0.15)
    for flag, fill, legend in [(False, "#CBD5DB", "Outside rule"), (True, TEAL, "Eligible")]:
        part = records.loc[eligible == flag]
        b.scatter(
            part.phi,
            part.F,
            s=13,
            color=fill,
            marker="o" if not flag else "^",
            linewidth=0.22,
            edgecolor="white",
            alpha=0.82,
            label=legend,
        )
    b.plot(
        frontier.phi, frontier.F, color=INK, lw=1.06, drawstyle="steps-post", label="Frontier", zorder=3
    )
    b.scatter(frontier.phi, frontier.F, facecolor="none", edgecolor=INK, linewidth=0.7, s=24, zorder=4)
    example = compound.loc[compound.seed == 2].set_index("method")
    for method in PAIR:
        row = example.loc[method]
        b.scatter(
            row.phi,
            row.F,
            marker=MARKERS[method],
            color=COLORS[method],
            s=42,
            edgecolor="white",
            lw=0.7,
            zorder=5,
        )
    b.margins(x=0.07, y=0.09)
    for ax in [a, b]:
        ax.set_xlabel(r"Structural index $\varphi$")
        ax.set_ylabel(r"Objective $F_0$")
        ax.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
        ax.xaxis.set_major_locator(mt.MaxNLocator(nbins=5))
    b.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        fontsize=7.6,
        handlelength=1.2,
        columnspacing=0.74,
        handletextpad=0.33,
    )
    y = np.arange(len(summary))
    c.barh(y, summary.total_s, color=[COLORS[k] for k in summary.index], height=0.6)
    c.set_yticks(y, labels=summary.index)
    c.invert_yaxis()
    c.set_xlim(0, summary.total_s.max() * 1.32)
    c.set_xlabel("Seconds")
    c.spines["left"].set_visible(False)
    c.tick_params(axis="y", length=0)
    for i, seconds in enumerate(summary.total_s):
        c.text(
            seconds + summary.total_s.max() * 0.012,
            i,
            f"{seconds:.4g}",
            ha="left",
            va="center",
            fontsize=8.1,
        )
    _point_labels(a, summary.phi.to_numpy(), summary.F.to_numpy(), list(summary.index))
    save_figure(fig, 4)


def _paired_intervals(frame, column):
    """Reproduce the paired bootstrap in section 6 exactly."""
    output = []
    for scenario in SCENARIOS:
        block = (
            frame.loc[(frame.scenario == scenario) & frame.method.isin(PAIR)]
            .pivot(index="seed", columns="method", values=column)
            .sort_index()
        )
        if block.isna().any().any() or len(block) != 30:
            raise ValueError("Paired figure requires all thirty seeds.")
        diff = (block.TFHO - block.FHO).to_numpy()
        indices = np.random.default_rng(260107).integers(0, len(block), size=(10000, len(block)))
        lo, hi = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
        output.append([lo, diff.mean(), hi])
    return np.array(output).T


def fig5(main):
    """Display all method distributions and pair the two post-search choices explicitly."""
    patterns = dict(zip(METHODS, ["..", "///", "\\\\\\", "", "xx"]))

    def boxstyle(key):
        return dict(
            facecolor=to_rgba(COLORS[key], 0.20 if patterns[key] else 0.45),
            edgecolor=COLORS[key],
            hatch=patterns[key],
            lw=0.75,
        )

    fig = plt.figure(figsize=(WIDTH, 6.18))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.05, 1.05, 0.9],
        left=0.13,
        right=0.98,
        top=0.91,
        bottom=0.085,
        wspace=0.5,
        hspace=0.63,
    )
    for k, (field, heading, label) in enumerate(
        [("F", "Final objective", r"$F_0$"), ("phi", "Structural index", r"$\varphi$")]
    ):
        a = panel(fig.add_subplot(gs[k, :]), "ab"[k], heading)
        for idx, sc in enumerate(SCENARIOS):
            part = main.loc[main.scenario == sc]
            for m, method in enumerate(METHODS):
                values = part.loc[part.method == method, field].to_numpy()
                x = idx * 6 + m
                col = COLORS[method]
                a.boxplot(
                    [values],
                    positions=[x],
                    widths=0.63,
                    patch_artist=True,
                    showfliers=True,
                    whis=1.5,
                    manage_ticks=False,
                    boxprops=boxstyle(method),
                    whiskerprops=dict(color=col, lw=1),
                    capprops=dict(color=col, lw=1),
                    medianprops=dict(color=INK, lw=1.35),
                    flierprops=dict(
                        marker="o",
                        markeredgecolor=col,
                        markerfacecolor="none",
                        markeredgewidth=0.75,
                        markersize=3,
                    ),
                )
        for sep in [5, 11]:
            a.axvline(sep, lw=0.65, color=GRID)
        a.set(xlim=(-0.85, 16.85), ylabel=label, xticks=[2, 8, 14], xticklabels=SCNAMES)
        a.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
        b = panel(fig.add_subplot(gs[2, k]), "cd"[k], f"Paired change in {label}", "x")
        lo, mean, hi = _paired_intervals(main, field)
        b.axvline(0, color=MUTED, lw=0.9, ls=(0, (3, 2)))
        b.errorbar(
            mean,
            np.arange(3),
            xerr=[mean - lo, hi - mean],
            color=BLUE,
            ecolor=BLUE,
            fmt="o",
            ms=5.5,
            capsize=3.5,
            elinewidth=1.5,
            markeredgecolor="white",
            markeredgewidth=1,
        )
        b.set(ylim=(2.52, -0.52), yticks=np.arange(3), yticklabels=SCNAMES, xlabel="TFHO − FHO")
        b.margins(x=0.14)
        b.xaxis.set_major_locator(mt.MaxNLocator(nbins=4))
    fig.legend(
        [Patch(**boxstyle(key)) for key in METHODS],
        METHODS,
        loc="upper center",
        bbox_to_anchor=(0.545, 1.025),
        ncol=5,
        handlelength=1.1,
    )
    save_figure(fig, 5)


def fig6(main):
    """Single-run persistence, conditional null and pooled visual comparison."""
    bars = read("intervals.csv", "scenario seed method birth death lifetime")
    null = read("null.csv", "scenario seed method rep max_life")
    runs = main.loc[main.method.isin(PAIR)].copy()
    sample = runs.loc[(runs.scenario == "compound") & (runs.seed == 2)].set_index("method")
    groups, null_bands = {}, {}
    for name in PAIR:
        part = bars.loc[
            (bars.scenario == "compound") & (bars.seed == 2) & (bars.method == name)
        ].sort_values("lifetime", ascending=False)
        np.testing.assert_allclose(part.death - part.birth, part.lifetime, rtol=1e-6, atol=1e-9)
        groups[name] = part
        dist = null.loc[
            (null.scenario == "compound") & (null.seed == 2) & (null.method == name), "max_life"
        ].dropna()
        if len(dist) != 199:
            raise ValueError(f"Missing null maximum lifetimes for {name}.")
        null_bands[name] = np.quantile(dist, [0.025, 0.975])
    together = pd.concat(groups.values(), ignore_index=True)
    bmin, dmax = (together.birth.min(), together.death.max()) if len(together) else (0.0, 1.0)
    width = max(dmax - bmin, 0.05)
    left, right = max(0, bmin - 0.09 * width), dmax + 0.09 * width
    upper = max(right, max(list(null_bands[k])[1] for k in PAIR) + bmin + 0.20 * width)
    lines = ["-", "--", ":"]
    fig, grid = plt.subplots(3, 2, figsize=(WIDTH, 7.35))
    fig.subplots_adjust(left=0.10, right=0.965, bottom=0.10, top=0.96, wspace=0.36, hspace=0.67)
    max_amp = max(together.lifetime.max() / 2 if len(together) else 0, 0.001)
    for i, name in enumerate(PAIR):
        records = groups[name]
        lo, hi = null_bands[name]
        x = np.linspace(left, right, 501)
        ax = panel(grid[0, i], "ab"[i], f"{name}  H₁ intervals", "both")
        ax.fill_between(x, x + lo, x + hi, facecolor="#DCE4EB", edgecolor="#ACBDC8", lw=0.5)
        ax.plot(x, x, color=MUTED, lw=1, ls=(0, (4, 2)))
        ax.scatter(
            records.birth,
            records.death,
            color=COLORS[name],
            marker=MARKERS[name],
            s=40,
            edgecolors="white",
            linewidths=0.65,
            zorder=4,
        )
        ax.set(xlim=(left, right), ylim=(left, upper), xlabel="Birth", ylabel="Death")
        for axis in [ax.xaxis, ax.yaxis]:
            axis.set_major_locator(mt.MaxNLocator(nbins=5))
        intervals = list(zip(records.birth, records.death))
        xx, levels = persistence_landscape(intervals, k_max=3)
        np.testing.assert_allclose(
            np.trapezoid(levels.sum(axis=0), xx), sample.at[name, "area"], atol=1e-9, rtol=1e-5
        )
        landscape = panel(grid[1, i], "cd"[i], f"{name}  landscape")
        for layer, values in enumerate(levels):
            landscape.plot(
                xx,
                values,
                color=[COLORS[name], TEAL, INK][layer],
                lw=1.4,
                ls=lines[layer],
                label=r"$\lambda_{" + str(layer + 1) + "}$",
            )
        landscape.set(
            xlim=(left, right), ylim=(0, max_amp * 1.14), xlabel="Filtration distance", ylabel="Amplitude"
        )
        landscape.xaxis.set_major_locator(mt.MaxNLocator(nbins=5))
        landscape.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
        if not len(intervals):
            for aa in [landscape, ax]:
                aa.text(
                    0.5,
                    0.5,
                    "No positive H₁ intervals",
                    fontsize=8.2,
                    ha="center",
                    va="center",
                    transform=aa.transAxes,
                )
    ax = panel(grid[2, 0], "e", "H₁ lifetimes by rank", "x")
    n_features = max(1, *(len(groups[method]) for method in PAIR))
    dbar = 0.45
    for i, method in enumerate(PAIR):
        values = groups[method].lifetime.to_numpy()
        y = np.arange(len(values)) + (i - 0.5) * dbar
        ax.barh(
            y,
            values,
            height=dbar * 0.76,
            edgecolor=COLORS[method],
            lw=0.7,
            facecolor=COLORS[method] if i == 0 else to_rgba(COLORS[method], 0.14),
        )
        for yy, val in zip(y, values):
            ax.text(
                val + 0.037 * max_amp,
                yy,
                f"{val:.4f}",
                fontsize=7.75 if n_features <= 7 else 7,
                ha="left",
                va="center",
                color=COLORS[method],
            )
    ax.set(
        xlim=(0, max_amp * 2.79),
        ylim=(n_features - 0.5, -0.5),
        xlabel="Death − birth",
        yticks=np.arange(n_features),
        yticklabels=[str(i + 1) for i in range(n_features)],
    )
    ax.xaxis.set_major_locator(mt.MaxNLocator(nbins=4))
    scatter = panel(grid[2, 1], "f", "All paired runs", "both")
    for name in PAIR:
        for j, scenario in enumerate(SCENARIOS):
            part = runs[(runs.scenario == scenario) & (runs.method == name)]
            scatter.scatter(
                part.phi,
                part.area * 1e4,
                marker=["o", "s", "^"][j],
                s=17,
                facecolors=COLORS[name] if name == "FHO" else "none",
                edgecolors=COLORS[name],
                linewidth=0.75,
                alpha=0.73,
            )
    scatter.set(xlabel=r"Structural index $\varphi$", ylabel=r"Area $\times\,10^4$")
    scatter.xaxis.set_major_locator(mt.MaxNLocator(nbins=5))
    scatter.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
    handles = [
        Line2D([], [], color=INK, ls="-", lw=1.4, label=r"$\lambda_1$"),
        Line2D([], [], color=TEAL, ls="--", lw=1.4, label=r"$\lambda_2$"),
        Line2D([], [], color=INK, ls=":", lw=1.4, label=r"$\lambda_3$"),
    ]
    fig.legend(
        handles=[
            Patch(facecolor="#DCE4EB", edgecolor="#ACBDC8", label="95% null range of maximum lifetime")
        ]
        + handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.066),
        ncol=4,
        fontsize=8.2,
    )
    handles = [
        Line2D([], [], marker="o", color=BLUE, lw=0, ms=5.5, label="FHO"),
        Line2D([], [], marker="o", mec=RUST, mfc="none", lw=0, ms=5.5, label="TFHO"),
    ]
    for k, title in enumerate(SCNAMES):
        handles += [Line2D([], [], marker=["o", "s", "^"][k], color=MUTED, lw=0, ms=5.5, label=title)]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        handlelength=1.0,
        bbox_to_anchor=(0.53, -0.009),
        fontsize=8.4,
    )
    save_figure(fig, 6)


def fig7():
    """Annual volumes use identical colour limits. Totals use the unrounded arrays."""
    with np.load(OUT / "allocations.npz", allow_pickle=False) as store:
        annual = np.array([store[f"compound_2_{key}"] for key in PAIR])
    if annual.shape != (2, 4, 5, 6) or not np.isfinite(annual).all() or annual.min() < -1e-9:
        raise ValueError("Invalid source-sector allocations in the example run.")
    totals = annual.sum(axis=3)
    vmax = np.ceil(totals.max() / 5000) * 5000
    if vmax <= 0:
        raise ValueError("No volume in either allocation.")
    palette = LinearSegmentedColormap.from_list(
        "sequential", ["#F4F8FA", "#BCDCD9", "#599DAD", "#2D617F", "#12344F"]
    )
    fig = plt.figure(figsize=(WIDTH, 5.94))
    grid = fig.add_gridspec(
        3,
        2,
        left=0.16,
        right=0.88,
        top=0.95,
        bottom=0.085,
        height_ratios=[1, 1, 1.14],
        width_ratios=[18, 0.65],
        wspace=0.11,
        hspace=0.77,
    )
    columns = ["Residential", "Industrial", "Commercial", "Public services", "Urban green"]
    for k, name in enumerate(PAIR):
        ax = panel(fig.add_subplot(grid[k, 0]), "ab"[k], f"{name}  annual allocation", None)
        im = ax.pcolormesh(
            np.arange(6) - 0.5,
            np.arange(5) - 0.5,
            totals[k],
            cmap=palette,
            shading="flat",
            vmin=0,
            vmax=vmax,
            edgecolor="white",
            linewidth=1.25,
        )
        ax.invert_yaxis()
        for (i, j), value in np.ndenumerate(totals[k]):
            txt = f"{value:,.0f}" if value >= 0.5 or value == 0 else "<1"
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=8.8,
                color="white" if value / vmax >= 0.53 else INK,
            )
        ax.set(xticks=np.arange(5), xticklabels=columns, yticks=np.arange(4), yticklabels=SOURCE_NAMES)
        ax.tick_params(which="both", length=0)
        ax.tick_params(axis="x", labelsize=8.3)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(grid[0:2, 1]))
    cb.solids.set_rasterized(False)
    cb.set_label(f"Annual volume ({VOL})")
    cb.ax.yaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}"))
    cb.outline.set_visible(False)
    ax = panel(fig.add_subplot(grid[2, :]), "c", "Annual totals by source", "x")
    volume = totals.sum(axis=2)
    peak = volume.max()
    for k, name in enumerate(PAIR):
        y = np.arange(4) + (k - 0.5) * 0.35
        ax.barh(y, volume[k], height=0.32, color=COLORS[name], label=name)
        for yy, xx in zip(y, volume[k]):
            ax.text(xx + 0.013 * peak, yy, f"{xx:,.0f}", ha="left", va="center", fontsize=8.2)
    ax.set(
        xlim=(0, 1.23 * peak),
        ylim=(3.5, -0.5),
        yticks=np.arange(4),
        yticklabels=SOURCE_NAMES,
        xlabel=f"Annual volume ({VOL})",
    )
    ax.xaxis.set_major_locator(mt.MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.02), ncol=2, handlelength=1.1, fontsize=8.4)
    save_figure(fig, 7)


def export_figures(numbers=range(1, 8)):
    """Regenerate selected figures. All source values are read before plotting."""
    numbers = sorted(set(numbers))
    if 1 in numbers or 2 in numbers:
        base = build_case_data("baseline", use_fuzzy=False, seed=42)
    if any(num in numbers for num in (3, 4, 5, 6)):
        records = read("main.csv", "scenario seed method F phi area search_s audit_s total_s")
        if len(records) != 450 or records.duplicated(["scenario", "seed", "method"]).any():
            raise ValueError("Expected exactly 450 distinct scenario–seed–method records.")
    for num in numbers:
        if num <= 2:
            {1: fig1, 2: fig2}[num](base)
        elif num <= 6:
            {3: fig3, 4: fig4, 5: fig5, 6: fig6}[num](records)
        else:
            fig7()
        print(f"Figure {num} of 7 saved in PNG and PDF.", flush=True)


# ====================================================================================
# 9. Constraint checks, archive audit, objective reconstruction and reference comparison
# ====================================================================================


def audit_results():
    main = pd.read_csv(OUT / "main.csv")
    with np.load(OUT / "allocations.npz", allow_pickle=False) as stored:
        data = {key: stored[key] for key in stored.files}
    assert len(main) == len(data) == 450
    audit = []
    comp = []
    rows = []
    check = []
    for sc in SCENARIOS:
        d = case(sc)
        for t in range(6):
            D = d["D"][:, t]
            L = d["L"][:, t].sum()
            required = D @ d["min_coverage"]
            rows.append(
                dict(scenario=sc, period=t + 1, volume_to_meet_floors=required, cap=L, gap=required - L)
            )
        for seed in range(1, 31):
            z, _ = search(d, "FHO", seed)
            unique = len(top(z, 600, 600)[0])
            f, x = top(z, 600, 160)
            n = int(np.sum(f[:80] <= 1.03 * f[0]))
            with np.load(OUT / "archives" / f"{sc}_{seed}.npz") as a:
                assert np.allclose(f, a["f"], rtol=0, atol=1e-9) and np.allclose(
                    x, a["x"], rtol=1e-9, atol=1e-7
                ), "Different archive. Check numerical backend and software versions."
            p = features(x[:n], d)
            audit.append(
                dict(
                    scenario=sc,
                    seed=seed,
                    distinct=unique,
                    duplicates=600 - unique,
                    eligible=n,
                    objective_ties=len(f) - len(np.unique(f)),
                    minimum_phi_ties=int(np.sum(p["phi"] == min(p["phi"])) - 1),
                )
            )
            for method in ["FHO", "TFHO", "DE", "MS", "GA"]:
                xv = data[f"{sc}_{seed}_{method}"]
                a = evaluate_primary(xv, d)
                r = main.query("scenario==@sc and seed==@seed and method==@method").iloc[0]
                diagnostics(xv, d)
                v = features(xv, d)
                for k in v:
                    assert np.isclose(v[k][0], r[k], rtol=1e-9, atol=1e-10)
                rel = 0.36 * r.cost_norm + 0.34 * r.vulnerability + 0.30 * r.environment + r.penalty
                assert abs(a["objective"] - r.F) < 1e-10 and abs(rel - r.F) < 1e-10
                q = clouds(xv, d)[0, :, :4]
                check.append(
                    dict(
                        scenario=sc,
                        seed=seed,
                        method=method,
                        F=r.F,
                        rebuilt=rel,
                        error=abs(rel - r.F),
                        zero_flows=sum(q.sum(1) == 0),
                        ties=sum((q == q.max(1, keepdims=True)).sum(1) > 1),
                    )
                )
    pd.DataFrame(check).to_csv(OUT / "reconstruction.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "duplicates.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "service_balance.csv", index=False)
    # Compare the same 12 end-use cells at their sector limits and the common illustrative nitrate limit.
    for _, r in pd.read_csv(OUT / "nitrate_screen.csv").iterrows():
        z = np.array([[r[f"{j}_P{t}_mg_N_L"] for t in range(1, 7)] for j in ["res", "public"]])
        risk = z * 0.45 / 11
        q = np.array([0.45, 0.50])[:, None]
        comp.append(
            dict(
                scenario=r.scenario,
                seed=r.seed,
                method=r.method,
                sector_events=int((risk > q + 1e-10).sum()),
                common_events=int((z > 11 + 1e-9).sum()),
                public_extra=int(((risk[1] <= 0.5 + 1e-10) & (z[1] > 11 + 1e-9)).sum()),
            )
        )
    c = pd.DataFrame(comp)
    assert (c.common_events == c.sector_events + c.public_extra).all()
    c.to_csv(OUT / "screen_comparison.csv", index=False)


def check_data(results: Path):
    totals = {
        "baseline": (253632.94028649, 254391.06774016, 220596.88440336),
        "pollution": (252238.28589433, 254391.06774016, 219397.05568502),
        "compound": (247449.42841244, 260559.71083270, 216167.14839325),
    }
    cases = {}
    for scenario, expected in totals.items():
        data = build_case_data(scenario, use_fuzzy=True, seed=42)
        observed = [data[k].sum() for k in ("A", "D", "L")]
        np.testing.assert_allclose(observed, expected, atol=1e-7, rtol=0)
        cases[scenario] = case(scenario)

    main = pd.read_csv(results / "main.csv")
    keys = ["scenario", "seed", "method"]
    methods = ("MS", "DE", "GA", "FHO", "TFHO")
    expected = pd.MultiIndex.from_product([list(totals), range(1, 31), methods], names=keys)
    if not main.set_index(keys).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected all 450 scenario, seed and method combinations exactly once.")
    residuals = []
    with np.load(results / "allocations.npz", allow_pickle=False) as plans:
        if len(plans.files) != len(main):
            raise ValueError("Unexpected allocation count.")
        for row in main.itertuples(index=False):
            name = f"{row.scenario}_{row.seed}_{row.method}"
            x = plans[name]
            if x.shape != (4, 5, 6) or not np.isfinite(x).all():
                raise ValueError(f"Invalid allocation for {name}")
            score = evaluate_primary(x, cases[row.scenario])["objective"]
            residuals.append(abs(score - row.F))
    np.testing.assert_allclose(residuals, 0, atol=1e-10, rtol=0, equal_nan=False)
    hard = pd.read_csv(results / "hard_constraint_checks.csv")
    if (
        not hard.set_index(keys)
        .index.sort_values()
        .equals(expected[expected.get_level_values("method") != "TFHO"].sort_values())
    ):
        raise ValueError("Expected one constraint check per independent search.")
    excess = hard[["negative", "compatibility", "supply", "demand"]].to_numpy()
    if not (hard.calls == 600).all() or not np.isfinite(excess).all() or excess.max() > 1e-7:
        raise ValueError("Evaluation count or hard bound check failed.")
    matched = main.pivot(index=["scenario", "seed"], columns="method", values="F")
    if ((matched.TFHO < matched.FHO - 1e-10) | (matched.TFHO > 1.03 * matched.FHO + 1e-10)).any():
        raise ValueError("An archive selection violates the 3% tolerance.")
    tests = pd.read_csv(results / "stats" / "tests.csv")
    if len(tests) != 18 or not (tests.n == 30).all() or not (tests.family_size == 18).all():
        raise ValueError("Incomplete paired test family.")
    print(f"Verified three input totals per scenario and {hard.calls.sum():,} recorded evaluations.")
    print(f"Recomputed all 450 final objectives. Maximum absolute error {max(residuals):.3g}.")


# Independent numerical cross-check against PJOES_R1_Code_Data_and_Results.zip.
# These reference hashes are used ONLY after generation; no stored results are inputs.
# Each CSV hash represents ordered columns and values. Array hashes omit ZIP metadata.
_R1_PRIMARY_CSV = {
    "main.csv": "457295c4d4eb6c068ea07375a7e3ef5bc6ce2c9720f81b9526d85868a68881fa",
    "history.csv": "ee72352f5a2182d930edd33b987efc06cc56ab22319f3e4e9d4a675621967584",
    "duplicates.csv": "5e30d040efaab9bddc1064cbbfb59aa26ecc7364a48e66eba39a1ebb139fb153",
    "reconstruction.csv": "6a039dda5ffb1a14d93e1d5f2e58611b4e08d6af4b35cf74d3ced6bb6866d4d3",
    "stats/summary.csv": "e8964e07cac3d1109bbd84dd52e70a663a0eb433716c3b9f0839ab5c3d932fed",
    "stats/a4_pairs.csv": "4e354341132cc68ef0e9f71977afa29b3c3dc7c7bbd5367b904acab583626fe4",
    "stats/paired.csv": "6b932126531d0e6206b82e21d3f2ab03731bdb96009ba9a3503f42255dfdd261",
    "stats/tests.csv": "ce03b9b4ec02bb624ab08d0e24026ccf0799f2f1d6b0e0d5765b98523ff438b3",
    "stats/correlations.csv": "edf3d22a2577212c08f04f7b0da3d5c7b73507b2df79aa991c97fa305e7c457f",
    "selectors.csv": "e93ac3af4a12c07c7a1d8fd1584da005871dcdb62b7a1683138b58081f014642",
    "archive.csv": "fc1c1a31bcdb86eb5696cfff0c4f600202a8f38803a486519a986185ced45c11",
    "violations.csv": "d764f7d42c3d3195f77427f22b8f81327520c1530671df26c5d44190710a9877",
    "geometry.csv": "0e860488c85d62746eb293bc5e68f8a99b1d621712de1b9932d8443d9d2954c0",
    "perturbation.csv": "07b6e94d85b3b20c703acdb4f1bae872fd13bf57665114fce3fa39f982c1becb",
    "null.csv": "d4bac243a40f6b1dff80fe5ffff5df5718b7c311f5045282ec61264f319a4626",
    "tolerance.csv": "3c56d579eec923879a32d35563b09d1785351e855d6dc820bc5e103648529a3c",
    "budget_population.csv": "c9794f66fe6d0a0eb481ad399235388b573708dd33f3685785a5ddf9e0c45aa0",
    "weight_sensitivity.csv": "706ef5f0d7ee235ded91e158bd52ba126e08f7e895a9da424e24ef58044267d1",
    "single_import.csv": "dc7dfe4d4c21091fa298ad62d1effa74c2ff95c37f82313b97a5336add717773",
    "nitrate_screen.csv": "6aedc4547aabf54c29af95366f94ca8b9635ebe61fdfc415f3469bf35bf118f5",
    "screen_comparison.csv": "41ec267a5b67bdd128558a55fdee099fe153f1291de6bc957e7af1e336c10627",
    "repair_check.csv": "184dbd4429e37f5432ff7bbd9c309b0a3590104cbfa03820d50e799ce5612cf8",
    "inputs/monthly.csv": "616d07bbf5023a29c8ffe2362eb702647e1b5e79a0c43f721edd7fef8901a517",
    "inputs/triangles.csv": "f4cf8c1764f4258b831fc33148aca869195709d11ed21a310accd251e1b0710f",
    "service_balance.csv": "0d6dac31379f23f97875fcab5c685d5663c58ff3370c559538bbb1d4cef7fe7d",
    "intervals.csv": "6fc02814befdf4574e905f66b52bb6b32b4da4c6d11b0fce33aff46cb5382583",
    "null_envelopes.csv": "8e46044b2262ccc2eb9e30e8137149a2bbe0b58f630edfe90a3763efa92ff811",
    "coordinate_ranges.csv": "0d8175cae0b2b0ba44e95daabb48b36af2113c713cf3f4c246ec8f70287aae0f",
    "hard_constraint_checks.csv": "96676506d0c9d229505347afb51f208bb55db3bedec587c4ce92ddccaf2f99e5",
    "stats/selector_summary.csv": "aa0367c14d1ce528d0ea400a8920e35d0f08f94a229f6ca48e3e492e0a54925a",
    "stats/selector_pairs.csv": "6e28d675dd726a2c1c0f2ac52ab3f0b0645e6573ccbad7e6720a966b3c746ffe",
    "tables/table_A5_compound_by_seed.csv": "3f9eef42fe7a481c9512070c6ae4d906fcb85c2b056c079b4199935d8dee9060",
}
_R1_OTHER_CSV = {
    "budget_population_means.csv": "34ca8af3608f606244d007db48aa6be47555885c38336ba5119f0e0ada81cd51",
    "inputs/annual.csv": "f95d65ffad83ecf3e612aa886418a4d6c4b8f16bf70089ebf9422ed00eab57b8",
    "inputs/compatibility.csv": "f01bdeca5f6e0fdea708f3601b7c4e6d42ab789ab58f03e255e7d84593f6cacb",
    "inputs/constraints.csv": "af7435a7b64b1e145066186921d0c8f1420830b4a01b15286e790d4f91138449",
    "inputs/demands.csv": "db09ce83c658dd19a1006cb42812f7467cfca86b93422f6b7948b105223c6f76",
    "inputs/period_means.csv": "387101a655873a840106816dbdb6aff86ae4ecb3aa251a1e273b7e84919940db",
    "inputs/periods.csv": "7407a77be48a71e34f53c2e16d1f78db92b0eca7b0f7872f2b12a09a85ad2722",
    "inputs/sector_policy.csv": "8547da9d64ebdc744c5f01c4f2fc8c67d9a64e348d74c836b919075cc5e82f91",
    "inputs/sources.csv": "d79f89eb75028457fdcc2d7ec741e463521073cabbd0c85e8632d7f17609f4b6",
    "inputs/verification.csv": "1e112c699f7cd6f8c943e05a5102d7982b7599ca48cc1f851b49b4f7fbaa8bee",
    "inputs/weights.csv": "116e8e6427b3b96eafc9170efe4f4bc9171381bdf328c8badbf5c84ae6b98f49",
    "nitrate_screen_means.csv": "1d3c31b949c851c6c9174aae6bd78843aa9920230032cac5f6555e36f78e9953",
    "single_import_means.csv": "86e87ee57680b6307fa6ae10c3aec23b8a7607845437849efd25f872ba9c885a",
    "tables/table_1_sources.csv": "7273c770be207aa875204fde4144d6640983ac6561ed9febaeffe5326ca0054d",
    "tables/table_2_sectors.csv": "85a49ed327d49ea711e12faaf6bd64e3f9e76dbac15dfd327df5e572c93b1abc",
    "tables/table_3_benchmark_with_95pct_intervals.csv": "14ac0892fc522845a24a3ee0b85fca17df969918d87916fb663328b2ef0b2dc4",
    "tables/table_3_scenario_totals.csv": "2abb440d9e821f08717a946e938b35d5b8c6a3a90286a87761c1a37ccd9104cd",
    "tables/table_3a_objective_decomposition.csv": "6709d8d7b42b07480f64cb60d7c6b5fd947baa81cfd2974564ca76178704bbf7",
    "tables/table_3a_weights.csv": "1d5f0419dd79a7c7cc9d897fcacffc5b2c3795fa4cf35e0ec15b786522883205",
    "tables/table_4_paired_changes.csv": "a22c3e49d9d44ab8397b7de9a5396026c05f0f340c0a3926d679ab9f0d0dea60",
    "tables/table_4_performance_means.csv": "40f6ec78d379494b74b06cf1d4ae9eb248262ccee69c5654bcdafdcf1b340ed9",
    "tables/table_5_annual_allocations.csv": "5043e2d44d2ed61292e9f0a4dd40405b3e4b685844ab539b3b2f35644d4e56d9",
    "tables/table_5_coverage.csv": "6e80871045c5cb40ac660fb4d36b3e074265ec1a540b885c5161f7f7c2762d43",
    "tables/table_5_period_detail.csv": "019501ff730816c589f47f9fe60bbdfb8566231937fd6c1fb17ac0ccbeae3d54",
    "tables/table_5_plan_metrics.csv": "bcea6fd6ba804aa1b98857e47c0f529ab55fffa17a32e2c0119fd18cf25352b0",
    "tables/table_A1_compatibility.csv": "f01bdeca5f6e0fdea708f3601b7c4e6d42ab789ab58f03e255e7d84593f6cacb",
    "tables/table_A1_constraints.csv": "79e25a7b0cdde549c92a97596e74e512be979f795e1c6ae2ff2ba12578ed1926",
    "tables/table_A1_nomenclature.csv": "6fc95927dfa85749ff6552df202b7eb7f5f1e20cd2588478fd208e5da5fc3aa0",
    "tables/table_A1_violations.csv": "907030c2629163c9c11e72c72b5789b0eb1bb65311f4c538e22fe16b68c56038",
    "tables/table_A2_annual_totals.csv": "2a66ef5a424fed68774df4802024569dbeca8d5f2cfe39e5f42f131934dd50cb",
    "tables/table_A2_period_totals_and_budgets.csv": "8ed789535d11d64f3078aee236b621724bb42ac3f8a5f5cc429850469115e684",
    "tables/table_A2_scenario_factors.csv": "0c2586b5d429af3e726c6d55e71dc7214a938ce042672d0f9320490f459eb9e8",
    "tables/table_A3_algorithm_settings.csv": "149d3bd6a3b42138e8c7bbba6065f2775ddca908cd3698dbb3db2ae0475763a4",
    "tables/table_A3_evaluations_and_timing.csv": "118830b40284d92d6980820ee7f07a6e4225973ee45385fc673adfdcbbec2932",
    "tables/table_A4_seed_pairs.csv": "9b6789acb6afc6b731d665e3966513f53b1b3317a8f1255722501bbdaf0a5b1b",
    "tables/table_A4_topology_with_95pct_intervals.csv": "20fa165fe1c4ef23b9018c6552dec66714dd946abb5549ac33aaa51939e949f6",
    "weight_sensitivity_means.csv": "7dde0ae8c47c526a60569ba7126a21e370b595b604332e76791323f7a8158281",
}
_R1_PLAN_SHA256 = "1b70ce0034421adae90a4c4ab69c5ea301efc8df292715cc4d68ad2b9ccb431b"
_R1_ARCHIVE_SHA256 = "e84b9a3245ec107693fb8da51e0eb4ac100867652e22cbdc8a8d59710af8d0bc"


def _r1_array(hasher, key, array):
    """Hash one labelled array, preserving shapes, numeric types and all numeric bits."""
    data = np.asarray(array)
    text = data.dtype.kind in "OUS"
    dtype = "text" if text else data.dtype.newbyteorder("<").str
    header = json.dumps([key, data.shape, dtype], separators=(",", ":"))
    hasher.update(header.encode("utf-8") + b"\n")
    if text:
        labels = np.where(pd.isna(data), None, data).tolist()
        payload = json.dumps(labels, separators=(",", ":")).encode("utf-8")
    else:
        payload = data.astype(dtype, copy=False).tobytes(order="C")
    hasher.update(len(payload).to_bytes(8, "little"))
    hasher.update(payload)


def _r1_csv(path):
    """Exclude only measurements of elapsed time and their statistical summaries."""
    times = ("search_s", "audit_s", "total_s")
    frame = pd.read_csv(path, float_precision="round_trip")
    timing_columns = set(times) | {"mean_" + k for k in times}
    timing_columns.update(("total_s_mean", "total_s_sd", "total_s_mean_ci_low", "total_s_mean_ci_high"))
    if "metric" in frame:
        frame = frame.loc[~frame["metric"].isin(times)]
    digest = hashlib.sha256()
    for name in frame.columns:
        if name not in timing_columns:
            _r1_array(digest, name, frame[name].to_numpy())
    return digest.hexdigest(), len(frame)


def _r1_npz(paths):
    """One digest for a complete set of files, independent of ZIP order or compression."""
    digest = hashlib.sha256()
    items = 0
    for path in sorted(paths):
        with np.load(path, allow_pickle=False) as store:
            for key in sorted(store.files):
                _r1_array(digest, path.name + "/" + key, store[key])
                items += 1
    return digest.hexdigest(), items


def verify_reference(results: Path) -> dict:
    """Verify the new calculation without reading the previous package or changing any data."""
    results = Path(results)
    original, extra, differences = {}, {}, {}
    for expected, matched in ((_R1_PRIMARY_CSV, original), (_R1_OTHER_CSV, extra)):
        for name, reference in expected.items():
            actual, rows = _r1_csv(results / name)
            if actual == reference:
                matched[name] = rows
            else:
                differences[name] = {"reference_sha256": reference, "run_sha256": actual}
    archives = sorted((results / "archives").glob("*.npz"))
    plans_hash, n_plans = _r1_npz([results / "allocations.npz"])
    archive_hash, n_arrays = _r1_npz(archives)
    for name, actual, reference in (
        ("allocations.npz", plans_hash, _R1_PLAN_SHA256),
        ("archives/*.npz", archive_hash, _R1_ARCHIVE_SHA256),
    ):
        if actual != reference:
            differences[name] = {"reference_sha256": reference, "run_sha256": actual}
    if len(archives) != 90 or n_arrays != 180 or n_plans != 450:
        raise ValueError(
            "Incomplete experiment. Expected 450 plans and 90 archives with two arrays each."
        )
    if differences:
        warnings.warn(
            "Reference differences in "
            + ", ".join(differences)
            + ". Check numerical libraries, platform and model settings. "
            + "See repeatability.json for details.",
            RuntimeWarning,
        )
    return {
        "status": "differences" if differences else "passed",
        "reference": "PJOES_R1_Code_Data_and_Results.zip",
        "comparison": (
            "SHA-256 of labelled, ordered CSV values (round-trip float parsing) and "
            "all named arrays in the two NPZ sets. Each set is checked as a whole. "
            "A null count indicates a set mismatch. Timings and their summaries are excluded. "
            "Graphics, file metadata and documentation are outside this numerical comparison."
        ),
        "matched_archives": len(archives) if archive_hash == _R1_ARCHIVE_SHA256 else None,
        "matched_final_allocations": n_plans if plans_hash == _R1_PLAN_SHA256 else None,
        "matched_rows_by_file": original,
        "additional_matched_rows_by_file": extra,
        "matched_csv_count": len(original) + len(extra),
        "expected_csv_count": len(_R1_PRIMARY_CSV) + len(_R1_OTHER_CSV),
        "differences": differences,
    }


# ====================================================================================
# 10. Run settings and entry point
# ====================================================================================


def write_json(path: Path, report: dict):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def environment_details(workers):
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.is_file():
        cpu = next(
            (
                s.partition(":")[2].strip()
                for s in info.read_text(errors="replace").splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    return dict(
        cpu=cpu,
        system=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        matplotlib=matplotlib.__version__,
        pillow=PIL.__version__,
        numba=numba.__version__,
        topology=BACKEND,
        allocation_backend=BACKEND,
        native_allocation=not numba.config.DISABLE_JIT,
        workers=workers,
        primary_workers=1,
        script=SCRIPT.name,
        script_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
    )


def new_folder(requested):
    """Use a fresh location. Existing runs, including partial runs, are never overwritten."""
    if requested is not None:
        dest = requested.expanduser().resolve()
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            raise FileExistsError(f"Choose a new or empty output folder. {dest} is already in use.")
        dest.mkdir(exist_ok=True, parents=True)
        return dest
    for i in range(1, 100000):
        dest = SCRIPT.parent / ("results" if i == 1 else f"results_{i:03d}")
        try:
            dest.mkdir()
            return dest
        except FileExistsError:
            continue
    raise OSError("Please specify a fresh destination with --output-dir.")


def check_figures(results):
    """Check all seven high-resolution images and the corresponding PDF files."""
    for i in range(1, 8):
        base = results / "figures" / f"figure_{i}"
        with Image.open(base.with_suffix(".png")) as img:
            if img.format != "PNG" or min(img.info.get("dpi", (0, 0))) < DPI - 1:
                raise ValueError(f"Unexpected image format or resolution, figure {i}.")
            img.verify()
        pdf = base.with_suffix(".pdf").read_bytes()
        if not pdf.startswith(b"%PDF-") or not pdf.rstrip().endswith(b"%%EOF"):
            raise ValueError(f"Invalid PDF for figure {i}.")


def validate_outputs(results: Path, save_record=False):
    check_data(results)
    check_figures(results)
    comparison = verify_reference(results)
    if save_record:
        write_json(results / "repeatability.json", comparison)
    print(
        f"R1 reference check: {comparison['status']}. "
        f"{comparison['matched_csv_count']}/{comparison['expected_csv_count']} CSV files match, excluding timings."
    )
    if comparison["status"] == "passed":
        print("All 450 final allocations and 90 candidate archives match the R1 reference exactly.")
    return comparison


def run_study(argv=None):
    global OUT
    cli = argparse.ArgumentParser(description="Reproduce the PJOES R1 urban water allocation study.")
    cli.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel workers for sensitivity, robustness and repair checks. Use 1 for serial execution.",
    )
    cli.add_argument(
        "--output-dir",
        type=Path,
        help="Destination for results, or existing results to check with --quick.",
    )
    cli.add_argument(
        "--quick",
        action="store_true",
        help="Run diagnostic tests only. Also check existing results if available.",
    )
    args = cli.parse_args(argv)
    if not 1 <= args.workers <= 61:
        cli.error("Use 1 to 61 workers.")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        cli.error("Run Python without -O and unset PYTHONOPTIMIZE to enable all checks.")
    if numba.config.DISABLE_JIT:
        cli.error("Unset NUMBA_DISABLE_JIT and restart Python to enable the numerical kernels.")
    start = time.perf_counter()

    def progress(stage, message):
        print(f"\n[{stage:02}/10] {message}  ({time.perf_counter()-start:.1f} s)", flush=True)

    print(f"PJOES 04-02 | Python {platform.python_version()} | Numba {numba.__version__}", flush=True)
    if args.quick:
        OUT = args.output_dir.expanduser().resolve() if args.output_dir else SCRIPT.parent / "results"
    else:
        OUT = new_folder(args.output_dir)
        print(f"Output directory: {OUT}\nParallel workers: {args.workers}", flush=True)
        write_json(OUT / "environment.json", environment_details(args.workers))

    progress(1, "Compiling the numerical kernels and checking them independently")
    model_test = validate_model()
    topo_test = validate_topology()
    print(
        f"Passed {model_test['checked']} allocation cases, {model_test['budget_checks']} budget tests "
        f"and {topo_test['comparisons_against_full_simplex_reduction']} persistence comparisons.",
        flush=True,
    )
    if args.quick:
        if OUT.exists() or args.output_dir is not None:
            print(f"Checking existing results in {OUT}")
            return validate_outputs(OUT)
        print(
            "Kernel checks passed. No existing results to compare. Run without --quick for the full study."
        )
        return None

    write_json(OUT / "model_validation.json", model_test)
    write_json(OUT / "topology_validation.json", topo_test)
    progress(2, "Generating the fixed synthetic year and checking the three scenarios")
    export_inputs()
    progress(3, "Running 360 independent searches and selecting 450 final plans")
    primary_study()
    progress(4, "Estimating paired effects, bootstrap intervals and adjusted tests")
    statistical_report(OUT)
    # Spawn avoids sharing active numerical-library threads and works on Windows.
    context = (
        nullcontext(None)
        if args.workers == 1
        else ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=configure_worker,
            initargs=(str(OUT),),
        )
    )
    with context as pool:
        progress(5, "Re-optimising 2,010 sensitivity cases")
        sensitivity_analysis(pool)
        progress(6, "Re-evaluating the geometry of the 90 archives")
        robustness_analysis(pool)
        progress(7, "Replaying the original search and comparing both repair rules")
        repair_comparison(pool)
    progress(8, "Exporting the manuscript tables and reconstructing candidate scores")
    export_tables()
    audit_results()
    progress(9, "Rendering the seven figures in PNG and PDF")
    with plt.rc_context(FIGURE_STYLE):
        export_figures()
    progress(10, "Checking all outputs against the R1 numerical reference")
    report = validate_outputs(OUT, save_record=True)
    print(f"\nCompleted in {(time.perf_counter()-start)/60:.2f} min. Results: {OUT}", flush=True)
    return report


def run_from_ide():
    """Keep the Windows spawn entry point independent of the interactive kernel."""
    args = sys.argv[1:] if Path(sys.argv[0]).name == SCRIPT.name else []
    command = [sys.executable, "-u", str(SCRIPT), *args]
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
    ) as job:
        try:
            for line in job.stdout:
                print(line, end="", flush=True)
            if job.wait():
                raise RuntimeError("The study stopped. See the diagnostic above.")
        except BaseException:
            if job.poll() is None:
                job.terminate()
            raise


if __name__ == "__main__":
    mp.freeze_support()
    if "ipykernel" in sys.modules or "spyder_kernels" in sys.modules:
        run_from_ide()
    else:
        run_study()
