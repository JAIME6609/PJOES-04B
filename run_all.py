"""Check this package or repeat the 30-seed study in a separate, new folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
GENERATOR_SHA256 = "7810a1b71291b2327a39e51eb3d0c735bbad4021c374e75d9fc8476bd4f887e1"
VALIDATIONS = (("validate_model.py", "model_validation.json"),
               ("validate_topology.py", "topology_validation.json"))
STAGES = ("study.py", "statistics_report.py", "sensitivity.py", "robustness.py",
          "plots.py", "export_inputs.py", "repair_check.py", "export_tables.py",
          "check_results.py")


def prepare_run(target: Path) -> None:
    """Assemble the computation from source only. Never seed it with delivered results."""
    required = (*STAGES, *(script for script, _ in VALIDATIONS), "run_all.py",
                "original.py", "model.py", "topology.py", "allocation.cpp",
                "topology_core.cpp", "requirements.txt", "README.md")
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing source files: " + ", ".join(missing))
    if (ROOT / "results") in target.parents:
        raise ValueError("Choose a new folder outside the supplied results directory.")
    if target.exists():
        raise FileExistsError(f"{target} exists. Choose a new path with --output-dir.")
    target.mkdir(parents=True)
    for name in required:
        shutil.copy2(ROOT / name, target / name)
    (target / "results").mkdir()


def check_data(folder: Path) -> None:
    """Check the generator, objective, final solutions and matched trial identifiers."""
    sys.path.insert(0, str(folder))
    import numpy as np
    import pandas as pd
    import model
    import original

    totals = {
        "baseline": (253632.94028649, 254391.06774016, 220596.88440336),
        "pollution": (252238.28589433, 254391.06774016, 219397.05568502),
        "compound": (247449.42841244, 260559.71083270, 216167.14839325),
    }
    cases = {}
    for scenario, expected in totals.items():
        data = original.build_case_data(scenario, use_fuzzy=True, seed=42)
        observed = [data[k].sum() for k in ("A", "D", "L")]
        np.testing.assert_allclose(observed, expected, atol=1e-7, rtol=0)
        cases[scenario] = model.case(scenario)

    results = folder / "results"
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
            score = model.evaluate_primary(x, cases[row.scenario])["objective"]
            residuals.append(abs(score - row.F))
    np.testing.assert_allclose(residuals, 0, atol=1e-10, rtol=0, equal_nan=False)
    hard = pd.read_csv(results / "hard_constraint_checks.csv")
    if not hard.set_index(keys).index.sort_values().equals(expected[expected.get_level_values("method") != "TFHO"].sort_values()):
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="Run numerical checks and verify supplied data without recreating results.")
    parser.add_argument("--output-dir", type=Path,
                        help="New folder for a full rerun (default: rerun next to this script).")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="Processes for sensitivity and robustness (default: up to four).")
    args = parser.parse_args()
    if args.quick and args.output_dir is not None:
        parser.error("--output-dir applies only to full runs.")
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("Use a positive worker count (at most 61 on Windows).")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Run without -O and unset PYTHONOPTIMIZE so that all assertions are active.")
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                      MPLBACKEND="Agg", PYTHONUTF8="1")
    code = (ROOT / "original.py").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(code).hexdigest() != GENERATOR_SHA256:
        raise ValueError("The original.py snapshot differs from the reference generator.")
    folder = ROOT
    if not args.quick:
        folder = (args.output_dir or ROOT / "rerun").expanduser().resolve()
        prepare_run(folder)
        print(f"New run in {folder}", flush=True)
    for script, report in VALIDATIONS:
        print(f"Checking {script}", flush=True)
        output = subprocess.run([sys.executable, script], cwd=folder,
                                stdout=subprocess.PIPE, check=True).stdout
        details = json.loads(output)
        print(json.dumps(details, indent=2), flush=True)
        if not args.quick:
            (folder / "results" / report).write_bytes(output)
    if not args.quick:
        for script in STAGES:
            command = [sys.executable, "-u", script]
            if script in ("robustness.py", "sensitivity.py"):
                command.extend(["--workers", str(args.workers)])
            print(f"Running {script}", flush=True)
            subprocess.run(command, cwd=folder, check=True)
    check_data(folder)
    if args.quick:
        print("Quick check passed. Supplied results were read only.")
    else:
        print(f"Finished. Results are in {folder / 'results'}")


if __name__ == "__main__":
    main()
