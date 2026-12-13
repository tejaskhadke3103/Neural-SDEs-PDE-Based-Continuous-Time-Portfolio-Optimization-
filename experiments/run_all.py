"""Run every experiment in order and collect the figures and tables under ``results/``.

    python experiments/run_all.py                    # all four experiments on the cached / downloaded data
    python experiments/run_all.py --only exp1 exp2   # a subset
    python experiments/run_all.py --synthetic        # fully offline, deterministic synthetic data (seed 42)

Each experiment runs in its own Python process, so a failure in one does not hide the others and
PyTorch thread pools or matplotlib state never leak between experiments. A JSON summary with the
wall-clock time, exit status and produced files of every experiment is written to
``results/run_all_summary.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
RESULTS = ROOT / "results"

SCRIPTS = {
    "exp1": "exp1_rates_and_stability.py",
    "exp2": "exp2_dual_shifted_origin.py",
    "exp3": "exp3_ldenet_jumps.py",
    "exp4": "exp4_portfolio_hjb.py",
}


def _outputs(prefix: str) -> list[str]:
    return sorted(p.name for p in RESULTS.glob(f"{prefix}_*") if p.suffix in {".png", ".csv", ".json"})


def _versions() -> dict:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "scipy", "pandas", "torch", "matplotlib"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:  # pragma: no cover - every package is in requirements.txt
            versions[name] = "missing"
    return versions


def run(names: list[str], synthetic: bool) -> dict:
    RESULTS.mkdir(exist_ok=True)
    env = os.environ.copy()
    if synthetic:
        env["NSPH_DATA_SOURCE"] = "synthetic"
        env["NSPH_OFFLINE"] = "1"
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    summary = {"data_source_override": "synthetic" if synthetic else None, "versions": _versions(),
               "experiments": {}}
    for name in names:
        script = EXPERIMENTS / SCRIPTS[name]
        print(f"\n{'=' * 78}\n{name}: {script.name}\n{'=' * 78}", flush=True)
        start = time.perf_counter()
        proc = subprocess.run([sys.executable, str(script)], cwd=EXPERIMENTS, env=env)
        elapsed = time.perf_counter() - start
        status = "ok" if proc.returncode == 0 else f"failed (exit code {proc.returncode})"
        summary["experiments"][name] = {"script": script.name, "status": status, "seconds": round(elapsed, 1),
                                        "outputs": _outputs(name)}
        print(f"--> {name} {status} in {elapsed / 60:.1f} min", flush=True)
    path = RESULTS / "run_all_summary.json"
    path.write_text(json.dumps(summary, indent=2))
    print(f"\n{'experiment':<12}{'status':<26}{'minutes':>8}{'files':>8}")
    for name, info in summary["experiments"].items():
        print(f"{name:<12}{info['status']:<26}{info['seconds'] / 60:>8.1f}{len(info['outputs']):>8}")
    print(f"summary written to {path.relative_to(ROOT)}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=sorted(SCRIPTS), help="run only these experiments")
    parser.add_argument("--skip", nargs="+", choices=sorted(SCRIPTS), default=[], help="skip these experiments")
    parser.add_argument("--synthetic", action="store_true",
                        help="force the deterministic synthetic data set (no network, no cache)")
    args = parser.parse_args()
    names = [n for n in (args.only or list(SCRIPTS)) if n not in set(args.skip)]
    summary = run(names, args.synthetic)
    failed = [n for n, info in summary["experiments"].items() if info["status"] != "ok"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
