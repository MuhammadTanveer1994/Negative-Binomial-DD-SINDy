"""Every step of the pipeline on tiny grids (python run_all.py --quick): checks that everything runs.

    pytest -m slow
"""
import subprocess
import sys

import pytest


@pytest.mark.slow
def test_quick_run(root, tmp_path):
    out = tmp_path/"results_quick_test"
    r = subprocess.run([sys.executable, "run_all.py", "--quick", "--jobs", "1", "--set", f"results_dir={out}"],
                       cwd=root, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    for name in ("ddsindy_results.xlsx", "dlnm_results.xlsx", "comparison.xlsx", "summary.txt", "equation.txt"):
        assert (out/name).exists(), name
    r = subprocess.run([sys.executable, "run_future.py", "--results", str(out), "--paths", "20"],
                       cwd=root, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    assert list((out/"future").glob("forecast_*.xlsx"))
