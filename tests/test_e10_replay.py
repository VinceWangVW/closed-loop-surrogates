from pathlib import Path
import platform
import subprocess
import sys

import pytest

from pde_control.release.replay import e10_inputs


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("cohort,expected_tables", [("e10", 26), ("e10-mpc", 26)])
def test_e10_intake_pins(cohort, expected_tables):
    files, config, evidence = e10_inputs(cohort)
    assert set(files) == {"A.csv", "B.csv", "C.csv", "analysis_config.json"}
    assert config["provenance"] == "production"
    assert len(evidence["report"]["outputs"]) == expected_tables


def test_e10_primary_frozen_linux_runtime(tmp_path):
    import numpy
    import scipy

    if (platform.system(), platform.machine(), platform.python_version(),
        numpy.__version__, scipy.__version__) != ("Linux", "x86_64", "3.12.3", "2.3.2", "1.16.1"):
        pytest.skip("The exact E10 CPU replay uses the pinned original Linux numerical stack")
    subprocess.run([sys.executable, "-B", str(ROOT / "reproduce/analysis.py"), "--cohort", "e10",
                    "--out", str(tmp_path / "e10")], cwd=ROOT, check=True)
