"""Regression coverage for the public TOML examples and their reports."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

import pyticc as ticc
from pyticc.cli import _format_toml_report

EXAMPLES = Path(__file__).resolve().parents[2] / "example"


def test_example_inputs_and_triatom_reports() -> None:
    for script in EXAMPLES.glob("*/python_run.py"):
        root = script.parent
        assert (root / "input_run.py").is_file()
        config = tomllib.loads((root / "parameter/input.toml").read_text())
        assert "pes" in config

    basis = ticc.run(source=EXAMPLES / "C3/parameter/input.toml")
    levels = _format_toml_report(basis, include_summary=True, include_smatrix=True)
    assert levels.splitlines()[0].split() == ["t", "j", "E_int/cm-1"]
    assert "Re(S)" not in levels

    for name, label, invalid in (("ClH2O", "t", "v"), ("H2_H2O", "t_X", "v_X")):
        result = ticc.run(source=EXAMPLES / name / "parameter/input.toml")
        channel = result.basis[int(result.open_channel_indices[0][0])]
        t = channel.mis_Y.t if label == "t" else channel.mis_X.t
        assert t is not None
        table = ticc.report.smatrix(result=result, **{label: t, label + "_prime": t})
        header = table.splitlines()[0].split()
        assert label in header and label + "'" in header and invalid not in header
        amplitude = [float(x) for x in table.splitlines()[2].split()[-2:]]
        np.testing.assert_allclose(complex(*amplitude), result.Smat[0][0, 0])
        with pytest.raises(ValueError):
            ticc.report.smatrix(result=result, **{invalid: 0})
