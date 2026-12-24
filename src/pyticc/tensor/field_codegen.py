"""Emit a field plugin without a runtime expression parser."""

import runpy
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .codegen import _quote
from .field import FieldResult


def write_field_kernel(result: FieldResult, directory: Path, backend: str, optimize: bool) -> tuple[str, str]:
    """Generate the numerical polynomial and check coefficient signs and field powers."""
    if backend not in ("auto", "numpy", "jax"):
        raise ValueError("Expected backend auto, numpy or jax")
    lines = ["version = 1", 'kernel = "kernel.py"', f'basis = "{result.basis}"', f'backend = "{backend}"']
    for factor in result.factors:
        lines.extend(("", "[[terms]]"))
        for k, v in asdict(factor).items():
            lines.append(f"{k} = {_quote(v) if isinstance(v, str) else repr(v)}")
    manifest = "\n".join(lines) + "\n"
    source = f'''"""Axial field kernel. Field strengths in atomic units, energies in Hartree."""

from dataclasses import asdict

from pyticc.basis.monomer.axial import Axial
from pyticc.quantum import doubled
from pyticc.tensor.field import FieldFactor, FieldResult

MODEL = FieldResult({result.basis!r}, (
'''
    source += "".join(f"    {factor!r},\n" for factor in result.factors)
    source += '''))


def manifest_terms():
    return [asdict(term) for term in MODEL.factors]


def bind(parameters, unit="au"):
    """Bind the exported numerical factors for PyTICC monomer preparation."""
    return MODEL.bind(parameters, unit=unit)


def prepare(monomer, parameters, unit="au"):
    """Prepare angular matrices once per monomer."""
    return Axial(monomer, MODEL.basis, bind(parameters, unit))


def evaluate(prepared, levels, m, strength):
    """Return only the custom interaction in the supplied block.levels order."""
    matrices = prepared.matrices(tuple(levels), doubled(m, "m", signed=True))
    return polynomial(matrices, strength)


def polynomial(matrices, strength):
    """Combine matrices indexed by field power at a signed strength in a.u."""
'''
    if backend == "jax":
        source += "    import jax.numpy as xp\n"
    else:
        source += "    import numpy as xp\n"
    powers = sorted({x.power for x in result.factors}, reverse=True)
    if optimize:
        source += f"    value = xp.asarray(matrices[{powers[0]}])\n"
        for a, b in zip(powers, powers[1:], strict=False):
            source += f"    value = strength**{a - b} * value + xp.asarray(matrices[{b}])\n"
        source += f"    return strength**{powers[-1]} * value\n"
    else:
        source += "    return sum(strength**p * xp.asarray(matrix) for p, matrix in matrices.items())\n"
    path = directory / "kernel.py"
    path.write_text(source, encoding="utf-8")
    module = runpy.run_path(str(path))
    if module["manifest_terms"]() != tomllib.loads(manifest)["terms"] or module["MODEL"].factors != result.factors:
        raise ValueError("Field kernel disagrees with the source terms")
    params = {k: np.eye(2) if v == "reduced" else 1.25 for k, v in result.parameters.items()}
    for a, b in zip(result.bind(params), module["bind"](params), strict=True):
        np.testing.assert_array_equal(a.coefficient, b.coefficient)
    matrices = {p: np.array([[1.0, 0.25], [0.25, -0.5]]) * p for p in powers}
    for strength in (-0.5, 0.0, 0.5):
        expected = sum(strength**p * matrix for p, matrix in matrices.items())
        np.testing.assert_allclose(module["polynomial"](matrices, strength), expected, atol=1e-13)
    return (
        manifest,
        "# Field kernel validation\n\nChecked the exported factors, bound coefficients and numerical polynomial at -0.5, 0 and +0.5 atomic units.\n",
    )
