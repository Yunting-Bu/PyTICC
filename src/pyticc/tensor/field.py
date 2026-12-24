"""Axial field polynomials acting on normalized field-free eigenlevels."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pyticc.constants import EnergyUnit, energy_to_au

FieldKind = Literal["Electric", "Magnetic"]


@dataclass(frozen=True)
class FieldFactor:
    parameter: str
    scale: float
    power: int
    tensor: str
    rank: int


@dataclass(frozen=True, eq=False)
class FieldTerm:
    """Bound axial interaction.

    Members:
        basis: Electric or Magnetic
        factor: field exponent and tensor descriptor
        coefficient: signed scalar or reduced matrix in Hartree per field a.u. to the specified power
    """

    basis: FieldKind
    factor: FieldFactor
    coefficient: float | NDArray[np.float64]


@dataclass(frozen=True)
class FieldResult:
    r"""Parsed field Hamiltonian with the space-fixed q=0 selection rule.

    Formula:
        H_ab(m) = sum_n F^n (-1)^(f_a-m) (f_a k f_b; -m 0 m) R_ab.
        a,b are normalized field-free levels, f is total monomer angular momentum,
        m is its signed Z projection and parentheses denote a Wigner 3-j symbol.
        F is the signed field in atomic units. R includes the coefficient.

    Members:
        basis: Electric or Magnetic
        factors: polynomial terms before parameter substitution
    """

    basis: FieldKind
    factors: tuple[FieldFactor, ...]
    definitions: tuple[tuple[str, str], ...] = ()

    def export(self, path: str | Path, *, backend: str = "auto", optimize: bool = True) -> Path:
        """Publish a reusable numerical field kernel after validation.

        Inputs:
            path: new plugin directory
            backend: auto, numpy or jax for block evaluation
            optimize: group equal powers when evaluating a block

        Returns:
            Directory containing the kernel, definition, manifest and reports.
        """
        from .codegen import export

        return export(self, Path(path), backend, optimize)

    @property
    def parameters(self) -> dict[str, str]:
        """Return the required coefficient names and shapes."""
        return {x.parameter: "reduced" if x.tensor == "T" else "constant" for x in self.factors if x.parameter}

    @property
    def markdown(self) -> str:
        """Return the fixed-projection matrix formula for each term."""
        field = "E" if self.basis == "Electric" else "B"
        lines = []
        for x in self.factors:
            op = {"1": "delta_ab", "Fz": f"m^{x.rank} delta_ab"}.get(x.tensor)
            if op is None:
                op = f"(-1)^(f_a-m) (f_a {x.rank} f_b; -m 0 m) <a||{x.tensor}^({x.rank})||b>"
            if x.tensor == "T":
                op = op.replace(f"<a||T^({x.rank})||b>", f"{x.parameter}[a,b]")
            coefficient = "" if x.tensor == "T" else x.parameter
            lines.append(f"{x.scale:g} {coefficient} {field}^{x.power} {op}")
        return "H_ab(m) = " + " + ".join(lines)

    def show(self) -> None:
        """Display the derived axial matrix elements."""
        print(self.markdown)

    def bind(self, parameters: Mapping[str, ArrayLike], unit: EnergyUnit = "au") -> tuple[FieldTerm, ...]:
        """Bind finite signed coefficients to the polynomial.

        Inputs:
            parameters: scalar constants or real reduced matrices ordered by (block, tau)
            unit: energy unit of the numerator, field powers always use atomic units

        Returns:
            Terms for field_terms in prepare_electric or prepare_magnetic.
        """
        if set(parameters) != set(self.parameters):
            raise ValueError(f"Expected field parameters {tuple(self.parameters)}")
        result = []
        for x in self.factors:
            raw = np.asarray(parameters[x.parameter] if x.parameter else 1.0)
            if raw.dtype.kind not in "fiu" or raw.ndim != (2 if x.tensor == "T" else 0):
                raise ValueError(f"Expected a real {'matrix' if x.tensor == 'T' else 'scalar'} for {x.parameter}")
            value = raw.astype(float) * energy_to_au(x.scale, unit)
            if not np.isfinite(value).all():
                raise ValueError("Field coefficients must be finite")
            if value.ndim:
                value.setflags(write=False)
            result.append(FieldTerm(self.basis, x, value if value.ndim else float(value)))
        return tuple(result)


def _expand(node: ast.expr) -> list[list[ast.expr]]:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return [[ast.Constant(-1 if isinstance(node.op, ast.USub) else 1), *p] for p in _expand(node.operand)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _expand(node.left), _expand(node.right)
        if isinstance(node.op, ast.Div):
            if not isinstance(node.right, ast.Constant) or type(node.right.value) not in (int, float) or not node.right.value:
                raise ValueError("Divide only by nonzero numerical constants")
            right = [[ast.Constant(1 / node.right.value)]]
        if len(left) * len(right) > 4096:
            raise ValueError("Field polynomial too large")
        if isinstance(node.op, (ast.Mult, ast.Div)):
            return [a + b for a in left for b in right]
        return left + (right if isinstance(node.op, ast.Add) else [[ast.Constant(-1), *p] for p in right])
    return [[node]]


def _factor(kind: FieldKind, nodes: Sequence[ast.expr]) -> FieldFactor:
    field = "E" if kind == "Electric" else "B"
    scale, power, param, tensor, rank = 1.0, 0, "", "1", 0
    for node in nodes:
        exponent = 1
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            exponent = node.right.value
            node = node.left
            if type(exponent) is not int or exponent < 1 or not isinstance(node, ast.Name) or node.id not in (field, "Fz"):
                raise ValueError("Use positive integer powers of the field or Fz")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            scale *= node.value
        elif isinstance(node, ast.Name) and node.id == field:
            power += exponent
        elif isinstance(node, ast.Name) and node.id in ("E", "B"):
            raise ValueError(f"Expected field {field}")
        elif isinstance(node, ast.Name) and node.id in ("Fz", "Lz", "Sz", "I1z", "I2z"):
            if tensor != "1" or (kind == "Electric" and node.id != "Fz"):
                raise ValueError("Unsupported projection product or field symmetry")
            tensor, rank = node.id, exponent
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("C", "T"):
            if (
                tensor != "1"
                or node.keywords
                or len(node.args) != 1
                or not isinstance(node.args[0], ast.Constant)
                or type(node.args[0].value) is not int
            ):
                raise ValueError("Use one C(k) or T(k) with integer rank per term")
            tensor, rank = node.func.id, node.args[0].value
        elif isinstance(node, ast.Name) and not param:
            param = node.id
        else:
            raise ValueError("Expected one parameter, field power and at most one axial tensor per term")
    if not 1 <= power <= 64 or rank < 0 or rank > power or (power - rank) % 2:
        raise ValueError("Axial tensor rank must be n, n-2, ... for field power n (1 to 64)")
    if kind == "Electric" and tensor == "Fz" and rank % 2:
        raise ValueError("Electric fields require even powers of Fz")
    if tensor == "T" and not param:
        raise ValueError("T(k) requires a named reduced matrix")
    if kind == "Magnetic" and tensor == "C" and rank % 2:
        raise ValueError("Magnetic fields conserve parity")
    return FieldFactor(param, scale, power, tensor, rank)


def derive_field(kind: FieldKind, operator: str | Mapping[str, str]) -> FieldResult:
    """Compile a sum of axial field terms without evaluating user code."""
    definitions = tuple(operator.items()) if isinstance(operator, Mapping) else (("operator", operator),)
    if any(not isinstance(key, str) or not key for key, _ in definitions):
        raise ValueError("Field operator names must be nonempty strings")
    sources = (source for _, source in definitions)
    factors = []
    for source in sources:
        if not isinstance(source, str):
            raise ValueError("Use a string for an axial field expression")
        try:
            node = ast.parse(source.strip(), mode="eval").body
        except SyntaxError as exc:
            raise ValueError("Invalid axial field expression") from exc
        factors.extend(_factor(kind, nodes) for nodes in _expand(node))
    if not factors:
        raise ValueError("Empty field operator")
    result = FieldResult(kind, tuple(factors), definitions)
    if any(x.parameter and (x.tensor == "T") != (result.parameters[x.parameter] == "reduced") for x in factors):
        raise ValueError("Use different parameter names for scalars and reduced tensors")
    return result
