"""The public derive, inspect, validate and export workflow."""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, overload

import sympy as sp

from pyticc.constants import EnergyUnit

from .algebra import Expression
from .compiler import Derivation, TensorTerm, compile_angular
from .field import FieldResult, derive_field
from .registry import BASES
from .symbolic import symbolic
from .syntax import parse

if TYPE_CHECKING:
    from pyticc.plugins.runtime import Kernel


def _save_document(text: str, path: str | Path | None, name: str) -> Path:
    """Reuse identical reports and preserve existing documents with different contents."""
    target = Path(path).expanduser() if path is not None else Path(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    candidate = target
    number = 1
    while True:
        try:
            with candidate.open("x", encoding="utf-8") as stream:
                stream.write(text)
            return candidate.resolve()
        except FileExistsError:
            if candidate.is_file() and candidate.read_bytes() == text.encode("utf-8"):
                return candidate.resolve()
            if path is not None:
                raise
            number += 1
            candidate = target.with_name(f"{target.stem}-{number}{target.suffix}")


@dataclass(frozen=True)
class Part:
    """An angular contraction with one linear energy coefficient.

    Members:
        label: user-defined term name.
        parameter, kind: external coefficient and coordinate dependence.
        expression, angular: exact expansion and compiled numerical kernel.
    """

    label: str
    parameter: str
    kind: str
    expression: Expression
    angular: Derivation


@dataclass(frozen=True)
class Result:
    """A parameterized tensor derivation on a single PyTICC basis.

    Members:
        basis: public basis identifier.
        definitions: original named operator strings.
        parts: ordered contractions, split by physical parameter.
    """

    basis: str
    definitions: tuple[tuple[str, str], ...]
    parts: tuple[Part, ...]

    @property
    def kernels(self) -> tuple[Kernel, ...]:
        """Return parameter names, dependencies and compiled operators in input order."""
        return tuple((p.parameter, p.kind, p.angular.operator) for p in self.parts)

    @property
    def parameters(self) -> dict[str, str]:
        """Return required parameter names and their dependence."""
        return {p.parameter: p.kind for p in self.parts if p.parameter}

    @cached_property
    def expr(self) -> sp.Expr:
        """Return the exact SymPy expression, retaining ordered matrix products."""
        total = sp.S.Zero
        for p in self.parts:
            weight = sp.Symbol(p.parameter) if p.parameter else sp.S.One
            if p.kind == "radial":
                weight = sp.Function(p.parameter)(sp.Symbol("R"))
            elif p.kind == "quadrature":
                weight = sp.Function(p.parameter)(*sp.symbols("R r theta"))
            factor = symbolic(p.expression, p.angular.operator.basis)
            if p.kind == "quadrature":
                total += cast(
                    sp.Expr,
                    factor.replace(lambda x: x.func == sp.Function("Project"), lambda x, weight=weight: sp.Function("Project")(weight * x.args[0])),
                )
            else:
                total += weight * factor
        return total

    @property
    def markdown(self) -> str:
        """Return the derivation, including parameter placement and the assembly rule."""
        lines = [
            f"# Tensor operator derivation for `{self.basis}`",
            r"Angular momenta are in units of $\hbar$. Each term has its own matrix numbering. "
            r"Within a term, $M_i$ corresponds to `mi` in the generated kernel.",
            "## Operator definitions",
        ]
        for name, source in self.definitions:
            lines.append(f"- `{name}` = `{source}`")
        for i, p in enumerate(self.parts):
            text = p.angular.markdown.partition("\n")[2].strip()
            if p.kind == "quadrature":
                text = text.replace(r"\xi", sp.latex(sp.Symbol(p.parameter)))
            lines.append(f"## Term {i + 1} · `{p.label}` · `angular_{i}`")
            lines.append(text.replace("\n## ", "\n### "))
            if p.kind == "quadrature":
                lines.append(rf"The grid coefficient enters the quadrature sum, so $H_{{{i + 1}}}=O$.")
            else:
                param = sp.latex(sp.Symbol(p.parameter)) if p.parameter else ""
                if p.kind == "radial":
                    param += "(R)"
                weight = param + r"\," if param else ""
                lines.append(rf"This term contributes $H_{{{i + 1}}}={weight}O$.")
        lines.append("## Total matrix\n\n$$\nH=" + "+".join(f"H_{{{i + 1}}}" for i in range(len(self.parts))) + "\n$$")
        return "\n\n".join(lines) + "\n"

    def show(self, steps: bool = False, *, path: str | Path | None = None) -> Path | None:
        """Display the formula or save a derivation document and return its absolute path.

        With steps=True, the default document is derivation.md in the working directory.
        Supplying a path also requests a document. Existing different files are preserved.
        """
        if steps or path is not None:
            return _save_document(self.markdown, path, "derivation.md")
        ipython = sys.modules.get("IPython")
        if ipython and getattr(ipython.get_ipython(), "kernel", None) is not None:
            from IPython.display import Math, display

            display(Math(sp.latex(self.expr)))
        else:
            print(sp.pretty(self.expr, use_unicode=True))
        return None

    def bind(self, parameters: Mapping[str, Any], unit: EnergyUnit = "au") -> tuple[TensorTerm, ...]:
        """Bind real coefficients or callbacks and return terms for the PyTICC builders."""
        from pyticc.plugins.runtime import bind

        return bind(self.kernels, parameters, unit)

    def validate(self, path: str | Path | None = None) -> Path:
        """Check small physical blocks and return the absolute path of the validation report."""
        from .codegen import validate

        return _save_document(validate(self), path, "validation.md")

    def export(self, path: str | Path, *, backend: str = "auto", optimize: bool = True) -> Path:
        """Validate and write an importable plugin directory without overwriting existing files.

        Inputs:
            path: new directory.
            backend: auto, numpy or jax for standalone evaluate().
            optimize: share identical angular kernels.

        Returns:
            Path of the published plugin directory.
        """
        from .codegen import export

        return export(self, Path(path), backend, optimize)


@overload
def derive(basis: str, operator: str | Mapping[str, str]) -> Result | FieldResult: ...


@overload
def derive(basis: str, operator: Expression) -> Derivation: ...


@overload
def derive(basis: str | None = None, operator: None = None, *, operators: bool = False) -> None: ...


def derive(
    basis: str | None = None, operator: str | Mapping[str, str] | Expression | None = None, *, operators: bool = False
) -> Result | FieldResult | Derivation | None:
    """Derive a tensor operator using PyTICC's registered basis rules.

    Inputs:
        basis: use derive() to list bases and derive(basis=...) to see examples.
        operator: mathematical string, named expressions or a low-level Expression.
        operators: show the operation reference, optionally filtered by basis.

    Returns:
        FieldResult for Electric or Magnetic, Result for field-free strings, Derivation for an Expression,
        or None when displaying help.
    """
    if basis in ("Electric", "Magnetic", "electric", "magnetic"):
        kind = "Electric" if basis.lower() == "electric" else "Magnetic"
        if operator is None:
            print(
                "Electric: -mu*E*C(1) - a*E**2*C(2) or d*E**2*T(2). C(k) requires a diatom."
                if kind == "Electric"
                else "Magnetic: g*B*Sz + a*B**2*Fz**2 or d*B*T(1). Projections: Lz, Sz, I1z, I2z, Fz."
            )
            print("T(k) takes a real reduced matrix ordered by (block, tau). Bind coefficients per atomic unit of field.")
            return None
        if operators or isinstance(operator, Expression):
            raise ValueError("Use a field expression string or mapping without operators=True")
        return derive_field(kind, operator)
    public = next((k for k, v in BASES.items() if basis in (k, v)), None)
    if basis is not None and public is None:
        raise ValueError(f"Unsupported basis {basis!r}, available: Electric, Magnetic, {', '.join(BASES)}")
    if operator is None:
        from .guide import show_guide

        show_guide(public, operators)
        return None
    if operators:
        raise ValueError("Omit operator when requesting the syntax reference")
    if public is None:
        raise ValueError("Choose a basis with derive()")
    internal = BASES[public]
    if isinstance(operator, Expression):
        return compile_angular(internal, operator)
    sources = {"operator": operator} if isinstance(operator, str) else operator
    if not isinstance(sources, Mapping) or not sources:
        raise ValueError("Expected an operator or a nonempty mapping")
    parts = []
    dependencies = {}
    for label, source in sources.items():
        if not isinstance(label, str) or not re.fullmatch(r"[\w-]+", label):
            raise ValueError("Use letters, digits, underscores or hyphens in operator names")
        try:
            for (name, kind), expression in parse(internal, source).items():
                if dependencies.setdefault(name, kind) != kind:
                    raise ValueError(f"Inconsistent dependence of {name}")
                parts.append(Part(label, name, kind, expression, compile_angular(internal, expression)))
        except ValueError as exc:
            raise ValueError(f"{public} / {label}: {exc}") from exc
    return Result(public, tuple(sources.items()), tuple(parts))
