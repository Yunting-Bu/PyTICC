"""Exact noncommuting spherical-tensor expressions, before basis projection."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import cast

import sympy as sp
from sympy.physics.wigner import clebsch_gordan

Component = tuple[str, int]
Word = tuple[Component, ...]


# Each factor is one unprojected word or a reduced scalar product.
@dataclass(frozen=True)
class _Group:
    terms: tuple[tuple[tuple, sp.Expr], ...]


Factor = Word | tuple[str, str] | _Group
Product = tuple[Factor, ...]
Polynomial = dict[Product, sp.Expr]


def _merge(left: Product, right: Product) -> Product:
    if not left or not right:
        return left + right
    a, b = left[-1], right[0]
    if isinstance(a, _Group) or isinstance(b, _Group) or isinstance(a[0], str) or isinstance(b[0], str):
        raise ValueError("Use @ for matrix products of projected operators")
    return (*left[:-1], cast(Word, a) + cast(Word, b), *right[1:])


@dataclass(frozen=True)
class Expression:
    """A linear combination of ordered products with exact real weights.

    Members:
        terms: coefficients indexed by projected factors in bra-to-ket order.
        tex: original operator in LaTeX with angular momenta in units of hbar.
    """

    terms: Polynomial
    tex: str

    def __add__(self, other: Expression) -> Expression:
        terms = self.terms.copy()
        for key, value in other.terms.items():
            terms[key] = terms.get(key, 0) + value
        return Expression(terms, rf"({self.tex}+{other.tex})")

    def __neg__(self) -> Expression:
        return -1 * self

    def __sub__(self, other: Expression) -> Expression:
        return self + (-other)

    def _multiply(self, other: Expression, project: bool) -> Expression:
        if project:
            group = (_Group(tuple(self.terms.items())), _Group(tuple(other.terms.items())))
            return Expression({group: sp.S.One}, self.tex + r"\,\mathcal P\," + other.tex)
        terms: Polynomial = {}
        for a, x in self.terms.items():
            for b, y in other.terms.items():
                key = _merge(a, b)
                terms[key] = terms.get(key, 0) + x * y
        return Expression(terms, self.tex + r"\," + other.tex)

    def __matmul__(self, other: Expression) -> Expression:
        return self._multiply(other, True)

    def __mul__(self, other: Expression | int | float | Real | sp.Expr) -> Expression:
        if isinstance(other, Expression):
            return self._multiply(other, False)
        return self.__rmul__(other)

    def __rmul__(self, value: int | float | Real | sp.Expr) -> Expression:
        if isinstance(value, Real) and not isinstance(value, bool):
            if not isfinite(value):
                raise ValueError("Nonfinite tensor weight")
            value = sp.Rational(str(value))
        if not isinstance(value, sp.Expr) or not value.is_number or not value.is_real or not value.is_finite:
            raise ValueError("Tensor weights must be finite real numbers")
        if value == 1:
            return self
        prefix = "-" if value == -1 else sp.latex(value) + r"\,"
        return Expression({key: value * x for key, x in self.terms.items()}, prefix + self.tex)


def _component(name: str, q: int) -> Expression:
    if name == "N":
        return _component("j", q) - _component("S", q)
    if name not in ("j", "S", "l", "E"):
        raise ValueError(f"Unknown molecular tensor {name!r}")
    return Expression({(((name, q),),): sp.S.One}, rf"{name}_{{{q}}}")


@dataclass(frozen=True)
class Coupling:
    """A binary tree specifying intermediate angular momenta.

    Members:
        rank: integer output rank.
        left, right: ordered rank-one vectors or coupled irreducible tensors.
    """

    rank: int
    left: str | Coupling
    right: str | Coupling

    def __post_init__(self) -> None:
        a, b = _rank(self.left), _rank(self.right)
        if type(self.rank) is not int or not abs(a - b) <= self.rank <= a + b:
            raise ValueError(f"Rank {self.rank} violates the triangle condition for ({a},{b})")


def _rank(tensor: str | Coupling) -> int:
    if isinstance(tensor, Coupling):
        return tensor.rank
    if tensor not in ("j", "S", "N", "l", "S_X", "S_Y", "mu_X", "mu_Y", "l_X", "l_Y", "I1", "I2"):
        raise ValueError(f"Unknown molecular vector {tensor!r}")
    return 1


def _label(tensor: str | Coupling) -> str:
    if isinstance(tensor, str):
        return tensor
    return rf"[{_label(tensor.left)}\otimes {_label(tensor.right)}]^{{{tensor.rank}}}"


def _expand(tensor: str | Coupling, q: int) -> Expression:
    if isinstance(tensor, str):
        return _component(tensor, q)
    a, b = _rank(tensor.left), _rank(tensor.right)
    total = Expression({}, "")
    for p in range(max(-a, q - b), min(a, q + b) + 1):
        weight = clebsch_gordan(a, b, tensor.rank, p, q - p, q)
        if weight:
            total += (_expand(tensor.left, p) * _expand(tensor.right, q - p)) * weight
    return total


def T(k: int, q: int, *names: str | Coupling) -> Expression:
    r"""Couple molecular-frame tensors into a definite spherical component.

    Formula:
        T^k_q(A,B) = sum_p <a p b(q-p)|kq> A_p B_{q-p}, |p|<=a, |q-p|<=b.
        T^a_q(A)=A_q. Vectors are dimensionless (hbar=1), Condon--Shortley.

    Inputs:
        k, q: integer rank and projection, |a-b|<=k<=a+b and |q|<=k.
        names: one or two of j, S, N=j-S, l (projected orbital) or Coupling trees.

    Returns:
        Exact ordered component expansion, without intermediate projection.
    """
    if type(k) is not int or type(q) is not int or abs(q) > k or len(names) not in (1, 2):
        raise ValueError("T expects one or two tensors and |q|<=k")
    tensor = names[0] if len(names) == 1 else Coupling(k, names[0], names[1])
    if _rank(tensor) != k:
        raise ValueError("Incorrect rank for a single tensor")
    tex = rf"T^{{{k}}}_{{{q}}}({','.join(map(_label, names))})"
    if isinstance(tensor, Coupling):
        tex = rf"[{_label(tensor.left)}\otimes {_label(tensor.right)}]^{{{k}}}_{{{q}}}"
    return Expression(_expand(tensor, q).terms, tex)


def E(delta: int) -> Expression:
    r"""Shift signed electronic projection by an integer.

    Formula:
        <Lambda'|E_d|Lambda>=delta_{Lambda',Lambda+d} on normalized signed states.

    Inputs:
        delta: d in units of hbar.

    Returns:
        Dimensionless electronic transition operator.
    """
    if type(delta) is not int:
        raise ValueError("E requires an integer change of Lambda")
    return _component("E", delta)


def dot(a: str, b: str) -> Expression:
    r"""Contract equal-rank irreducible tensors.

    Formula:
        A^k.B^k=sum_{q=-k}^k (-1)^q A^k_q B^k_{-q}.
        For two molecular vectors this is -sqrt(3) T^0_0(A,B).

    Inputs:
        a, b: tensor names in the selected basis, hbar=1.

    Returns:
        Dimensionless scalar, evaluated in normalized states.
    """
    left, right = (name.replace("_", r"\_") for name in (a, b))
    tex = rf"\mathrm{{{left}}}\cdot\mathrm{{{right}}}"
    if a in ("j", "S", "N", "l") and b in ("j", "S", "N", "l"):
        return Expression((T(0, 0, a, b) * (-sp.sqrt(3))).terms, tex)
    return Expression({((a, b),): sp.S.One}, tex)


def hc(expr: Expression) -> Expression:
    r"""Add the Hermitian conjugate of a molecular tensor expression.

    Formula:
        H=A+A^\dagger with V_q^\dagger=(-1)^q V_{-q}, E_d^\dagger=E_{-d}.

    Inputs:
        expr: dimensionless ordered product or sum in normalized signed states.

    Returns:
        Hermitian expression including both directions without a factor 1/2.
    """
    return Expression((expr + dagger(expr)).terms, rf"({expr.tex}+\mathrm{{h.c.}})")


def dagger(expr: Expression) -> Expression:
    r"""Reverse ordered products and take the spherical adjoint.

    Formula:
        (AB)^dagger=B^dagger A^dagger, V_q^dagger=(-1)^q V_{-q}.
        Scalar products on independent spaces are self-adjoint.

    Inputs:
        expr: real dimensionless angular expression in normalized basis states.

    Returns:
        Conjugate transpose expression in bra/ket order.
    """
    terms: Polynomial = {}
    for product, value in expr.terms.items():
        factors = []
        for word in reversed(product):
            if isinstance(word, _Group):
                factors.append(_Group(tuple(dagger(Expression(dict(word.terms), "")).terms.items())))
            elif isinstance(word[0], str):
                factors.append(word)
            else:
                word = cast(Word, word)
                factors.append(tuple((name, -q) for name, q in reversed(word)))
                if sum(q for name, q in word if name != "E") % 2:
                    value = -value
        terms[tuple(factors)] = value
    return Expression(terms, rf"({expr.tex})^\dagger")


def sym(a: Expression, b: Expression) -> Expression:
    r"""Form a symmetrized product in the retained block.

    Formula:
        H_{ij}=sum_t (A_{it}B_{tj}+B_{it}A_{tj})/2 with normalized intermediate
        states t spanning the entire block. Angular factors are dimensionless.

    Inputs:
        a, b: scalar expressions preserving the block.

    Returns:
        Half the anticommutator, in bra/ket order.
    """
    return Expression((((a @ b) + (b @ a)) * sp.S.Half).terms, rf"\tfrac12\left\{{{a.tex},{b.tex}\right\}}")
