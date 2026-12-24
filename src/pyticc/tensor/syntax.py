"""Parse the public tensor notation without evaluating Python or untrusted SymPy input."""

import ast
import re
from dataclasses import dataclass
from math import isfinite
from typing import Literal, cast

import sympy as sp

from .algebra import Coupling, E, Expression, T, dagger, dot
from .registry import PAIRS

KINDS = Literal["constant", "radial", "quadrature"]
Key = tuple[str, KINDS]
Value = Expression | sp.Expr
Polynomial = dict[Key, Value]
_UNIT: Key = ("", "constant")
_NAMES = {"l": "orbital", "S": "spin", "N": "rotation", "j": "total_j"}
_RESERVED = {
    "R",
    "r",
    "theta",
    "j",
    "N",
    "S",
    "l",
    "L",
    "J",
    "I",
    "I1",
    "I2",
    "Q1",
    "Q2",
    "axis",
    "axis_Y",
    "mu_X",
    "mu_Y",
    "spin_dipole",
    "spin_dipole_offdiag",
    "quadrupole_offdiag",
}
_SIDE_NAMES = {**_NAMES, "axis": "axis", "f": "total_f", "I1": "I1", "I2": "I2", "Q1": "Q1", "Q2": "Q2"}
_RESERVED.update(f"{n}_{side}" for n in _SIDE_NAMES for side in ("X", "Y"))


_RADIAL_RESERVED = _RESERVED | {"dot", "T", "C", "couple", "E", "sqrt", "hc", "dagger", "comm", "anti"}


def _integer(node: ast.expr) -> int:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        return (-1 if isinstance(node.op, ast.USub) else 1) * _integer(node.operand)
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 32:
        return node.value
    raise ValueError("Expected a small integer rank, projection or power")


def _tensor(node: ast.expr) -> str | Coupling:
    if isinstance(node, ast.Name) and node.id in _RESERVED:
        return node.id
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("T", "couple") and not node.keywords:
        if len(node.args) == 2 and _integer(node.args[0]) == 1:
            vector = _tensor(node.args[1])
            if isinstance(vector, str) and vector.split("_")[0] not in ("axis", "Q1", "Q2", "quadrupole", "C2"):
                return vector
        if len(node.args) == 3:
            return Coupling(_integer(node.args[0]), _tensor(node.args[1]), _tensor(node.args[2]))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "C" and not node.keywords and len(node.args) == 2:
        if _integer(node.args[0]) == 2 and _tensor(node.args[1]) == "R":
            return "C2"
    raise ValueError("Expected a known tensor, e.g. T(1,S) or T(2,N,S)")


def _reduced(t: str | Coupling) -> str:
    if isinstance(t, Coupling):
        if t.rank == 2 and t.left == t.right and isinstance(t.left, str) and t.left in ("I1", "I2", "l", "l_X", "l_Y"):
            return {"l": "quadrupole", "l_X": "X.quadrupole", "l_Y": "Y.quadrupole", "I1": "Q1", "I2": "Q2"}[t.left]
        if t.rank == 2 and {t.left, t.right} == {"S_X", "S_Y"}:
            return "spin_pair"
        if t.rank == 2 and {t.left, t.right} == {"mu_X", "mu_Y"}:
            return "dipole_pair"
        raise ValueError("No reduced element for this coupled tensor")
    if t.endswith(("_X", "_Y")):
        if t.startswith("mu_"):
            raise ValueError("Use T(2,mu_X,mu_Y) for electric dipoles")
        return f"{t[-1]}.{_SIDE_NAMES[t[:-2]]}"
    return _NAMES.get(t, t)


def _contract(basis: str, a: str | Coupling, b: str | Coupling) -> Expression:
    if basis == "hund_a":
        if isinstance(a, str) and isinstance(b, str):
            return dot(a, b)
        k = a.rank if isinstance(a, Coupling) else 1
        if k != (b.rank if isinstance(b, Coupling) else 1):
            raise ValueError("Scalar products require equal ranks")
        return T(0, 0, a, b) * (sp.Integer(-1) ** k * sp.sqrt(2 * k + 1))
    x, y = _reduced(a), _reduced(b)
    if basis == "atom_fs":
        return dot(*sorted((x, y)))
    if basis in PAIRS:
        if y == "L" or (x.startswith("Y.") and y.startswith("X.")) or x in ("spin_pair", "dipole_pair"):
            x, y = y, x

        def expand(name: str) -> tuple[str, ...]:
            if name in ("X.total_j", "Y.total_j") and PAIRS[basis][name.startswith("Y.")] == "diatom":
                return name[:2] + "rotation", name[:2] + "spin"
            return (name,)

        pieces = [dot(u, v) for u in expand(x) for v in expand(y)]
        total = pieces[0]
        for extra in pieces[1:]:
            total += extra
        return total
    if x in ("I1", "I2", "Q1", "Q2", "spin_pair") or x.startswith("Y."):
        x, y = y, x
    if basis == "diatom_hfs" and x == "total_j":
        return dot("rotation", y) + dot("spin", y)
    return dot(x, y)


def _add(out: Polynomial, key: Key, value: Value) -> None:
    if key in out:
        if isinstance(out[key], Expression) != isinstance(value, Expression):
            raise ValueError("Cannot add a bare number to an angular operator")
        value = out[key] + value
    out[key] = value


def _product(a: Polynomial, b: Polynomial, project: bool = False) -> Polynomial:
    out: Polynomial = {}
    for x, u in a.items():
        for y, v in b.items():
            if x != _UNIT and y != _UNIT:
                raise ValueError("Use one energy coefficient per term")
            if isinstance(u, Expression) and isinstance(v, Expression):
                if len(u.terms) * len(v.terms) > 8192 and not project:
                    raise ValueError("Tensor expansion too large, split the operator")
                value = u @ v if project else u * v
            elif project:
                raise ValueError("@ requires two operators")
            else:
                value = v * u if isinstance(v, Expression) else u * v
            _add(out, y if x == _UNIT else x, value)
    return out


@dataclass
class _Parser:
    basis: str

    def parse(self, node: ast.expr) -> Polynomial:
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int | float)
            and not isinstance(node.value, bool)
            and abs(node.value) < 1e100
            and isfinite(node.value)
        ):
            return {_UNIT: sp.Rational(str(node.value))}
        if isinstance(node, ast.Name):
            if node.id not in _RESERVED and re.fullmatch("[A-Za-z][A-Za-z0-9_]*", node.id):
                return {(node.id, "constant"): sp.S.One}
            raise ValueError(f"Specify a component, scalar product or power for {node.id}")
        if isinstance(node, ast.Subscript):
            t, q = _tensor(node.value), _integer(node.slice)
            if self.basis == "atom_diatom_fs" and q == 0 and isinstance(t, str) and t in ("l_Y", "S_Y"):
                return {_UNIT: Expression({(((t, 0),),): sp.S.One}, rf"{{{t}}}_{{0}}")}
            if self.basis != "hund_a":
                raise ValueError("This basis requires scalar tensor products")
            return {_UNIT: T(t.rank if isinstance(t, Coupling) else 1, q, t)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            arg = self.parse(node.operand)
            return {k: -x for k, x in arg.items()} if isinstance(node.op, ast.USub) else arg
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                n = _integer(node.right)
                if isinstance(node.left, ast.Name) and node.left.id in ("N", "j", "l", "S") and n > 0 and n % 2 == 0:
                    square = _contract(self.basis, node.left.id, node.left.id)
                    result = square
                    for _ in range(n // 2 - 1):
                        result = result @ square
                    return {_UNIT: result}
                raise ValueError("Use positive even powers of a vector, e.g. N**4")
            a, b = self.parse(node.left), self.parse(node.right)
            if isinstance(node.op, ast.Add | ast.Sub):
                for key, value in b.items():
                    _add(a, key, -value if isinstance(node.op, ast.Sub) else value)
                return a
            if isinstance(node.op, ast.Mult | ast.MatMult):
                return _product(a, b, isinstance(node.op, ast.MatMult))
            if isinstance(node.op, ast.Div):
                denom = _number(b)
                if denom == 0:
                    raise ValueError("Division by zero")
                return _product(a, {_UNIT: 1 / denom})
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name, args = node.func.id, node.args
            if name == "sqrt" and len(args) == 1:
                val = _number(self.parse(args[0]))
                if val < 0:
                    raise ValueError("Expected a nonnegative square root")
                return {_UNIT: sp.sqrt(val)}
            if name == "E" and len(args) == 1:
                return {_UNIT: E(_integer(args[0]))}
            if name == "dot" and len(args) == 2:
                return {_UNIT: _contract(self.basis, _tensor(args[0]), _tensor(args[1]))}
            if name in ("dagger", "hc") and len(args) == 1:
                out = {}
                for key, op in self.parse(args[0]).items():
                    if not isinstance(op, Expression):
                        raise ValueError("Expected an operator")
                    adj = dagger(op)
                    out[key] = adj if name == "dagger" else op + adj
                return out
            if name in ("comm", "anti") and len(args) == 2:
                a, b = map(self.parse, args)
                out = _product(a, b, True)
                for key, x in _product(b, a, True).items():
                    _add(out, key, x if name == "anti" else -x)
                return out
            if (
                self.basis in PAIRS
                and name not in _RADIAL_RESERVED
                and re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name)
            ):
                coords = tuple(arg.id if isinstance(arg, ast.Name) else None for arg in args)
                if coords in (("R",), ("R", "r", "theta")):
                    return {(name, "radial" if len(coords) == 1 else "quadrature"): sp.S.One}
        raise ValueError("Unsupported expression. Use derive(basis=...) to see available tensors")


def _number(terms: Polynomial) -> sp.Expr:
    if len(terms) != 1 or _UNIT not in terms or isinstance(terms[_UNIT], Expression):
        raise ValueError("Expected a dimensionless numeric constant")
    return cast(sp.Expr, terms[_UNIT])


def parse(basis: str, source: str) -> dict[Key, Expression]:
    """Separate linear coefficients from angular operators.

    Inputs:
        basis: internal PyTICC basis name.
        source: tensor notation restricted to mathematical expressions.

    Returns:
        Exact angular expansions by parameter and coordinate dependence.
    """
    if not isinstance(source, str) or not source.strip() or len(source) > 4096:
        raise ValueError("Expected a nonempty tensor expression of at most 4096 characters")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid tensor syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > 400:
        raise ValueError("Split the expression into named operators")
    if sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("comm", "anti", "hc") for n in ast.walk(tree)) > 8:
        raise ValueError("Split repeated adjoints and (anti)commutators into named operators")
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Subscript) or (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "dot"):
            if sum(isinstance(item, ast.Name) and item.id in _RESERVED for item in ast.walk(sub)) > 8:
                raise ValueError("Split nested tensors with more than eight vector factors")
    terms = _Parser(basis).parse(tree.body)
    out = {}
    for (name, kind), value in terms.items():
        if kind == "quadrature":
            if basis != "atom_diatom_fs":
                raise ValueError("Grid coefficients require AtomDiatom_FS. Use a radial coefficient such as xi(R)")
            if not isinstance(value, Expression):
                value = dot("local", "identity") * value
            else:
                converted = {}
                for factors, weight in value.terms.items():
                    if len(factors) != 1 or not isinstance(factors[0], tuple) or isinstance(factors[0][0], str):
                        raise ValueError("Grid functions require molecular diagonal components")
                    labels = tuple(sorted(n for n, _ in factors[0]))
                    if labels != ("S_Y", "l_Y"):
                        raise ValueError("Supported local operator is l_Y[0]*S_Y[0]")
                    key = (("local", "lambda_sigma"),)
                    converted[key] = converted.get(key, 0) + weight
                value = Expression(converted, value.tex)
        if not isinstance(value, Expression):
            raise ValueError(f"Missing angular operator for {name or source}")
        if basis in PAIRS and kind == "constant":
            raise ValueError("Interaction terms require a function of (R) or (R,r,theta)")
        if name == "unit":
            raise ValueError("unit is reserved for the energy unit")
        out[name, kind] = value
    return out
