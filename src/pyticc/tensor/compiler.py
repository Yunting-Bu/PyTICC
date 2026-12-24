"""Generate executable kernels and analytical derivations from the same contractions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import cast

import numpy as np

from pyticc.constants import ENERGY_TO_AU, EnergyUnit, energy_to_au

from .algebra import Expression, Factor, Word, _Group
from .blocks import Evaluator, Matrix
from .registry import ATOM, BASES, DIATOM, NUCLEAR, PAIRS, pair_rank
from .report import render

Basis = str
Kernel = Callable[[Evaluator], Matrix]


def _validate(basis: Basis, factor: Factor) -> None:
    if isinstance(factor, _Group):
        return
    if basis == "hund_a":
        if isinstance(factor[0], str):
            raise ValueError("hund_a requires molecular components")
        word = cast(Word, factor)
        if any(name == "l" and q for name, q in word):
            raise ValueError("Only l_0 is defined within a single electronic manifold")
        if sum(q for name, q in word if name != "l") != 0:
            raise ValueError("Component violates Omega=Lambda+Sigma. Check q and E(delta)")
        return
    if not isinstance(factor[0], str):
        raise ValueError(f"{basis} requires scalar products of reduced tensors")
    a, b = cast(tuple[str, str], factor)
    if basis == "atom_fs":
        if a in ("orbital", "spin", "total_j") and b in ("orbital", "spin", "total_j"):
            return
    elif basis in PAIRS:
        if (a, b) == ("C2", "dipole_pair") and PAIRS[basis] == ("diatom", "diatom"):
            return
        if (a, b) == ("C2", "spin_pair") or (basis == "atom_diatom_fs" and a == "local" and b in ("identity", "lambda_sigma")):
            return
        if a == "L" and pair_rank(basis, b) == 1:
            return
        k = pair_rank(basis, a)
        if a.startswith("X.") and b.startswith("Y.") and k and k == pair_rank(basis, b):
            return
    else:
        k = (ATOM if basis == "atom_hfs" else DIATOM).get(a)
        if k and k == NUCLEAR.get(b) and (basis != "atom_hfs" or b.endswith("1")):
            return
    raise ValueError(f"Unsupported tensors or unequal ranks for {basis}: dot({a}, {b})")


@dataclass(frozen=True)
class Operator:
    """An angular kernel and the basis on which it is defined.

    Members:
        basis: PyTICC block type.
        kernel: maps a block evaluator to a dimensionless [bra,ket] matrix.
    """

    basis: Basis
    kernel: Kernel

    def matrix(self, block: Evaluator) -> Matrix:
        """Return a finite Hermitian angular matrix on a compatible block.

        Inputs:
            block: evaluator from signed_block, hyperfine_block or channel_block.

        Returns:
            Real dimensionless array with shape (n_state,n_state).
        """
        if block.basis != self.basis:
            raise ValueError(f"Expected {self.basis}, got {block.basis}")
        matrix = self.kernel(block)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isrealobj(matrix):
            raise ValueError("Expected a real square tensor matrix")
        if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-13):
            raise ValueError("Tensor matrix is nonfinite or not Hermitian")
        if block.partners and not np.allclose(matrix, matrix[np.ix_(block.partners, block.partners)], rtol=1e-12, atol=1e-13):
            raise ValueError("Tensor does not conserve monomer inversion parity")
        matrix = (matrix + matrix.T) / 2
        if block.exchange is not None:
            e = block.exchange
            swapped = matrix[np.ix_(e.permutation, e.permutation)] * e.phases[:, None] * e.phases[None, :]
            if not np.allclose(matrix, swapped, rtol=1e-12, atol=1e-13):
                raise ValueError("The tensor does not conserve monomer exchange symmetry")
            indices, weights = e.source_indices, e.coefficients
            matrix = np.einsum("ia,iajb,jb->ij", weights, matrix[indices[:, :, None, None], indices[None, None, :, :]], weights)
        return matrix

    def term(self, coefficient: float | Callable[[float], float], unit: EnergyUnit = "au") -> TensorTerm:
        """Bind a monomer constant or an interaction coefficient to the kernel.

        Inputs:
            coefficient: real constant or radial function of R in bohr.
            unit: energy unit for the coefficient or callback result.

        Returns:
            Term ready to insert in a monomer or scattering Hamiltonian.
        """
        return TensorTerm(self, coefficient, unit)


@dataclass(frozen=True)
class TensorTerm:
    """One additive real Hamiltonian contribution.

    Members:
        operator: dimensionless angular operator.
        coefficient: monomer constant or radial function of R in bohr.
        unit: energy unit of the coefficient.
    """

    operator: Operator
    coefficient: float | Mapping[int, float] | Callable[..., object]
    unit: EnergyUnit = "au"
    grid: bool = False

    def __post_init__(self) -> None:
        if callable(self.coefficient) != (self.operator.basis in PAIRS):
            raise ValueError("Interactions require a radial function and monomers require a constant")
        if self.unit not in ENERGY_TO_AU:
            raise ValueError(f"Invalid energy unit {self.unit}")
        if isinstance(self.coefficient, Mapping):
            if self.operator.basis not in ("hund_a", "diatom_hfs") or not all(isfinite(v) for v in self.coefficient.values()):
                raise ValueError("Expected finite diatom coefficients by v")
        elif not callable(self.coefficient) and not isfinite(self.coefficient):
            raise ValueError("Nonfinite tensor coefficient")

    def value(self, R: float | None = None, *, v: int | None = None) -> float:
        """Return a scalar coefficient in Hartree at optional radius R in bohr."""
        if isinstance(self.coefficient, Mapping):
            if v is None or v not in self.coefficient:
                raise ValueError(f"Missing tensor coefficient for v={v}")
            value = self.coefficient[v]
        elif callable(self.coefficient):
            if R is None:
                raise ValueError("Missing radial coordinate")
            raw = np.asarray(self.coefficient(R))
            if raw.ndim or raw.dtype.kind not in "fiu":
                raise ValueError("Expected a real scalar radial coefficient")
            value = float(raw)
        else:
            value = self.coefficient
        result = energy_to_au(value, self.unit)
        if not isfinite(result):
            raise ValueError("Nonfinite tensor coefficient")
        return result


@dataclass(frozen=True)
class Derivation:
    """Compiled tensor and the two human-readable representations.

    Members:
        operator: executable angular kernel.
        markdown: LaTeX derivation and selection rules.
        python: importable Python source with the same factor order.
    """

    operator: Operator
    markdown: str
    python: str
    function: str

    def write(self, path: str | Path) -> None:
        """Write a new Python module and matching Markdown derivation.

        Inputs:
            path: destination .py path. Existing files are preserved.
        """
        module = Path(path)
        if module.suffix != ".py":
            raise ValueError("Expected a .py output path")
        doc = module.with_suffix(".md")
        if module.exists() or doc.exists():
            raise FileExistsError(f"Output already exists for {module}")
        with module.open("x", encoding="utf-8") as source, doc.open("x", encoding="utf-8") as notes:
            source.write(self.python)
            notes.write(self.markdown)


def compile_angular(basis: Basis, expression: Expression) -> Derivation:
    r"""Compile ordered contractions to a kernel, Python source and LaTeX.

    Formula:
        O=sum_t c_t M_{t1} ... M_{tn}, with c_t exact real CG products
        and each matrix product summed over all normalized retained states.
        M represents an unprojected component word or a reduced tensor scalar.

    Inputs:
        basis: registered monomer or field-free channel identifier.
        expression: dimensionless tensor expression in hbar units.

    Returns:
        Derivation with an executable operator in row-bra, column-ket order.
    """
    if basis not in BASES.values():
        raise ValueError(f"Unsupported tensor basis {basis!r}")
    if not isinstance(expression, Expression):
        raise TypeError("Expected an Expression built from tensor operators")
    root = _Group(tuple(expression.terms.items()))
    nodes: list[Factor] = []
    indices: dict[Factor, int] = {}

    def visit(node: Factor) -> int:
        if node not in indices:
            _validate(basis, node)
            if isinstance(node, _Group):
                for product, coefficient in node.terms:
                    if not coefficient:
                        continue
                    for factor in product:
                        visit(factor)
            indices[node] = len(nodes)
            nodes.append(node)
        return indices[node]

    visit(root)
    lines = [
        '"""Generated by pyticc.tensor. See the accompanying derivation."""',
        "",
        "from pyticc.tensor import Operator",
        "from pyticc.tensor.blocks import Evaluator, Matrix",
        "",
        "",
        "def matrix(block: Evaluator) -> Matrix:",
        '    """Dimensionless matrix in PyTICC bra/ket order."""',
    ]
    start = lines.index("def matrix(block: Evaluator) -> Matrix:")
    steps = []
    for index, node in enumerate(nodes):
        if isinstance(node, _Group):
            products = [(float(weight), tuple(indices[x] for x in factors)) for factors, weight in node.terms if weight]
            if not products:
                raise ValueError("Empty or identically cancelled operator")
            steps.append(products)
            lines.append(f"    m{index} = (")
            for n, (weight, ids) in enumerate(products):
                if not isfinite(weight):
                    raise ValueError("Tensor weight is outside float64 range")
                chain = " @ ".join(f"m{i}" for i in ids)
                if len(ids) > 1:
                    chain = f"({chain})"
                sign = ("- " if weight < 0 else "+ ") if n else ("-" if weight < 0 else "")
                scale = "" if abs(weight) == 1 else f"{abs(weight)} * "
                lines.append(f"        {sign}{scale}{chain}")
            lines.append("    )")
        else:
            args = node if isinstance(node[0], str) else (node,)
            steps.append(args)
            lines.append(f"    m{index} = block({', '.join(map(repr, args))})")
    lines.extend([f"    return m{len(nodes) - 1}", "", "", f"operator = Operator({basis!r}, matrix)", ""])

    function = "\n".join(lines[start:-4])

    def kernel(block: Evaluator) -> Matrix:
        values: list[Matrix] = []
        for step in steps:
            if isinstance(step, tuple):
                values.append(block(*step))
            else:
                total = np.zeros_like(values[0])
                for weight, ids in step:
                    tmp = values[ids[0]]
                    for i in ids[1:]:
                        tmp = tmp @ values[i]
                    total += weight * tmp
                values.append(total)
        return values[-1]

    return Derivation(Operator(basis, kernel), render(basis, expression.tex, nodes, indices), "\n".join(lines), function)
