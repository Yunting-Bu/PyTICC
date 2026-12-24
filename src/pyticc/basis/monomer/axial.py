"""Project bound axial operators into fixed-m blocks, with reuse across a field scan."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from pyticc.constants import BOHR_MAGNETON_AU, NUCLEAR_MAGNETON_AU
from pyticc.magnetic.constants import AtomZeemanConstants, DiatomZeemanConstants
from pyticc.magnetic.operators import MagneticConstantsInput, PreparedMagneticOperator, prepare_magnetic_operator
from pyticc.spin.level import SpinLevelRef
from pyticc.spin.monomer import Monomer

if TYPE_CHECKING:
    from pyticc.tensor.field import FieldKind, FieldTerm


def _projection(monomer, name, index):
    """Recover X_z from -mu_z by selecting one unit angular momentum in the moment."""
    nuclear = name.startswith("I")
    if nuclear and (monomer.nuclear is None or monomer.nuclear.n_sites < int(name[1])):
        raise ValueError(f"{name} requires the corresponding nuclear spin")
    gL = float(name == "Lz") / BOHR_MAGNETON_AU
    gS = float(name == "Sz") / BOHR_MAGNETON_AU
    gI = tuple(-float(name == site) / NUCLEAR_MAGNETON_AU for site in ("I1z", "I2z"))
    constants = AtomZeemanConstants(g_L=gL, g_S=gS, g_I=gI[0]) if monomer.is_atom else DiatomZeemanConstants(g_L=gL, g_S=gS, g_I=gI)
    reduced = np.zeros((len(index), len(index)))
    for block in prepare_magnetic_operator(monomer, constants).blocks.values():
        rows = [index[level] for level in block.levels]
        reduced[np.ix_(rows, rows)] = -block.matrix
    return reduced


def _check_reduced(monomer, kind, rank, index, matrix):
    if matrix.shape != (len(index), len(index)):
        raise ValueError(f"T({rank}) requires a reduced matrix of shape {(len(index), len(index))}")
    blocks = [monomer.blocks[level.block] for level in index]
    f = np.array([b.two_f for b in blocks])
    parity = np.array([b.parity for b in blocks])
    delta = f[:, None] - f
    allowed = (abs(delta) <= 2 * rank) & (f[:, None] + f >= 2 * rank) & (delta % 2 == 0)
    allowed &= parity[:, None] * parity == ((-1) ** rank if kind == "Electric" else 1)
    if np.any(matrix[~allowed] != 0):
        raise ValueError(f"T({rank}) violates triangle or parity selection rules")
    if not np.allclose(matrix, (-1.0) ** (delta // 2) * matrix.T, rtol=1e-12, atol=0):
        raise ValueError("Reduced tensor violates Hermitian phase symmetry")


class Axial:
    r"""Field-independent matrices of additional axial interactions.

    Formula:
        A_ab(m) = (-1)^(f_a-m) (f_a k f_b; -m 0 m) R_ab.
        Each normalized bra a and ket b has |m| <= f. R is the reduced
        matrix in Hartree per atomic unit of field to power n. Each
        contribution to H is field**n times A, in the given level order.

    Members:
        monomer: field-free monomer
        index: (block, tau) to reduced matrix row or column
    """

    def __init__(self, monomer: Monomer, kind: FieldKind, terms: Sequence[FieldTerm]) -> None:
        from pyticc.tensor.field import FieldTerm

        from .electric import _reduced_matrix

        self.monomer = monomer
        levels = [SpinLevelRef(i, t) for i, b in enumerate(monomer.blocks) for t in range(len(b.energies))]
        self.index = {level: i for i, level in enumerate(levels)}
        self._terms = []
        self._cache = {}
        for term in terms:
            if not isinstance(term, FieldTerm) or term.basis != kind:
                raise ValueError(f"Expected {kind} field terms")
            x = term.factor
            value = term.coefficient
            if x.tensor == "T":
                _check_reduced(monomer, kind, x.rank, self.index, value)
            elif x.tensor == "C":
                if monomer.is_atom:
                    raise ValueError("C(k) requires a diatomic axis")
                rv = monomer.fs.rovib
                waves = monomer.vib.wavefunctions if rv is None else rv.WF_vj
                radial = np.tensordot(waves, waves, axes=(0, 0))
                _, reduced = _reduced_matrix(monomer, radial, x.rank, 0)
                value = value * reduced
            elif x.tensor not in ("1", "Fz"):
                value = value * _projection(monomer, x.tensor, self.index)
            self._terms.append((x.power, x.rank, value))

    def matrix(self, levels: tuple[SpinLevelRef, ...], two_m: int, strength: float) -> NDArray[np.float64]:
        """Return the additional Hamiltonian in Hartree in the supplied level order."""
        result = sum(strength**power * matrix for power, matrix in self.matrices(levels, two_m).items())
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite axial interaction")
        return result

    def matrices(self, levels: tuple[SpinLevelRef, ...], two_m: int) -> dict[int, NDArray[np.float64]]:
        """Return fixed-projection coefficient matrices keyed by field power."""
        from .electric import _matrix_for_two_m

        key = (two_m, levels)
        if key not in self._cache:
            by_power = {}
            for power, rank, value in self._terms:
                if np.ndim(value) == 0:
                    matrix = value * (two_m / 2) ** rank * np.eye(len(levels))
                else:
                    matrix = _matrix_for_two_m(self.monomer, levels, self.index, value, two_m, rank)
                by_power[power] = by_power.get(power, 0.0) + matrix
            self._cache[key] = by_power
        return self._cache[key]


def prepare_axial(monomer: Monomer, kind: FieldKind, terms: Sequence[FieldTerm]) -> Axial | None:
    """Prepare additional field terms once for all strengths."""
    return Axial(monomer, kind, terms) if terms else None


def magnetic_input(
    monomer: Monomer, constants: MagneticConstantsInput | PreparedMagneticOperator | None, terms: Sequence[FieldTerm]
) -> MagneticConstantsInput | PreparedMagneticOperator:
    """Use a vanishing built-in Zeeman moment for custom-only models."""
    if constants is not None:
        return constants
    if not terms:
        raise ValueError("Supply Zeeman constants or magnetic field_terms")
    return AtomZeemanConstants(g_L=0.0, g_S=0.0) if monomer.is_atom else DiatomZeemanConstants(g_L=0.0, g_S=0.0)
