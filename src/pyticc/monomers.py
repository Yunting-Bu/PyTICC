"""Physical angular momentum inputs for atomic and diatomic monomers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.monomer.diatom import prepare_Diatom
from pyticc.basis.podvr import VibPODVR
from pyticc.constants import EnergyUnit
from pyticc.quantum import doubled, doubled_values
from pyticc.spin.atom import AtomFSBasis, AtomHFSConstants
from pyticc.spin.diatom import DiatomFSBasis, FSConstants, FSConstantsTable, FSLevelBlock, FSState, HFSConstants, HFSConstantsTable, prepare_diatom_fs
from pyticc.spin.monomer import Monomer
from pyticc.spin.monomer import build_spin_monomer as _build_spin_monomer
from pyticc.spin.monomer import prepare_atom as _prepare_atom
from pyticc.spin.nuclear import NuclearSpinSpec
from pyticc.tensor import TensorTerm


def _nuclear(spins: float | Sequence[float] | None, nuclear: NuclearSpinSpec | None) -> NuclearSpinSpec | None:
    if spins is None:
        return nuclear
    if nuclear is not None:
        raise ValueError("Specify only one of I and nuclear")
    values = spins if isinstance(spins, Sequence) else (spins,)
    return NuclearSpinSpec(tuple(values))


def prepare_atom(
    L: int | None = None,
    S: float | None = None,
    atom_parity: int = 1,
    j_levels: Sequence[float] | None = None,
    level_energies: float | Sequence[float] | None = None,
    *,
    unit: EnergyUnit = "cm-1",
    I: float | None = None,  # noqa: E741
    nuclear: NuclearSpinSpec | None = None,
    hfs_constants: AtomHFSConstants | None = None,
    fs_terms: Sequence[TensorTerm] = (),
    hfs_terms: Sequence[TensorTerm] = (),
    f_values: Sequence[float] | None = None,
    energy_zero: float | None = None,
) -> Monomer:
    """Prepare one atomic term. With no arguments the atom is structureless.

    Inputs:
        L, S, atom_parity: orbital momentum, spin and intrinsic parity
        j_levels, level_energies: physical j values and matching energies in unit
        unit: energy unit of level_energies
        I, nuclear: isotope spin or an explicit nuclear specification
        hfs_constants: optional atomic hyperfine constants
        fs_terms, hfs_terms: additional fine and hyperfine tensor terms
        f_values: retained physical f values, default all
        energy_zero: reference in the same unit as level_energies

    Returns:
        Atomic monomer with levels grouped by f and parity.
    """
    return _prepare_atom(
        two_L=None if L is None else doubled(L, "L", integer=True),
        two_S=None if S is None else doubled(S, "S"),
        atom_parity=atom_parity,
        two_j_levels=doubled_values(j_levels, "j_levels"),
        level_energies=level_energies,
        unit=unit,
        nuclear=_nuclear(I, nuclear),
        hfs_constants=hfs_constants,
        fs_terms=fs_terms,
        hfs_terms=hfs_terms,
        two_f_values=doubled_values(f_values, "f_values"),
        energy_zero=energy_zero,
    )


def _rovib_levels(
    potential: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    r: tuple[float, float],
    n_dvr: int,
    n_podvr: int,
    mass: float,
    vmax: int,
    vmin: int,
    js: tuple[int, ...],
    energy_zero: float | None,
) -> DiatomFSBasis:
    """Embed each numerical singlet Sigma+ level as a one-dimensional parity block."""
    basis = prepare_Diatom(potential, r=r, n_dvr=n_dvr, n_podvr=n_podvr, mass=mass, vmax=vmax, jmax=max(js), energy_zero=energy_zero)
    rv = basis.rovib
    vib = VibPODVR(rv.grids, rv.E_vj[:, 0], rv.WF_vj[:, :, 0])
    identity = np.eye(1)
    identity.setflags(write=False)
    blocks = tuple(
        FSLevelBlock(v, 2 * j, (-1) ** j, (FSState(v, 2 * j, 0, 0, 0, 0),), identity, rv.E_vj[v, j : j + 1], identity)
        for v in range(vmin, vmax + 1)
        for j in js
    )
    return DiatomFSBasis(vib, blocks, basis.energy_zero, 0, 0, rv)


def prepare_diatom(
    potential: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    r: tuple[float, float],
    n_dvr: int,
    n_podvr: int,
    vmax: int,
    mass: float,
    jmax: float | None = None,
    j_values: Sequence[float] | None = None,
    vmin: int = 0,
    Lambda: int = 0,
    S: float = 0,
    constants: Sequence[FSConstants] | FSConstants | FSConstantsTable | str | Path | None = None,
    reflection_parity: int = 1,
    fs_terms: Sequence[TensorTerm] = (),
    I: Sequence[float] | None = None,  # noqa: E741
    nuclear: NuclearSpinSpec | None = None,
    hfs_constants: HFSConstants | HFSConstantsTable | Sequence[HFSConstants] | str | Path | None = None,
    hfs_terms: Sequence[TensorTerm] = (),
    f_values: Sequence[float] | None = None,
    energy_zero: float | None = None,
) -> Monomer:
    r"""Prepare a numerical rovibrational or spectroscopic diatomic monomer.

    Formula:
        Without constants the singlet Sigma+ radial Hamiltonian is
        h_j = T_r + V(r) + j(j+1)/(2 mass r^2) in atomic units. Its normalized
        PODVR eigenvectors chi[v,j] have unit Euclidean norm. With constants,
        the effective Hamiltonian uses a common normalized chi[v] for all j.
        Nuclear spin is coupled after this step in either model.

    Inputs:
        potential: monomer potential in hartree on a grid in bohr
        r, n_dvr, n_podvr: radial bounds in bohr and primitive and contracted grid sizes
        mass: reduced mass in electron masses
        vmin, vmax: inclusive vibrational bounds
        jmax, j_values: highest physical j or explicit retained j values
        Lambda, S, reflection_parity: absolute orbital projection, spin and Sigma reflection sign
        constants: effective constants, vibrational table or CSV file
        I, nuclear: two site spins or an explicit nuclear specification
        hfs_constants: optional hyperfine constants, vibrational table or CSV file
        fs_terms, hfs_terms: additional fine and hyperfine tensor operators
        f_values: retained physical f values, default all
        energy_zero: absolute reference energy in hartree

    Returns:
        Diatomic monomer with levels grouped by vibration, f and parity.
    """
    if (jmax is None) == (j_values is None):
        raise ValueError("Specify exactly one of jmax and j_values")
    if type(vmin) is not int or not 0 <= vmin <= vmax:
        raise ValueError("vmin must lie between 0 and vmax")
    spin = doubled(S, "S")
    orbital = doubled(Lambda, "Lambda", integer=True)
    last = None if jmax is None else doubled(jmax, "jmax")
    selected = doubled_values(j_values, "j_values")
    if any(j % 2 != spin % 2 for j in (selected or (last,))):
        raise ValueError("jmax or j_values must have the same integer or half-integer character as S")
    if constants is None:
        if spin or orbital or reflection_parity != 1 or fs_terms:
            raise ValueError("Supply constants for electronic structure or custom fine-structure terms")
        js = tuple(sorted(j // 2 for j in selected)) if selected is not None else tuple(range(last // 2 + 1))
        fs = _rovib_levels(potential, r, n_dvr, n_podvr, mass, vmax, vmin, js, energy_zero)
    else:
        fs = prepare_diatom_fs(
            potential,
            r=r,
            n_dvr=n_dvr,
            n_podvr=n_podvr,
            vmax=vmax,
            vmin=vmin,
            mass=mass,
            two_jmax=last,
            two_j_values=selected,
            two_lambda_abs=orbital,
            two_S=spin,
            constants=constants,
            reflection_parity=reflection_parity,
            fs_terms=fs_terms,
            energy_zero=energy_zero,
        )
    return _build_spin_monomer(
        fs,
        nuclear=_nuclear(I, nuclear),
        hfs_constants=hfs_constants,
        hfs_terms=hfs_terms,
        two_f_values=doubled_values(f_values, "f_values"),
        energy_zero=fs.energy_zero,
    )


def build_spin_monomer(
    fs: AtomFSBasis | DiatomFSBasis,
    *,
    I: float | Sequence[float] | None = None,  # noqa: E741
    nuclear: NuclearSpinSpec | None = None,
    hfs_constants: AtomHFSConstants | HFSConstants | HFSConstantsTable | Sequence[HFSConstants] | str | Path | None = None,
    hfs_terms: Sequence[TensorTerm] = (),
    f_values: Sequence[float] | None = None,
    energy_zero: float | None = None,
) -> Monomer:
    """Reuse a fine-structure basis with a new nuclear-spin model.

    Inputs:
        fs: fine-structure basis from a prepared atom or diatom
        I, nuclear: physical isotope spins or a nuclear specification with exchange symmetry
        hfs_constants, hfs_terms: hyperfine constants and additional operators
        f_values: retained total angular momenta including nuclear spin
        energy_zero: reference energy in hartree

    Returns:
        Monomer levels resolved by f and parity.
    """
    return _build_spin_monomer(
        fs,
        nuclear=_nuclear(I, nuclear),
        hfs_constants=hfs_constants,
        hfs_terms=hfs_terms,
        two_f_values=doubled_values(f_values, "f_values"),
        energy_zero=energy_zero,
    )
