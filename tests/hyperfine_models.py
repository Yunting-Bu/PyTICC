"""Small, read-only hyperfine test models independent of user examples."""

import csv
from functools import cache
from math import sqrt
from pathlib import Path

import numpy as np

from pyticc.basis.podvr import VibPODVR
from pyticc.constants import AU2MHZ
from pyticc.fine_structure import FSConstants, build_fs_monomer_basis
from pyticc.hyperfine_structure import HFSConstants, HFSMonomerBasis, NuclearSpinSpec, build_hfs_monomer_basis

DATA = Path(__file__).parent / "data/hyperfine"


def one_f_monomer(two_f: int, parity: int = 1, energies: tuple[float, ...] = (0.0,)) -> HFSMonomerBasis:
    """Build a normalized j=0 test monomer with f=I and prescribed vibrational energies.

    Inputs:
        two_f: int - twice the sole nuclear spin, in hbar units
        parity: int - prescribed monomer parity epsilon, +/-1
        energies: tuple[float,...] - vibrational energies in Hartree

    Returns:
        monomer: HFSMonomerBasis - independent fixed-f effective test levels
    """
    vib = VibPODVR(np.linspace(1.4, 1.8, len(energies)), np.asarray(energies), np.eye(len(energies)))
    fs = build_fs_monomer_basis(vib, (0,), 0, 0, FSConstants(), reflection_parity=parity)
    return build_hfs_monomer_basis(fs, NuclearSpinSpec((two_f, 0)), HFSConstants())


@cache
def no_monomer(two_j_max: int = 7) -> HFSMonomerBasis:
    """Build the fixed-v=0 NO test model from Muller et al. (2015), Tables 4 and 5.

    Inputs:
        two_j_max: int - positive odd maximum twice-j, default 7

    Returns:
        monomer: HFSMonomerBasis - I=1, f=1/2,3/2,5/2, both parities;
            effective Hartree energies, no cross-v or higher-order HFS terms
    """
    if two_j_max < 1 or two_j_max % 2 != 1:
        raise ValueError("two_j_max must be a positive odd integer")
    vib = VibPODVR(np.array([2.175]), np.array([0.0]), np.ones((1, 1)))
    fs = build_fs_monomer_basis(vib, tuple(range(1, two_j_max + 1, 2)), 2, 1, DATA / "no_fine_structure.csv")
    return build_hfs_monomer_basis(fs, NuclearSpinSpec((2, 0)), DATA / "no_hyperfine.csv", two_f_values=(1, 3, 5))


@cache
def h2_monomer() -> HFSMonomerBasis:
    """Build the v=0 H2 test model with N=0,1,2 and the allowed I=0,1 sectors.

    Returns:
        monomer: HFSMonomerBasis - rigid-rotor test levels in Hartree;
            B=59.3398 cm-1, c/h=113.920 kHz, d/h=57.643937891 kHz, with
            spin_rotation=-c and spin_spin_dipole=5d in the raw convention
    """
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    fs = build_fs_monomer_basis(vib, (0, 2, 4), 0, 0, FSConstants.from_unit("cm-1", B=59.3398))
    constants = HFSConstants.from_unit("kHz", spin_rotation=(-113.920, -113.920), spin_spin_dipole=5 * 57.643937891)
    return build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1), exchange_parity=-1), constants)


def no_level_rows(monomer: HFSMonomerBasis) -> list[dict[str, int | float]]:
    r"""Assign NO levels dominated by j=1/2 or 3/2 without writing any output.

    Formula:
        shift_MHz=[(E_ref-E_FS)+(e_rel)] AU2MHZ,
        energy_rel_fs_zero_MHz=[(E_ref-E_zero)+e_rel] AU2MHZ.
        The dominant coupled-state coefficient only assigns j and Omega;
        f and epsilon are exact. Energy differences preserve the shifted
        reference representation used by the generic monomer solver.

    Inputs:
        monomer: HFSMonomerBasis - NO effective monomer

    Returns:
        rows: list[dict] - doubled f, dominant doubled j and Omega,
            monomer parity epsilon, and shifts in MHz
    """
    rows = []
    for block in monomer.blocks:
        for tau, relative in enumerate(block.relative_energies):
            dominant = int(np.argmax(block.coefficients[:, tau] ** 2))
            state = block.coupled_states[dominant]
            source = monomer.fine_structure.blocks[state.block]
            if source.two_j > 3:
                continue
            primitive = source.transform @ source.coefficients[:, state.tau_fs]
            two_omega = abs(source.primitive_states[int(np.argmax(primitive**2))].two_omega)
            rows.append(
                {
                    "two_j_dominant": source.two_j,
                    "two_omega_dominant": two_omega,
                    "two_f": block.two_f,
                    "epsilon": block.parity,
                    "shift_MHz": float(((block.reference_energy - source.energies[state.tau_fs]) + relative) * AU2MHZ),
                    "energy_rel_fs_zero_MHz": float(((block.reference_energy - monomer.energy_zero) + relative) * AU2MHZ),
                }
            )
    return rows


def _benchmark_level(monomer: HFSMonomerBasis, two_f: int, parity: int, two_j: int) -> tuple[float, float]:
    block = next(b for b in monomer.blocks if b.two_f == two_f and b.parity == parity)
    weights = [
        sum(
            coefficient**2
            for state, coefficient in zip(block.coupled_states, block.coefficients[:, tau], strict=True)
            if monomer.fine_structure.blocks[state.block].two_j == two_j and state.tau_fs == 0
        )
        for tau in range(block.energies.size)
    ]
    tau = int(np.argmax(weights))
    assert weights[tau] > 0.9
    return block.reference_energy, float(block.relative_energies[tau])


def no_benchmark_rows() -> list[dict[str, str | float]]:
    r"""Evaluate the 24 external NO frequencies in Qu et al. (2022), Table 2.

    Formula:
        nu_MHz=[(E_ref,u-E_ref,l)+(e_rel,u-e_rel,l)] AU2MHZ.
        I=1, A=120 cm-1, B=1.69608401191395 cm-1, f=1/2,3/2.
        Raw mappings are b_F=b+c/3, dipole=c/3, quadrupole=sqrt(6)eQq0/4,
        offdiagonal_quadrupole=eQq2/4; cI multiplies both I.N and I.S.
        Reference frequencies are transcribed published values, never
        generated by PyTICC. All energies and normalized states use the
        generic monomer API; only frequency differences are converted to MHz.

    Returns:
        rows: list[dict] - case name and calculated/Duo/PGOPHER MHz values
    """
    choices = {
        "b_c": HFSConstants.from_unit("cm-1", fermi=(0.2, 0.0), spin_dipole=(0.1, 0.0)),
        "a": HFSConstants.from_unit("cm-1", orbital=(0.1, 0.0)),
        "eQq0": HFSConstants.from_unit("cm-1", quadrupole=(sqrt(6) * 0.1 / 4, 0.0)),
        "cI": HFSConstants.from_unit("cm-1", spin_rotation=(0.1, 0.0), fermi=(0.1, 0.0)),
        "eQq2": HFSConstants.from_unit("cm-1", quadrupole_offdiag=(0.1 / 4, 0.0)),
        "d": HFSConstants.from_unit("cm-1", spin_dipole_offdiag=(0.1, 0.0)),
    }
    vib = VibPODVR(np.array([2.175]), np.array([0.0]), np.ones((1, 1)))
    fs = build_fs_monomer_basis(vib, (1, 3, 5), 2, 1, FSConstants.from_unit("cm-1", A=120, B=1.69608401191395))
    models = {case: build_hfs_monomer_basis(fs, NuclearSpinSpec((2, 0)), constants, two_f_values=(1, 3)) for case, constants in choices.items()}
    rows = []
    with (DATA / "no_duo.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            model = models[row["case"]]
            upper_ref, upper = _benchmark_level(model, int(row["two_f_upper"]), int(row["epsilon_upper"]), 3)
            lower_ref, lower = _benchmark_level(model, 1, -int(row["epsilon_upper"]), 1)
            rows.append(
                {
                    "case": row["case"],
                    "calculated_MHz": ((upper_ref - lower_ref) + (upper - lower)) * AU2MHZ,
                    "duo_MHz": float(row["duo_MHz"]),
                    "pgopher_MHz": float(row["pgopher_MHz"]),
                }
            )
    return rows
