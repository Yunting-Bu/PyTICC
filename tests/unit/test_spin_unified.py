"""Comprehensive tests for the unified pyticc.spin theory (Paper §1-6)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.constants import AU2MHZ, CM2AU
from pyticc.match.asymptotic import get_Bmat_spin_BF_to_SF
from pyticc.matrix.centrifugal import get_Umat_spin_BF
from pyticc.matrix.interaction import dd_ele_nuc
from pyticc.pes.spin_resolved import SpinResolvedPES, allowed_total_spins, orbital_product_states
from pyticc.scattering import spin_resolved
from pyticc.spin import (
    PROTON_G,
    AtomHFSConstants,
    DDMonomer,
    EleNucDD,
    FSConstants,
    HFSConstants,
    NuclearSpinSpec,
    SpinChannelBasis,
    build_diatom_fs_basis,
    build_spin_channels,
    build_spin_monomer,
    dd_ele_ele_coeff_au,
    prepare_atom_monomer,
)
from pyticc.spin.atom import AtomFSBasis
from pyticc.tensor import channel_block, derive
from tests.dd_reference import direct_matrix
from tests.hyperfine_models import h2_monomer, no_benchmark_rows, no_monomer


def test_no_hyperfine_benchmark_matches_duo_and_pgopher() -> None:
    """Verify unified SpinMonomerBasis reproduces all 24 published NO hyperfine frequencies."""
    rows = no_benchmark_rows()
    assert len(rows) == 24
    for row in rows:
        np.testing.assert_allclose(row["calculated_MHz"], row["duo_MHz"], atol=0.1, rtol=1e-4)

    fs = no_monomer(3).fs
    nuclear = NuclearSpinSpec((2, 1))
    ref = build_spin_monomer(fs, nuclear=nuclear, hfs_constants=HFSConstants.from_unit("MHz", fermi=(0, 3), quadrupole=(1, 0)))
    compiled = derive("HundCaseA_HFS", "b*dot(I2,S) + c*dot(axis,Q1)")
    custom = build_spin_monomer(fs, nuclear=nuclear, hfs_terms=compiled.bind({"b": 3, "c": 1}, "MHz"))
    for actual, expected in zip(custom.blocks, ref.blocks, strict=True):
        np.testing.assert_allclose(actual.hfs_matrix, expected.hfs_matrix, atol=1e-23)


def test_atomic_hyperfine_diagonal_and_j_mixing() -> None:
    """Verify atomic HFS: diagonal A_j/B_j matches analytical Casimir formula, and S.I mixes j."""
    terms = derive("Atom_FS", "A*dot(l,S)").bind({"A": 2.0})
    shifted = prepare_atom_monomer(2, 1, -1, (1, 3), (0.0, 0.0), fs_terms=terms, energy_zero=0.0)
    assert isinstance(shifted.fs, AtomFSBasis)
    np.testing.assert_allclose(shifted.fs.level_energies, [-2.0, 1.0])
    # Case 1: 2P atom (L=1, S=1/2, j=1/2, 3/2) with I=3/2 and diagonal A_j, B_j
    A_12, A_32 = 100.0, 40.0  # MHz
    B_32 = 12.0  # MHz
    atom = prepare_atom_monomer(
        two_L=2,
        two_S=1,
        atom_parity=-1,
        two_j_levels=(1, 3),
        level_energies=(0.0, 500.0),
        unit="cm-1",
        nuclear=NuclearSpinSpec((3,)),
        hfs_constants=AtomHFSConstants.from_unit("MHz", A_j=(A_12, A_32), B_j=(0.0, B_32)),
    )
    assert atom.is_atom and atom.has_nuclear_spin
    # Check j=1/2 (f=1, 2): shift = 0.5 * A_12 * (f(f+1) - 3/4 - 15/4)
    for two_f, expected_MHz in ((2, 0.5 * A_12 * (2.0 - 0.75 - 3.75)), (4, 0.5 * A_12 * (6.0 - 0.75 - 3.75))):
        block = next(b for b in atom.blocks if b.two_f == two_f)
        shift_MHz = float((block.energies[0] - atom.fs.level_energies[0]) * AU2MHZ)
        np.testing.assert_allclose(shift_MHz, expected_MHz, atol=1e-8)
    # Check j=3/2 (f=3, two_f=6): K = 12 - 3.75 - 3.75 = 4.5
    block_f3 = next(b for b in atom.blocks if b.two_f == 6)
    K = 3.0 * 4.0 - 1.5 * 2.5 - 1.5 * 2.5
    I_val, j_val = 1.5, 1.5
    expected_f3 = 0.5 * A_32 * K + B_32 * (1.5 * K * (K + 1) - 2 * I_val * (I_val + 1) * j_val * (j_val + 1)) / (
        4 * I_val * (2 * I_val - 1) * j_val * (2 * j_val - 1)
    )
    shift_f3 = float((block_f3.energies[0] - atom.fs.level_energies[1]) * AU2MHZ)
    np.testing.assert_allclose(shift_f3, expected_f3, atol=1e-8)

    # Case 2: j-mixing via fermi S . I (non-diagonal in j for f=1, 2)
    atom_mix = prepare_atom_monomer(
        two_L=2,
        two_S=1,
        atom_parity=-1,
        two_j_levels=(1, 3),
        level_energies=(0.0, 1.0),
        unit="cm-1",
        nuclear=NuclearSpinSpec((3,)),
        hfs_constants=AtomHFSConstants.from_unit("MHz", fermi=500.0),
    )
    block_mix = next(b for b in atom_mix.blocks if b.two_f == 2)
    assert block_mix.hfs_matrix.shape == (2, 2)
    assert abs(block_mix.hfs_matrix[0, 1]) > 0.0
    np.testing.assert_allclose(block_mix.hfs_matrix, block_mix.hfs_matrix.T, atol=1e-15)

    custom = build_spin_monomer(atom_mix.fs, nuclear=atom_mix.nuclear, hfs_terms=derive("Atom_HFS", "b*dot(S,I1)").bind({"b": 500}, "MHz"))
    for actual, expected in zip(custom.blocks, atom_mix.blocks, strict=True):
        np.testing.assert_allclose(actual.hfs_matrix, expected.hfs_matrix, atol=1e-22)


def test_atom_atom_hfs_exchange_dd_ele_ele_and_dd_ele_nuc() -> None:
    """Test Atom+Atom with HFS, identical-atom exchange, V_ele_ele, V_ele_nuc, and exact propagation."""
    # Two identical 2S1/2 atoms (L=0, S=1/2, I=1/2 -> f=0, 1), e.g., H + H
    atom = prepare_atom_monomer(
        two_L=0,
        two_S=1,
        atom_parity=1,
        two_j_levels=(1,),
        level_energies=(0.0,),
        unit="cm-1",
        nuclear=NuclearSpinSpec((1,)),
        hfs_constants=AtomHFSConstants.from_unit("MHz", fermi=1420.4),
    )
    # Verify f=0 and f=1 splitting is 1420.4 MHz
    e_f0 = next(b.energies[0] for b in atom.blocks if b.two_f == 0)
    e_f1 = next(b.energies[0] for b in atom.blocks if b.two_f == 2)
    np.testing.assert_allclose((e_f1 - e_f0) * AU2MHZ, 1420.4, rtol=1e-12)

    # Singlet (S=0) and triplet (S=1) isotropic potentials
    def interaction(R: float) -> np.ndarray:
        v_singlet = -0.1 * np.exp(-0.5 * (R - 2.0))
        v_triplet = 0.05 * np.exp(-0.5 * (R - 2.0))
        return np.array([[[v_singlet]], [[v_triplet]]], dtype=np.float64)

    pes = SpinResolvedPES(interaction, allowed_total_spins(1, 1), orbital_product_states(atom, atom))
    mH = ticc.element_mass_au("H")
    dd_mon = DDMonomer((mH,), (PROTON_G,))

    for eta in (0, 1, -1):
        system = ticc.build_ScattSystem(
            atom,
            atom,
            two_J=2,
            system_parity=1,
            potential=pes,
            reduced_mass=ticc.reduced_mass(mH, mH),
            dd_ele_ele_coeff=dd_ele_ele_coeff_au(),
            dd_ele_nuc=EleNucDD(dd_mon, dd_mon),
            molecule_exchange=eta,
        )
        grid = ticc.prepare_potential(system, (4.0, 12.0), (0.1,))
        if system.n_channel == 0:
            continue
        # Check the electronic-spin projection against the exact singlet/triplet potential.
        terms = derive("AtomAtom_HFS", "a(R)*dot(S_X,S_Y)").bind({"a": lambda R: 1.0})
        spin_system = replace(system, dd_ele_ele_coeff=0.0, dd_ele_nuc=None, interaction_terms=terms)
        h = spin_resolved.build_hamiltonian(spin_system, potential_grid=grid)
        assert isinstance(spin_system.basis, SpinChannelBasis)
        spin_matrix = terms[0].operator.matrix(channel_block(spin_system.basis))
        singlet, triplet = interaction(4.0).ravel()
        reference = (singlet + 3 * triplet) * np.eye(system.n_channel) / 4 + (triplet - singlet + 1) * spin_matrix
        np.testing.assert_allclose(h.V(4.0), reference, atol=2e-14)
        if eta:
            asymmetric = derive("AtomAtom_HFS", "a(R)*dot(S_X,I1_Y)")
            with pytest.raises(ValueError, match="exchange"):
                asymmetric.parts[0].angular.operator.matrix(channel_block(spin_system.basis))
        # Verify exact BF->SF orbital integers
        _, L = get_Bmat_spin_BF_to_SF(system.basis, require_complete_ladders=True)
        np.testing.assert_allclose(L, np.round(L), atol=1e-12)
        result = ticc.solve(system, np.array([0.005]), grid, ticc.Propagation(device="cpu"))
        S = result.Smat[0]
        np.testing.assert_allclose(S.conj().T @ S, np.eye(len(S)), atol=1e-11)
        np.testing.assert_allclose(S, S.T, atol=1e-11)


def _check_pair_generators() -> None:
    """Check F² and L² identities, including nuclear spectators and mixed FS/HFS partners."""
    atom = prepare_atom_monomer(2, 1, -1, (1, 3), (0.0, 1.0))
    atom_hfs = prepare_atom_monomer(
        2, 1, -1, (1, 3), (0.0, 1.0), nuclear=NuclearSpinSpec((1,)), hfs_constants=AtomHFSConstants.from_unit("MHz", fermi=500.0)
    )
    diatom_hfs = no_monomer(3)
    diatom = build_spin_monomer(diatom_hfs.fs)
    for left, right, key in (
        (atom, atom, "AtomAtom_FS"),
        (diatom, diatom, "DiatomDiatom_FS"),
        (atom, diatom, "AtomDiatom_FS"),
        (diatom, atom, "DiatomAtom_FS"),
        (atom_hfs, atom_hfs, "AtomAtom_HFS"),
        (atom_hfs, diatom, "AtomDiatom_HFS"),
        (diatom, atom_hfs, "DiatomAtom_HFS"),
        (diatom_hfs, diatom_hfs, "DiatomDiatom_HFS"),
    ):
        two_J = 2 + (left.blocks[0].two_f + right.blocks[0].two_f) % 2
        channels = build_spin_channels(left, right, two_J=two_J, system_parity=1)
        # Keep both ends of the spectrum without forming a large matrix.
        if len(channels) > 100:
            channels = replace(channels, channels=channels.channels[:50] + channels.channels[-50:])
        ctx = channel_block(channels)

        def square(two: int) -> float:
            return two * (two + 2) / 4

        f2 = np.array([square(c.two_fXY) for c in channels])
        xy = np.array([square(left.blocks[c.block_X].two_f) + square(right.blocks[c.block_Y].two_f) for c in channels])
        generator = "f" if key.endswith("_HFS") else "j"
        total = derive(key, f"a(R)*dot({generator}_X,{generator}_Y)")
        np.testing.assert_allclose(total.parts[0].angular.operator.matrix(ctx), np.diag((f2 - xy) / 2), atol=1e-13)
        # Recouple j and the site spins separately, including off-diagonal HFS mixing.
        components = []
        for side, mon in (("X", left), ("Y", right)):
            components.append(f"dot(L,j_{side})")
            if mon.nuclear:
                components.extend(f"dot(L,I{i + 1}_{side})" for i in range(mon.nuclear.n_sites))
        result = derive(key, "a(R)*(" + "+".join(components) + ")")
        expected = (np.diag(square(two_J) - f2) - get_Umat_spin_BF(channels)) / 2
        np.testing.assert_allclose(result.parts[0].angular.operator.matrix(ctx), expected, atol=8e-14)


def test_mixed_atom_diatom_hfs_and_diatom_atom_symmetry() -> None:
    """Verify Atom(HFS)+Diatom(FS) and Diatom(FS)+Atom(HFS) produce identical spectra and unitary S."""
    atom = prepare_atom_monomer(
        two_L=0,
        two_S=1,
        atom_parity=1,
        two_j_levels=(1,),
        level_energies=(0.0,),
        unit="cm-1",
        nuclear=NuclearSpinSpec((1,)),
        hfs_constants=AtomHFSConstants.from_unit("MHz", fermi=500.0),
    )
    _check_pair_generators()
    vib = VibPODVR(np.array([2.0]), np.array([0.0]), np.ones((1, 1)))
    diatom = build_spin_monomer(build_diatom_fs_basis(vib, (1, 3), 2, 1, FSConstants(A=0.005, B=0.001)))

    def pes_fn(R: float, coords: np.ndarray) -> np.ndarray:
        n = coords.shape[1]
        theta = coords[1]
        out = np.zeros((n, 2, 2, 2), dtype=np.float64)
        # S=0 and S=1 with diagonal and Lambda-flipping terms
        for s_idx, scale in enumerate((1.0, 0.4)):
            v_sum = scale * 0.01 * np.exp(-0.4 * R) * (1.0 + 0.3 * np.cos(theta))
            v_dif = scale * 0.003 * np.exp(-0.4 * R) * np.sin(theta) ** 2
            out[:, s_idx, 0, 0] = v_sum
            out[:, s_idx, 1, 1] = v_sum
            out[:, s_idx, 0, 1] = v_dif
            out[:, s_idx, 1, 0] = v_dif
        return out

    pes_ad = SpinResolvedPES(pes_fn, (0, 2), orbital_product_states(atom, diatom))
    pes_da = SpinResolvedPES(pes_fn, (0, 2), orbital_product_states(diatom, atom))

    sys_ad = ticc.build_ScattSystem(
        atom, diatom, two_J=3, system_parity=1, potential=pes_ad, reduced_mass=1000.0, dd_ele_ele_coeff=dd_ele_ele_coeff_au()
    )
    sys_da = ticc.build_ScattSystem(
        diatom, atom, two_J=3, system_parity=1, potential=pes_da, reduced_mass=1000.0, dd_ele_ele_coeff=dd_ele_ele_coeff_au()
    )
    assert sys_ad.n_channel == sys_da.n_channel > 0

    grid_ad = ticc.prepare_potential(sys_ad, (5.0, 8.0), (0.2,), n_theta=12)
    grid_da = ticc.prepare_potential(sys_da, (5.0, 8.0), (0.2,), n_theta=12)
    E = np.array([float(np.max(sys_ad.basis.E_int) + 0.005)])
    res_ad = ticc.solve(sys_ad, E, grid_ad, ticc.Propagation(device="cpu"))
    res_da = ticc.solve(sys_da, E, grid_da, ticc.Propagation(device="cpu"))

    for res in (res_ad, res_da):
        S = res.Smat[0]
        np.testing.assert_allclose(S.conj().T @ S, np.eye(len(S)), atol=1e-11)
        np.testing.assert_allclose(S, S.T, atol=1e-11)
    # Eigenvalues of S must match between Atom+Diatom and Diatom+Atom
    eig_ad = np.sort_complex(np.linalg.eigvals(res_ad.Smat[0]))
    eig_da = np.sort_complex(np.linalg.eigvals(res_da.Smat[0]))
    np.testing.assert_allclose(eig_ad, eig_da, atol=1e-10)


def test_dd_ele_nuc_diatom_diatom_matches_independent_cartesian_quadrature() -> None:
    """Cross-check generalized analytic dd_ele_nuc against independent Cartesian quadrature."""
    no = no_monomer(two_j_max=3)
    h2 = h2_monomer()
    basis = build_spin_channels(no, h2, two_J=1, system_parity=1, E_X_cut=5.0 * CM2AU, E_Y_cut=200.0 * CM2AU)
    mN, mO, mH = ticc.element_masses_au("N", "O", "H")
    interaction = EleNucDD(DDMonomer((mN, mO), (0.0, 0.0)), DDMonomer((mH, mH), (PROTON_G, PROTON_G)))
    prepared = dd_ele_nuc.prepare(basis, interaction)
    R = 8.0
    subset = tuple(range(min(6, basis.n_channel)))
    analytic = prepared.evaluate(R, subset)
    numeric = direct_matrix(basis, interaction, R, subset, ntheta=10, nphi=16)
    np.testing.assert_allclose(analytic, numeric.real, atol=1e-13, rtol=1e-11)
    assert np.max(np.abs(numeric.imag)) < 1e-14


def test_toml_runner_h2oh_example() -> None:
    """Verify unified TOML runner executes the H2+OH example end-to-end."""
    root = Path(__file__).resolve().parents[2] / "example" / "H2OH_2Pi"
    import importlib.util

    spec = importlib.util.spec_from_file_location("h2oh_model", root / "pes/model.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pes = SpinResolvedPES(interaction=mod.interaction, monomer_X=mod.h2_potential, monomer_Y=mod.oh_potential)
    result = ticc.run(root / "parameter/input.toml", pes=pes)
    assert isinstance(result, ticc.ScatteringResult)
    for S in result.Smat:
        np.testing.assert_allclose(S.conj().T @ S, np.eye(len(S)), atol=1e-10)
