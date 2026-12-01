"""Comprehensive tests for the unified pyticc.spin theory (Paper §1-6)."""

from pathlib import Path

import numpy as np

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.constants import AU2MHZ, CM2AU
from pyticc.match.asymptotic import get_Bmat_spin_BF_to_SF
from pyticc.matrix.interaction import dd_ele_nuc
from pyticc.pes.spin_resolved import SpinResolvedPES, allowed_total_spins, orbital_product_states
from pyticc.spin import (
    PROTON_G,
    AtomHFSConstants,
    DDMonomer,
    EleNucDD,
    FSConstants,
    NuclearSpinSpec,
    build_diatom_fs_basis,
    build_spin_channels,
    build_spin_monomer,
    dd_ele_ele_coeff_au,
    prepare_atom_monomer,
)
from tests.dd_reference import direct_matrix
from tests.hyperfine_models import h2_monomer, no_benchmark_rows, no_monomer


def test_no_hyperfine_benchmark_matches_duo_and_pgopher() -> None:
    """Verify unified SpinMonomerBasis reproduces all 24 published NO hyperfine frequencies."""
    rows = no_benchmark_rows()
    assert len(rows) == 24
    for row in rows:
        np.testing.assert_allclose(row["calculated_MHz"], row["duo_MHz"], atol=0.1, rtol=1e-4)


def test_atomic_hyperfine_diagonal_and_j_mixing() -> None:
    """Verify atomic HFS: diagonal A_j/B_j matches analytical Casimir formula, and S.I mixes j."""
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
        # Verify exact BF->SF orbital integers
        _, L = get_Bmat_spin_BF_to_SF(system.basis, require_complete_ladders=True)
        np.testing.assert_allclose(L, np.round(L), atol=1e-12)
        result = ticc.solve(system, np.array([0.005]), grid, ticc.Propagation(device="cpu"))
        S = result.Smat[0]
        np.testing.assert_allclose(S.conj().T @ S, np.eye(len(S)), atol=1e-11)
        np.testing.assert_allclose(S, S.T, atol=1e-11)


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

    spec = importlib.util.spec_from_file_location("h2oh_model", root / "model.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pes = SpinResolvedPES(interaction=mod.interaction, monomer_X=mod.h2_potential, monomer_Y=mod.oh_potential)
    result = ticc.run(root / "input.toml", pes=pes)
    assert isinstance(result, ticc.ScatteringResult)
    for S in result.Smat:
        np.testing.assert_allclose(S.conj().T @ S, np.eye(len(S)), atol=1e-10)
