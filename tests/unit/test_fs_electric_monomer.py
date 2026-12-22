"""Tests for the axial electric-field-dressed fine-structure monomer and SF channels."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR, build_VibPODVR
from pyticc.spin import FSConstants, build_diatom_fs_basis, build_spin_monomer


def _response(
    r0: float,
    *,
    mu: float = 0.0,
    mu_slope: float = 0.0,
    alpha_xx: float = 0.0,
    alpha_zz: float = 0.0,
    beta_zzz: float = 0.0,
    beta_xxz: float = 0.0,
) -> ticc.ElectricResponseTable:
    r = np.linspace(r0 - 1.0, r0 + 1.0, 5)
    zeros = np.zeros_like(r)
    return ticc.ElectricResponseTable(
        r=r,
        mu_z=mu + mu_slope * (r - r0),
        alpha_xx=np.full_like(r, alpha_xx) if alpha_xx else zeros,
        alpha_zz=np.full_like(r, alpha_zz) if alpha_zz else zeros,
        beta_zzz=np.full_like(r, beta_zzz) if beta_zzz else zeros,
        beta_xxz=np.full_like(r, beta_xxz) if beta_xxz else zeros,
    )


def _single_grid_sigma_monomer(grid: float, mass: float, jmax: int) -> ticc.SpinMonomerBasis:
    vib = VibPODVR(np.array([grid]), np.array([0.0]), np.ones((1, 1)))
    constant = FSConstants(B=1.0 / (2.0 * mass * grid**2))
    fs = build_diatom_fs_basis(vib, tuple(2 * j for j in range(jmax + 1)), 0, 0, constant)
    return build_spin_monomer(fs)


def _single_grid_pi_monomer(grid: float, mass: float) -> ticc.SpinMonomerBasis:
    vib = VibPODVR(np.array([grid]), np.array([0.0]), np.ones((1, 1)))
    constants = FSConstants(A=0.01, B=1.0 / (2.0 * mass * grid**2), gamma=0.0005, P=0.0002, Q=0.0001)
    fs = build_diatom_fs_basis(vib, (1, 3, 5), 2, 1, constants)
    return build_spin_monomer(fs)


def _shift_spin_monomer(monomer: ticc.SpinMonomerBasis, shift: float) -> ticc.SpinMonomerBasis:
    blocks = tuple(replace(block, reference_energy=block.reference_energy + shift, energies=block.energies + shift) for block in monomer.blocks)
    return replace(monomer, blocks=blocks, energy_zero=monomer.energy_zero + shift)


def _rigid_rotor_stark_energies(B_rot: float, mu: float, field: float, jmax: int, m: int) -> np.ndarray:
    """Independent 1Sigma rigid-rotor Stark eigenvalues for one fixed m block."""
    j_vals = np.arange(abs(m), jmax + 1, dtype=np.float64)
    H = np.diag(B_rot * j_vals * (j_vals + 1.0))
    for i in range(j_vals.size - 1):
        j = j_vals[i]
        cos_me = np.sqrt(((j + 1.0) ** 2 - m**2) / ((2.0 * j + 1.0) * (2.0 * j + 3.0)))
        H[i, i + 1] = -mu * field * cos_me
        H[i + 1, i] = H[i, i + 1]
    return np.linalg.eigvalsh(H)


def test_fs_electric_monomer_stark_spectra_and_selection_rules(tmp_path) -> None:
    """Check zero field, closed-shell dipole limit, weak-field shift, mirror phases, parity, and state-resolved CSV."""
    mass = 1000.0
    grid = 2.0
    jmax = 5
    dipole_only = _response(grid, mu=0.4)
    with_higher_orders = _response(grid, mu=0.4, alpha_xx=4.0, alpha_zz=7.0, beta_zzz=12.0, beta_xxz=-5.0)
    monomer = _single_grid_sigma_monomer(grid, mass, jmax=jmax)
    B_rot = 1.0 / (2.0 * mass * grid**2)
    field_kv_cm = 10284.41350224  # 2.0e-3 a.u. from the 2022 CODATA field conversion.

    # Zero field and non-polar (response=None) yield field-free spectra with ground zero.
    for zero_basis in (
        ticc.build_DiatomFSElectricBasis(monomer, dipole_only, electric_strength=0.0),
        ticc.build_DiatomFSElectricBasis(monomer, None, electric_strength=2.0e-3),
    ):
        assert np.isclose(zero_basis.energy_zero, monomer.energy_zero, atol=1e-15)
        for two_m in zero_basis.two_m_values:
            block = zero_basis.block(two_m)
            selected = np.asarray([monomer.blocks[level.block].energies[level.tau] for level in block.levels])
            np.testing.assert_allclose(block.energies, np.sort(selected), atol=1e-14, rtol=0.0)

    # Exact match against independent rigid-rotor Stark diagonalization, including induced contributions.
    dressed = ticc.build_DiatomFSElectricBasis(monomer, dipole_only, electric_strength=2.0e-3)
    dressed_kv = ticc.build_DiatomFSElectricBasis(monomer, dipole_only, electric_strength=field_kv_cm, electric_strength_unit="KV/cm")
    dressed_extra = ticc.build_DiatomFSElectricBasis(monomer, with_higher_orders, electric_strength=2.0e-3)
    assert dressed_kv.electric_strength == pytest.approx(2.0e-3)
    assert ticc.electric_field_to_au(-100, "kV/cm") == pytest.approx(-1.94469037983e-5, rel=1e-11, abs=0.0)
    assert np.isclose(dressed.relative_energies(0)[0], 0.0, atol=1e-15)
    e0_ref = float(_rigid_rotor_stark_energies(B_rot, 0.4, 2.0e-3, jmax, 0)[0])
    for m in range(jmax + 1):
        ref_rel = _rigid_rotor_stark_energies(B_rot, 0.4, 2.0e-3, jmax, m) - e0_ref
        np.testing.assert_allclose(dressed.relative_energies(2 * m), ref_rel, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(dressed_kv.relative_energies(2 * m), dressed.relative_energies(2 * m), atol=1e-15, rtol=0.0)
        # Extend before taking powers so intermediate j > jmax survives projection.
        j = np.arange(m + 1, jmax + 4, dtype=float)
        off = np.sqrt((j**2 - m**2) / (4 * j**2 - 1))
        x = np.diag(off, 1) + np.diag(off, -1)
        x2 = x @ x
        x3 = x2 @ x
        field = 2e-3
        hs = -field * 0.4 * x - field**2 / 2 * (4 * np.eye(len(x)) + 3 * x2) - field**3 / 6 * (12 * x3 - 15 * (x - x3))
        hs = hs[:-3, :-3]
        np.testing.assert_allclose(dressed_extra.stark_matrix(2 * m), hs, atol=1e-16, rtol=0)
        js = np.arange(m, jmax + 1)
        np.testing.assert_allclose(dressed_extra.block(2 * m).energies, np.linalg.eigvalsh(hs + np.diag(B_rot * js * (js + 1))), atol=1e-15, rtol=0)

    for name, power, rank, expected in (("alpha_zz", 2, 0, -1 / 6), ("beta_xxz", 3, 1, -1 / (5 * np.sqrt(3)))):
        response = tmp_path / "induced.csv"
        response.write_text(f"r,mu,{name}\n1,0,1\n3,0,1\n")
        op = ticc.prepare_dipole_operator(monomer, response)
        for field in (-2e-3, 2e-3):
            induced = ticc.build_DiatomFSElectricBasis(monomer, electric_strength=field, dipole_operator=op)
            assert induced.stark_matrix(0)[0, rank] == pytest.approx(expected * field**power, abs=1e-19)
            assert abs(induced.block(0).energies[0]) > 1e-18

    # Rigid-rotor weak-field second-order Stark shift analytical check.
    mu = 0.4
    field = 1.0e-5
    weak = ticc.build_DiatomFSElectricBasis(monomer, _response(grid, mu=mu), electric_strength=field)
    e0_shift = weak.block(0).energies[0] - 0.0
    assert np.isclose(e0_shift, -((mu * field) ** 2) / (6.0 * B_rot), rtol=1e-5)
    for j in (1, 2):
        for m in range(-j, j + 1):
            expected = (mu * field) ** 2 / (2.0 * B_rot) * (j * (j + 1) - 3 * m**2) / (j * (j + 1) * (2 * j - 1) * (2 * j + 3))
            idx = j - abs(m)
            actual = weak.block(2 * m).energies[idx] - B_rot * j * (j + 1)
            assert np.isclose(actual, expected, rtol=1e-5)

    # Open-shell 2Pi half-integer projections, exact +-m mirror relation, and subset energy_zero invariance.
    pi = _single_grid_pi_monomer(grid, mass)
    dressed_pi = ticc.build_DiatomFSElectricBasis(pi, _response(grid, mu=0.3), electric_strength=1.0e-3)
    assert dressed_pi.two_m_values == (-5, -3, -1, 1, 3, 5)
    assert min(float(dressed_pi.relative_energies(m)[0]) for m in dressed_pi.two_m_values) == pytest.approx(0.0, abs=1e-15)
    for two_m in (1, 3, 5):
        pos = dressed_pi.block(two_m)
        neg = dressed_pi.block(-two_m)
        np.testing.assert_allclose(neg.energies, pos.energies, atol=1e-15, rtol=0.0)
        signs = np.asarray([pi.blocks[level.block].parity * ((-1) ** ((pi.blocks[level.block].two_f - two_m) // 2)) for level in pos.levels])
        np.testing.assert_allclose(neg.coefficients, signs[:, None] * pos.coefficients, atol=1e-15, rtol=0.0)
        h_neg = np.diag([pi.blocks[level.block].energies[level.tau] for level in neg.levels]) + dressed_pi.stark_matrix(-two_m)
        np.testing.assert_allclose(neg.coefficients.T @ h_neg @ neg.coefficients, np.diag(neg.energies), atol=1e-14, rtol=0.0)

    subset_pi = ticc.build_DiatomFSElectricBasis(pi, _response(grid, mu=0.3), electric_strength=1.0e-3, two_m_values=(5,))
    assert np.isclose(subset_pi.energy_zero, dressed_pi.energy_zero, atol=1e-15)

    # A common absolute energy bias must not change relative thresholds.
    shifted_pi = _shift_spin_monomer(pi, 100.0)
    shifted_dressed = ticc.build_DiatomFSElectricBasis(shifted_pi, _response(grid, mu=0.3), electric_strength=1.0e-3)
    for two_m in dressed_pi.two_m_values:
        np.testing.assert_allclose(shifted_dressed.relative_energies(two_m), dressed_pi.relative_energies(two_m), atol=1e-14, rtol=0.0)
    channels = ticc.build_FSElectricChannels(dressed_pi, dressed_pi, two_M=0, lmax=1)
    shifted_channels = ticc.build_FSElectricChannels(shifted_dressed, shifted_dressed, two_M=0, lmax=1)
    np.testing.assert_allclose(shifted_channels.E_int - shifted_channels.E_int.min(), channels.E_int - channels.E_int.min(), atol=5e-14, rtol=0.0)

    # Permanent dipole couples only opposite monomer parities.
    rotor = _single_grid_sigma_monomer(grid, mass, jmax=2)
    dipole = ticc.build_DiatomFSElectricBasis(rotor, _response(grid, mu=0.3), electric_strength=1.0e-3)
    parities = [dipole.monomer.blocks[level.block].parity for level in dipole.block(0).levels]
    dipole_matrix = dipole.stark_matrix(0)
    for row, parity_row in enumerate(parities):
        for column, parity_column in enumerate(parities):
            if parity_row * parity_column == 1:
                assert abs(dipole_matrix[row, column]) < 1e-15

    # State-resolved CSV (OH_X2Pi_ele.csv schema): use the axial mean of the two transverse responses.
    plus = _response(grid, mu=0.3, alpha_xx=6.0, alpha_zz=8.3)
    minus = _response(grid, mu=0.3, alpha_xx=7.2, alpha_zz=8.3)
    path = tmp_path / "OH_X2Pi_ele.csv"
    with path.open("w") as stream:
        stream.write("r,two_lambda,mu_z,alpha_xx,alpha_zz,beta_zzz,beta_xxz\n")
        for two_lambda, table in ((2, plus), (-2, minus)):
            for r_val, mu_val, axx, azz in zip(table.r, table.mu_z, table.alpha_xx, table.alpha_zz, strict=True):
                stream.write(f"{r_val},{two_lambda},{mu_val},{axx},{azz},0,0\n")
    loaded_basis = ticc.build_DiatomFSElectricBasis(pi, path, electric_strength=1.0e-3)
    averaged = ticc.build_DiatomFSElectricBasis(pi, _response(grid, mu=0.3, alpha_xx=6.6, alpha_zz=8.3), electric_strength=1e-3)
    for two_m in loaded_basis.two_m_values:
        np.testing.assert_allclose(loaded_basis.block(two_m).energies, averaged.block(two_m).energies, atol=1e-15, rtol=0.0)
        neg = loaded_basis.block(-abs(two_m))
        h_neg = np.diag([pi.blocks[level.block].energies[level.tau] for level in neg.levels]) + loaded_basis.stark_matrix(-abs(two_m))
        np.testing.assert_allclose(neg.coefficients.T @ h_neg @ neg.coefficients, np.diag(neg.energies), atol=1e-14, rtol=0.0)

    # Mismatched mu_z between two_lambda = +2 and -2 must be rejected.
    bad_resolved = ticc.ElectronicElectricResponseTable(((2, _response(grid, mu=0.3)), (-2, _response(grid, mu=0.4))))
    with pytest.raises(ValueError, match="mu_z"):
        ticc.build_DiatomFSElectricBasis(pi, bad_resolved, electric_strength=1.0e-3)

    # Independent uncoupled limit: zero HFS constants leave a copy of each
    # fixed-m_j Stark spectrum for each compatible nuclear spin projection.
    response = replace(with_higher_orders, alpha_xx_off=plus.mu_z, beta_xxz_off=minus.mu_z)
    fs_only = ticc.build_DiatomFSElectricBasis(pi, response, electric_strength=1e-3)
    spectator = build_spin_monomer(pi.fs, nuclear=ticc.NuclearSpinSpec((1, 1)))
    dressed_hfs = ticc.build_DiatomFSElectricBasis(spectator, response, electric_strength=1e-3)
    assert dressed_hfs.two_j_max == fs_only.two_j_max
    for block in dressed_hfs.blocks:
        expected = np.concatenate([fs_only.block(block.two_m - mi).energies for mi in (-2, 0, 0, 2) if block.two_m - mi in fs_only.two_m_values])
        np.testing.assert_allclose(block.energies, np.sort(expected), atol=1e-15, rtol=0)

    _check_pi_response_quadrature(tmp_path, pi, monomer)
    _check_fs_electric_monomer_matches_direct_signed_hund_a_across_spin_classes()
    _check_fs_electric_monomer_multivib_podvr_integrals()
    _check_fs_electric_channels_obey_two_M_ranges_and_cutoffs()
    _check_fs_electric_splitting_is_independent_of_field_free_energy_zero()
    _check_fs_electric_channels_accept_projections_complete_after_the_partner_cutoff()
    _check_response_csv_loaders_use_normalized_header_names(tmp_path)


def _check_pi_response_quadrature(tmp_path, pi, sigma):
    """Integrate the Cartesian off-diagonal response against normalized rotation functions."""
    from scipy.linalg import expm

    path = tmp_path / "pi.csv"
    path.write_text("r,mu,alpha_xx_off,beta_xxz_off\n1,0,-0.7,3\n3,0,-0.7,3\n")
    with pytest.raises(ValueError, match="Pi monomer"):
        ticc.prepare_dipole_operator(sigma, path)
    op = ticc.prepare_dipole_operator(pi, path)
    x, w = np.polynomial.legendre.leggauss(12)
    rotations = {}
    for two_j in {b.two_f for b in pi.blocks}:
        n = np.arange(1, two_j + 1)
        up = np.diag(np.sqrt(n * (two_j + 1 - n)), -1)
        rotations[two_j] = np.array([expm(theta * (up.T - up) / 2) for theta in np.arccos(x)])
    for field in (-0.002, 0.002):
        basis = ticc.build_DiatomFSElectricBasis(pi, electric_strength=field, dipole_operator=op)
        weight = -0.5 * w * (1 - x * x) * field**2 * (-0.7 + field * x * 3)
        for block in basis.blocks:
            amplitudes = {}
            for col, level in enumerate(block.levels):
                b = pi.blocks[level.block]
                j = b.two_f
                for prim, c in zip(b.primitive_states, b.primitive_coefficients[:, level.tau], strict=True):
                    state = prim.fs_state
                    key = state.two_lambda, state.two_sigma
                    if key not in amplitudes:
                        amplitudes[key] = np.zeros((len(x), len(block.levels)))
                    d = rotations[j][:, (j + block.two_m) // 2, (j + state.two_omega) // 2]
                    amplitudes[key][:, col] += np.sqrt((j + 1) / 2) * c * d
            expected = np.zeros_like(block.coefficients)
            for (lam, spin), a in amplitudes.items():
                if (-lam, spin) in amplitudes:
                    expected += a.T @ (weight[:, None] * amplitudes[-lam, spin])
            np.testing.assert_allclose(basis.stark_matrix(block.two_m), expected, atol=1e-18, rtol=0)
            free = [pi.blocks[lvl.block].energies[lvl.tau] for lvl in block.levels]
            c = block.coefficients
            np.testing.assert_allclose(c.T @ (np.diag(free) + expected) @ c, np.diag(block.energies), atol=1e-15, rtol=0)


def _check_fs_electric_monomer_matches_direct_signed_hund_a_across_spin_classes() -> None:
    """Verify Delta-J = 0 and +-1 dipole matrix elements against direct signed Hund-(a) construction."""
    from math import sqrt

    from pyticc.spin.diatom import build_primitive_states
    from pyticc.spin.nuclear import w3

    vib = VibPODVR(np.array([1.83]), np.array([0.0]), np.ones((1, 1)))
    mu = 0.65
    strength = 1.0e-4
    table = _response(1.83, mu=mu)
    cases = (
        ((0, 2, 4), 0, 2, FSConstants.from_unit("cm-1", B=18.5, lambda_ss=1.0, gamma=-0.1)),
        ((2, 4, 6), 2, 0, FSConstants.from_unit("cm-1", B=18.5, Q=-0.04)),
        ((1, 3, 5, 7), 2, 1, FSConstants.from_unit("cm-1", A=-139.27, B=18.55, gamma=-0.12, P=0.236, Q=-0.039)),
        ((5, 7, 9), 4, 1, FSConstants.from_unit("cm-1", A=-10.0, B=18.5, gamma=-0.12, O=0.1, P=0.2, Q=0.3)),
    )
    for two_js, two_lambda_abs, two_S, constants in cases:
        monomer = build_spin_monomer(build_diatom_fs_basis(vib, two_js, two_lambda_abs, two_S, constants))
        dressed = ticc.build_DiatomFSElectricBasis(monomer, table, electric_strength=strength)
        for two_m in dressed.two_m_values:
            levels = dressed.block(two_m).levels
            prims = [state for state in build_primitive_states((0,), two_js, two_lambda_abs, two_S) if abs(two_m) <= state.two_j]
            p_idx = {state: i for i, state in enumerate(prims)}
            transform = np.zeros((len(prims), len(levels)), dtype=np.float64)
            for col, level in enumerate(levels):
                block = monomer.blocks[level.block]
                for prim, coeff in zip(block.primitive_states, block.primitive_coefficients[:, level.tau], strict=True):
                    transform[p_idx[prim.fs_state], col] = coeff
            h_prim = np.zeros((len(prims), len(prims)), dtype=np.float64)
            for i, bra in enumerate(prims):
                for j, ket in enumerate(prims):
                    if bra.two_lambda != ket.two_lambda or bra.two_sigma != ket.two_sigma:
                        continue
                    phase = (-1.0) ** ((two_m - bra.two_omega) // 2)
                    prefactor = sqrt((bra.two_j + 1) * (ket.two_j + 1))
                    h_prim[i, j] = (
                        -strength
                        * mu
                        * phase
                        * prefactor
                        * w3(bra.two_j, 2, ket.two_j, -two_m, 0, two_m)
                        * w3(bra.two_j, 2, ket.two_j, -bra.two_omega, 0, ket.two_omega)
                    )
            expected = transform.T @ h_prim @ transform
            np.testing.assert_allclose(dressed.stark_matrix(two_m), expected, atol=1e-15, rtol=0.0)
            level_energies = np.asarray(
                [
                    monomer.blocks[level.block].reference_energy - monomer.energy_zero + monomer.blocks[level.block].relative_energies[level.tau]
                    for level in levels
                ]
            )
            reference_hamiltonian = np.diag(level_energies) + expected
            reference_eigenvalues = np.linalg.eigvalsh(reference_hamiltonian)
            np.testing.assert_allclose(np.sort(dressed.block(two_m).energies - monomer.energy_zero), reference_eigenvalues, atol=1e-14, rtol=0.0)


def _check_fs_electric_monomer_multivib_podvr_integrals() -> None:
    """Check (n_podvr, n_v) radial dipole integrals with n_podvr > n_v > 1 and r-dependent mu_z(r)."""
    mass = 1800.0
    r0 = 2.0

    def potential(r: np.ndarray) -> np.ndarray:
        return 0.1 * (r - r0) ** 2

    dvr = ticc.build_SineDVR(1.0, 3.0, 40, mass, potential)
    vib = build_VibPODVR(dvr, n_podvr=5, vmax=2)
    assert vib.wavefunctions.shape == (5, 3)

    response = _response(r0, mu=0.5, mu_slope=0.3)
    strength = 1.0e-3
    constants = tuple(FSConstants(B=1.0 / (2.0 * mass * r0**2)) for _ in range(3))
    fs = build_diatom_fs_basis(vib, (0, 2, 4), 0, 0, constants)
    monomer = build_spin_monomer(fs)
    dressed = ticc.build_DiatomFSElectricBasis(monomer, response, electric_strength=strength)

    # Verify exact radial integral matrix <v'|-E * mu_z(r)|v>.
    mu_grid = response.evaluate(vib.grids).mu_z
    expected_integrals = vib.wavefunctions.T @ np.diag(-strength * mu_grid) @ vib.wavefunctions
    np.testing.assert_allclose(dressed.dipole_integrals, expected_integrals, atol=1e-15, rtol=0.0)
    assert abs(dressed.dipole_integrals[0, 1]) > 1e-5
    levels = dressed.block(0).levels
    idx_00 = next(i for i, level in enumerate(levels) if monomer.blocks[level.block].v == 0 and monomer.blocks[level.block].two_f == 0)
    idx_11 = next(i for i, level in enumerate(levels) if monomer.blocks[level.block].v == 1 and monomer.blocks[level.block].two_f == 2)
    assert np.isclose(dressed.stark_matrix(0)[idx_00, idx_11], expected_integrals[0, 1] / np.sqrt(3.0), atol=1e-15)


def _check_fs_electric_channels_obey_two_M_ranges_and_cutoffs() -> None:
    """Check the two_M constraint, integer mL, thresholds, half-integer blocks, cutoffs, and field check."""
    mass = 1000.0
    grid = 2.0
    h2 = _single_grid_sigma_monomer(grid, mass, jmax=3)
    hf = _single_grid_sigma_monomer(grid, mass, jmax=2)
    dressed_h2 = ticc.build_DiatomFSElectricBasis(h2, None, electric_strength=1.0e-3)
    dressed_hf = ticc.build_DiatomFSElectricBasis(hf, _response(grid, mu=0.3), electric_strength=1.0e-3)

    channels = ticc.build_FSElectricChannels(dressed_h2, dressed_hf, two_M=0, lmax=3)
    assert channels.n_channel > 0
    assert channels.energy_zero == dressed_h2.energy_zero + dressed_hf.energy_zero
    assert channels.E_int is channels.E_int
    assert not channels.E_int.flags.writeable
    for channel in channels:
        assert channel.two_m_l == 0 - channel.two_m_X - channel.two_m_Y
        assert channel.two_m_l == 2 * channel.m_l
        assert abs(channel.m_l) <= channel.l <= 3
        energy_x = dressed_h2.relative_energies(channel.two_m_X)[channel.alpha_X]
        energy_y = dressed_hf.relative_energies(channel.two_m_Y)[channel.alpha_Y]
        assert np.isclose(channel.E_int, energy_x + energy_y, atol=1e-15)
    open_mask = channels.open_closed(np.array([float(np.median(channels.E_int))])).open_mask
    assert open_mask.shape == (1, channels.n_channel)

    pi = _single_grid_pi_monomer(grid, mass)
    dressed_pi = ticc.build_DiatomFSElectricBasis(pi, _response(grid, mu=0.1), electric_strength=1.0e-3)
    half_integer = ticc.build_FSElectricChannels(dressed_hf, dressed_pi, two_M=1, lmax=2)
    assert half_integer.n_channel > 0
    for channel in half_integer:
        assert channel.two_m_l == 1 - channel.two_m_X - channel.two_m_Y
        assert abs(channel.m_l) <= channel.l <= 2

    energies = np.sort(np.concatenate([dressed_hf.relative_energies(two_m) for two_m in dressed_hf.two_m_values]))
    cutoff = float(energies[2])
    cut = ticc.build_FSElectricChannels(dressed_hf, dressed_hf, two_M=0, lmax=2, E_X_cut=cutoff, E_Y_cut=cutoff)
    assert cut.n_channel > 0
    for channel in cut:
        assert dressed_hf.relative_energies(channel.two_m_X)[channel.alpha_X] <= cutoff
        assert dressed_hf.relative_energies(channel.two_m_Y)[channel.alpha_Y] <= cutoff

    different_field = ticc.build_DiatomFSElectricBasis(hf, _response(grid, mu=0.3), electric_strength=2.0e-3)
    with pytest.raises(ValueError, match="electric_strength"):
        ticc.build_FSElectricChannels(dressed_hf, different_field, two_M=0, lmax=1)

    # Incomplete projection coverage is rejected rather than silently dropping channels.
    partial_hf = ticc.build_DiatomFSElectricBasis(hf, None, electric_strength=1.0e-3, two_m_values=(0,))
    with pytest.raises(ValueError, match="projection"):
        ticc.build_FSElectricChannels(partial_hf, dressed_hf, two_M=0, lmax=0)
    with pytest.raises(ValueError, match="integer"):
        dressed_hf.block(0.9)


def _check_fs_electric_splitting_is_independent_of_field_free_energy_zero() -> None:
    """Resolve the splitting of a degenerate doublet far from the input energy zero."""
    vib = VibPODVR(np.array([1.8]), np.array([100.0]), np.ones((1, 1)))
    fs = build_diatom_fs_basis(vib, (1,), 2, 1, FSConstants())
    monomer = build_spin_monomer(fs, energy_zero=0.0)
    response = _response(1.8, mu=0.6)

    dressed = ticc.build_DiatomFSElectricBasis(monomer, response, electric_strength=1e-14)
    fixed_zero = ticc.build_DiatomFSElectricBasis(monomer, response, electric_strength=1e-14, energy_zero=fs.energy_zero)

    np.testing.assert_allclose(dressed.relative_energies(1), [0.0, 4e-15], atol=0.0, rtol=1e-14)
    np.testing.assert_allclose(fixed_zero.relative_energies(1), [-2e-15, 2e-15], atol=0.0, rtol=1e-14)


def _check_fs_electric_channels_accept_projections_complete_after_the_partner_cutoff() -> None:
    """A fully prepared partner can rule out projections by its energy cutoff."""
    for partial_side in ("X", "Y"):
        monomer = _single_grid_sigma_monomer(2.0, 1000.0, jmax=1)
        full = ticc.build_DiatomFSElectricBasis(monomer, electric_strength=0.0)
        partial = ticc.build_DiatomFSElectricBasis(monomer, electric_strength=0.0, two_m_values=(0,))
        monomers = {"X": full, "Y": full}
        monomers[partial_side] = partial
        cutoffs = {"E_Y_cut" if partial_side == "X" else "E_X_cut": 0.0}

        expected = ticc.build_FSElectricChannels(full, full, two_M=0, lmax=0, **cutoffs)
        actual = ticc.build_FSElectricChannels(monomers["X"], monomers["Y"], two_M=0, lmax=0, **cutoffs)
        assert actual.channels == expected.channels
        assert actual.n_channel == 2


def _check_response_csv_loaders_use_normalized_header_names(tmp_path: Path) -> None:
    """Read scalar and signed-Lambda CSV files with spaces around column names."""
    for electronic in (False, True):
        response = tmp_path / "response.csv"
        signed_header = " two_lambda ," if electronic else ""
        signed_value = "2," if electronic else ""
        rows = (
            f"r,{signed_header} mu_z , alpha_xx, alpha_zz, beta_zzz, beta_xxz",
            f"1.5,{signed_value}0.6,0,0,0,0",
            f"2.0,{signed_value}0.8,0,0,0,0",
        )
        response.write_text("\n".join(rows) + "\n", encoding="utf-8")

        result = ticc.load_response_csv(response)
        if electronic:
            assert isinstance(result, ticc.ElectronicElectricResponseTable)
            result = result.table(2)
        assert isinstance(result, ticc.ElectricResponseTable)
        np.testing.assert_array_equal(result.mu_z, [0.6, 0.8])
        response.write_text(f"r,{signed_header}mu_z\n1.5,{signed_value}0.6\n2.0,{signed_value}0.8\n")
        minimal = ticc.load_response_csv(response)
        values = (minimal.table(2) if electronic else minimal).evaluate(1.75)
        assert values.mu_z == pytest.approx(0.7)
        assert values.alpha_xx is None and values.beta_zzz is None
    for header in ("r,alpha_zz", "mu,alpha_zz", "r,mu,mu_z", "r,mu,alpha_bad"):
        response.write_text(header + "\n")
        with pytest.raises(ValueError, match="header"):
            ticc.load_response_csv(response)
