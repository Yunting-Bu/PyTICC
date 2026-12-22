"""Stage 3 acceptance tests for fixed-M field-dressed 2+2 propagation and matching."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.match.smatrix import get_Smat
from pyticc.matrix.interaction.projection import interaction_workspace
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.spin_resolved import SpinResolvedPES, allowed_total_spins, orbital_product_states
from pyticc.propagation.grid import build_radial_sectors, radial_window_size
from pyticc.propagation.logd import initialize_logD_capture, initialize_logD_energies, initialize_logD_inelastic
from pyticc.scattering.energy_transfer.electric_bf import build_hamiltonian
from pyticc.scattering.potential import ArchivedArray
from pyticc.spin import FSConstants, build_diatom_fs_basis, build_spin_monomer
from tests.unit.test_fs_electric_transform import _anisotropic_scalar_pes, _direct_sf_7d_scalar_matrix, _response


def _single_grid_monomer(
    r0: float,
    two_js: tuple[int, ...],
    two_lambda_abs: int,
    two_S: int,
    constants: FSConstants,
) -> ticc.SpinMonomerBasis:
    vib = VibPODVR(np.array([r0]), np.array([0.0]), np.ones((1, 1)))
    return build_spin_monomer(build_diatom_fs_basis(vib, two_js, two_lambda_abs, two_S, constants))


def _check_free_scattering_analytical_phases_and_open_channels() -> None:
    """Zero interaction matches exact analytical free-scattering phases and open-channel thresholds."""
    r0 = 2.0
    mass = 1000.0
    reduced_mass = 2000.0
    rotor = FSConstants(B=1.0 / (2.0 * mass * r0**2))
    sigma = _single_grid_monomer(r0, (0, 2), 0, 0, rotor)
    dressed = ticc.build_DiatomFSElectricBasis(sigma, _response(r0, 0.25), electric_strength=1.0e-3)
    zero_pes = PESWrapper(interaction=lambda R, coords: np.zeros(coords.shape[1]))

    system = ticc.build_ScattSystem(dressed, dressed, two_M=0, lmax=1, potential=zero_pes, reduced_mass=reduced_mass)
    assert isinstance(system.basis, ticc.FSElectricChannelBasis)
    R_start, R_end = 4.0, 9.0
    pgrid = ticc.prepare_potential(system, (R_start, R_end), (0.02,), n_theta_X=6, n_theta_Y=6, n_phi=8)

    # One energy between thresholds (some closed channels) and one above all thresholds.
    unique_thresholds = np.unique(np.round(system.basis.E_int, 14))
    assert unique_thresholds.size >= 2
    energies = np.array([0.5 * (unique_thresholds[0] + unique_thresholds[1]), float(unique_thresholds[-1] + 2.0e-3)])
    result = ticc.solve(system, energies, pgrid, ticc.Propagation(device="cpu"))
    assert isinstance(result, ticc.ScatteringResult)

    # Verify open-channel classification matches E_int < E.
    for e_idx, energy in enumerate(energies):
        expected_open = np.flatnonzero(system.basis.E_int < energy)
        np.testing.assert_array_equal(result.open_channel_indices[e_idx], expected_open)
        assert result.Smat[e_idx].shape == (expected_open.size, expected_open.size)

    # Exact free-scattering S matrix from the inner log-derivative condition at R_start.
    L = np.asarray([ch.l for ch in system.basis], dtype=np.float64)
    W_initial = np.zeros((energies.size, system.basis.n_channel, system.basis.n_channel), dtype=np.float64)
    diag = np.arange(system.basis.n_channel)
    for e_idx, energy in enumerate(energies):
        W_initial[e_idx, diag, diag] = L * (L + 1.0) / R_start**2 + 2.0 * reduced_mass * (system.basis.E_int - energy)
    Y_start = np.asarray(initialize_logD_inelastic(W_initial))
    S_analytical = get_Smat(Y_start, R_start, energies, reduced_mass, system.basis.E_int, L)

    for e_idx in range(energies.size):
        # L=0 channels have constant W(R) so LDMD is exact to machine precision; L>0 converges as O(h^4).
        open_L = L[result.open_channel_indices[e_idx]]
        s_wave = np.flatnonzero(open_L == 0.0)
        np.testing.assert_allclose(result.Smat[e_idx][np.ix_(s_wave, s_wave)], S_analytical[e_idx][np.ix_(s_wave, s_wave)], atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(result.Smat[e_idx], S_analytical[e_idx], atol=1e-9, rtol=0.0)


def _check_zero_field_matches_spin_resolved_bf_and_shares_ptg() -> None:
    """Zero-field S^(M) block-diagonalizes by (J,P), matches spin_resolved BF, and shares .ptg grids."""
    r0 = 2.0
    mass = 1000.0
    reduced_mass = 2000.0
    rotor = FSConstants(B=1.0 / (2.0 * mass * r0**2))
    sigma = _single_grid_monomer(r0, (0, 2), 0, 0, rotor)
    dressed_zero = ticc.build_DiatomFSElectricBasis(sigma, _response(r0, 0.5), electric_strength=0.0)

    def interaction(R: float, coords: np.ndarray) -> np.ndarray:
        wall = np.exp(-(((R - 4.0) / 0.3) ** 2))
        return wall * (1.0e-3 + 3.0e-4 * _anisotropic_scalar_pes(np.cos(coords[2]), np.cos(coords[3]), coords[4]))

    pes = PESWrapper(interaction=interaction)
    # j_X, j_Y <= 1 => j_XY <= 2 => for J=0, L = j_XY <= 2, so lmax=2 covers complete J=0 blocks.
    sys_ele = ticc.build_ScattSystem(dressed_zero, dressed_zero, two_M=0, lmax=2, potential=pes, reduced_mass=reduced_mass)
    assert isinstance(sys_ele.basis, ticc.FSElectricChannelBasis)
    E0 = np.array([float(np.max(sys_ele.basis.E_int) + 1.0e-4)])

    # Prepare one SPIN_RESOLVED grid and share it directly with AB+CD_electric (and vice versa).
    # Start inside the anisotropic repulsive wall where the boundary is sensitive to the representation.
    sys_bf_plus = ticc.build_ScattSystem(sigma, sigma, two_J=0, system_parity=1, potential=pes, reduced_mass=reduced_mass)
    grid_sr = ticc.prepare_potential(sys_bf_plus, (4.0, 8.0), (0.01,), n_theta_X=8, n_theta_Y=8, n_phi=10)
    grid_ele = ticc.prepare_potential(sys_ele, (4.0, 8.0), (0.01,), n_theta_X=8, n_theta_Y=8, n_phi=10)

    res_ele_own = ticc.solve(sys_ele, E0, grid_ele, ticc.Propagation(device="cpu"))
    res_ele_shared = ticc.solve(sys_ele, E0, grid_sr, ticc.Propagation(device="cpu"))
    assert isinstance(res_ele_own, ticc.ScatteringResult)
    assert isinstance(res_ele_shared, ticc.ScatteringResult)
    np.testing.assert_allclose(res_ele_shared.Smat[0], res_ele_own.Smat[0], atol=1e-14, rtol=0.0)

    # Also verify on-the-fly build_hamiltonian(potential_grid=None) matches cached PotentialGrid.
    ham_otf = build_hamiltonian(sys_ele, n_theta_X=8, n_theta_Y=8, n_phi=10, potential_grid=None)
    res_otf = ticc.solve(ham_otf, E0, grid_ele.sectors, ticc.Propagation(device="cpu"))
    assert isinstance(res_otf, ticc.ScatteringResult)
    np.testing.assert_allclose(res_otf.Smat[0], res_ele_own.Smat[0], atol=1e-14, rtol=0.0)

    # Transform S^(M=0) to SF coupled basis via U and check zero inter-(J,P) coupling (to LDMD O(h^4) accuracy).
    transform = ticc.build_electric_transform(sigma, sigma, sys_ele.basis)
    U = transform.U
    Tt = transform.Tt
    W_start = ham_otf.W(4.0, float(E0[0]))
    assert np.min(np.linalg.eigvalsh(W_start)) > 0.0
    W_coupled = U @ W_start @ U.conj().T
    S_coupled = U @ res_ele_own.Smat[0] @ U.conj().T
    jp_labels = [(state.two_J, state.parity) for state in transform.coupled]
    for i, jp_i in enumerate(jp_labels):
        for j, jp_j in enumerate(jp_labels):
            if jp_i != jp_j:
                assert abs(W_coupled[i, j]) < 1e-14
                assert abs(S_coupled[i, j]) < 1e-8

    # Compare J=0, P=+1 and J=0, P=-1 blocks against spin_resolved BF using the AB+CD_electric .ptg!
    for parity in (1, -1):
        idx_jp = [i for i, jp in enumerate(jp_labels) if jp == (0, parity)]
        S_ele_jp = S_coupled[np.ix_(idx_jp, idx_jp)]
        sys_bf = ticc.build_ScattSystem(sigma, sigma, two_J=0, system_parity=parity, potential=pes, reduced_mass=reduced_mass)
        res_bf = ticc.solve(sys_bf, E0, grid_ele, ticc.Propagation(device="cpu", inelastic_boundary="adiabatic"))
        assert isinstance(res_bf, ticc.ScatteringResult)
        assert isinstance(res_bf.basis, ticc.SpinChannelBasis)
        S_bf = res_bf.Smat[0]
        assert S_ele_jp.shape == S_bf.shape
        bf_indices = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_fXY, c.two_K): i for i, c in enumerate(res_bf.basis)}
        bf_rows = [i for i, row in enumerate(transform.bf) if (row.two_J, row.parity) == (0, parity)]
        row_order = []
        for i in bf_rows:
            channel = transform.bf[i]
            a = channel.a
            row_order.append(bf_indices[(a.beta_X.block, a.beta_X.tau, a.beta_Y.block, a.beta_Y.tau, a.two_fXY, channel.two_K)])
        to_coupled = Tt[np.ix_(bf_rows, idx_jp)].T @ res_bf.asymptotic_transform[row_order]
        np.testing.assert_allclose(S_ele_jp, to_coupled @ S_bf @ to_coupled.T, atol=1e-8, rtol=0.0)
        np.testing.assert_allclose(np.sort_complex(np.linalg.eigvals(S_ele_jp)), np.sort_complex(np.linalg.eigvals(S_bf)), atol=1e-8, rtol=0.0)
        # Match SF channel ordering via Frobenius-invariant |S| spectrum and trace invariants.
        np.testing.assert_allclose(np.trace(S_ele_jp), np.trace(S_bf), atol=1e-8, rtol=0.0)
        np.testing.assert_allclose(np.trace(S_ele_jp @ S_ele_jp), np.trace(S_bf @ S_bf), atol=1e-8, rtol=0.0)


def _check_finite_field_matches_independent_7d_sf_benchmark() -> None:
    """Match finite-field S^(M) to independent 7D SF results with open and closed channels."""
    r0 = 2.0
    mass = 1000.0
    reduced_mass = 2000.0
    rotor = FSConstants(B=1.0 / (2.0 * mass * r0**2))
    sigma = _single_grid_monomer(r0, (0, 2), 0, 0, rotor)
    dressed = ticc.build_DiatomFSElectricBasis(sigma, _response(r0, 0.35), electric_strength=1.5e-3)

    def radial_envelope(R: float | np.ndarray) -> np.ndarray:
        return 1.5e-4 * np.exp(-(((np.asarray(R, dtype=np.float64) - 5.0) / 1.2) ** 2))

    pes = PESWrapper(interaction=lambda R, coords: radial_envelope(R) * _anisotropic_scalar_pes(np.cos(coords[2]), np.cos(coords[3]), coords[4]))
    center = ticc.build_ScattSystem(dressed, dressed, two_M=0, lmax=1, potential=pes, reduced_mass=reduced_mass)
    assert isinstance(center.basis, ticc.FSElectricChannelBasis)
    pgrid = ticc.prepare_potential(center, (4.0, 9.5), (0.05,), n_theta_X=8, n_theta_Y=8, n_phi=10)
    excited_threshold = float(dressed.block(0).relative_energies[1] + dressed.block(0).relative_energies[0])
    energy = np.array([0.5 * excited_threshold, float(np.max(center.basis.E_int) + 1.5e-3)])

    for two_M in (-2, 0, 2):
        system = ticc.build_ScattSystem(dressed, dressed, two_M=two_M, lmax=1, potential=pes, reduced_mass=reduced_mass)
        assert isinstance(system.basis, ticc.FSElectricChannelBasis)
        result = ticc.solve(system, energy, pgrid, ticc.Propagation(device="cpu"))
        assert isinstance(result, ticc.ScatteringResult)

        V_sf_ang = _direct_sf_7d_scalar_matrix(system.basis, nt=8, nd=10)

        def sf_interaction(R: float | np.ndarray, potential: np.ndarray = V_sf_ang) -> np.ndarray:
            return radial_envelope(R)[..., None, None] * potential

        ham_sf = ticc.ScattHamiltonian(basis=system.basis, reduced_mass=reduced_mass, interaction=sf_interaction)
        ref_result = ticc.solve(ham_sf, energy, pgrid.sectors, ticc.Propagation(device="cpu"))
        assert isinstance(ref_result, ticc.ScatteringResult)
        for actual, expected in zip(result.Smat, ref_result.Smat, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0.0)


def _check_true_complex_hermitian_propagation_matching_and_memory() -> None:
    """Genuine complex Hermitian V_d propagates across multiple windows with unitary non-symmetric S."""
    r0 = 2.0
    mass = 1000.0
    reduced_mass = 2000.0
    rotor = FSConstants(B=1.0 / (2.0 * mass * r0**2))
    sigma = _single_grid_monomer(r0, (0, 2), 0, 0, rotor)
    dressed = ticc.build_DiatomFSElectricBasis(sigma, _response(r0, 0.2), electric_strength=1.0e-3)
    channels = ticc.build_FSElectricChannels(dressed, dressed, two_M=0, lmax=0)
    n_ch = channels.n_channel

    rng = np.random.default_rng(7)
    raw_h = rng.normal(size=(n_ch, n_ch)) + 1.0j * rng.normal(size=(n_ch, n_ch))
    H_complex = 1.5e-4 * 0.5 * (raw_h + raw_h.conj().T)

    def complex_vd(R: float | np.ndarray) -> np.ndarray:
        r_arr = np.atleast_1d(np.asarray(R, dtype=np.float64))
        env = np.exp(-(((r_arr - 5.5) / 1.0) ** 2))
        out = env[:, None, None] * H_complex[None, :, :]
        return out[0] if np.ndim(R) == 0 else out

    # 80 sectors forces at least 2 radial windows (max 64 sectors/window).
    sectors = build_radial_sectors((4.0, 12.0), (0.05,))
    assert len(sectors) == 80
    ham = ticc.ScattHamiltonian(
        basis=channels,
        reduced_mass=reduced_mass,
        interaction=complex_vd,
        interaction_itemsize=16,
    )
    energy = np.array([float(np.max(channels.E_int) + 1.0e-3)])
    result = ticc.solve(ham, energy, sectors, ticc.Propagation(device="cpu"))
    assert isinstance(result, ticc.ScatteringResult)
    assert result.Y_propagated.dtype == np.complex128
    assert np.max(np.abs(result.Y_propagated.imag)) > 0.1
    smat = result.Smat[0]
    np.testing.assert_allclose(smat.conj().T @ smat, np.eye(n_ch), atol=1e-12, rtol=0.0)
    assert np.max(np.abs(smat - smat.T)) > 0.05

    # Complex memory sizing must shrink the radial window compared to real sizing under a tight budget.
    w_real = radial_window_size(64, n_grid=100, n_channel=128, n_energy=4, memory_limit_mb=32.0, state_itemsize=8, matrix_itemsize=8)
    w_complex = radial_window_size(64, n_grid=100, n_channel=128, n_energy=4, memory_limit_mb=32.0, state_itemsize=16, matrix_itemsize=16)
    assert w_complex < w_real

    # The weak imaginary term is smaller than the former relative cutoff at its own radial point.
    pi = _single_grid_monomer(r0, (1, 3), 2, 1, FSConstants(A=0.01, B=rotor.B, P=0.0002, Q=0.0001, gamma=0.0005))
    dressed_pi = ticc.build_DiatomFSElectricBasis(pi, _response(r0, 0.3), electric_strength=1.0e-3)
    spins = allowed_total_spins(pi.two_S, pi.two_S)
    orbitals = orbital_product_states(pi, pi)
    mirror = [orbitals.index(type(o)(-o.two_a_X, -o.two_a_Y)) for o in orbitals]
    n_orb = len(orbitals)
    random_orbital = rng.normal(size=(n_orb, n_orb)) + 1.0j * rng.normal(size=(n_orb, n_orb))
    hermitian = random_orbital + random_orbital.conj().T
    even = 0.5 * (hermitian + hermitian[np.ix_(mirror, mirror)])
    odd = 0.5 * (hermitian - hermitian[np.ix_(mirror, mirror)])

    def weak_complex_pes(R: float, coords: np.ndarray) -> np.ndarray:
        phi = coords[-1]
        scale = 1.0e-4 if R < 6.0 else 1.0e-17
        W = 1.0e-4 * np.eye(n_orb) + scale * (
            (np.sin(coords[2]) * np.cos(phi))[:, None, None] * even + (np.sin(coords[3]) * np.sin(phi))[:, None, None] * odd
        )
        return np.stack([(1.0 + 0.2 * s) * W for s in spins], axis=1)

    matrix_pes = SpinResolvedPES(weak_complex_pes, spins, orbitals)
    system = ticc.build_ScattSystem(dressed_pi, dressed_pi, two_M=2, lmax=0, potential=matrix_pes, reduced_mass=reduced_mass)
    projected = build_hamiltonian(system, n_theta_X=6, n_theta_Y=6, n_phi=12)
    points = np.array([5.0, 7.0, 7.5])
    weak = projected.V(points[1])
    batch = projected.V(points)
    assert np.max(np.abs(weak.imag)) > 1e-22
    np.testing.assert_allclose(batch[1].imag, weak.imag, atol=1e-30, rtol=1e-12)
    np.testing.assert_allclose(projected.V(points[1]).imag, weak.imag, atol=1e-30, rtol=1e-12)
    np.testing.assert_allclose(projected.V(points[::-1])[-2].imag, weak.imag, atol=1e-30, rtol=1e-12)

    # Check the tiled shared projection against the unconstrained result.
    selections = (tuple(range(projected.basis.n_channel)),)
    assert projected.device_block_interaction is not None
    device = jax.devices("cpu")[0]
    (before,) = projected.device_block_interaction(points[1:2], selections, device)
    (both,) = projected.device_block_interaction(points[:2], selections, device)
    (after,) = projected.device_block_interaction(points[1:2], selections, device)
    assert np.max(np.abs(np.asarray(before).imag)) > 1e-22
    np.testing.assert_allclose(before[0].imag, both[1].imag, atol=1e-26, rtol=1e-9)
    np.testing.assert_allclose(after, before, atol=1e-25, rtol=1e-12)
    (bounded,) = projected.V_blocks(points, selections, workspace_bytes=1024**2)
    np.testing.assert_allclose(bounded, batch, atol=1e-18, rtol=1e-12)

    # Force channel tiling with a small angular grid so the fallback reference stays inexpensive.
    small_grid = build_hamiltonian(system, n_theta_X=2, n_theta_Y=2, n_phi=4)
    (fallback,) = small_grid.V_blocks(points, selections, workspace_bytes=96 * 1024)
    expected = small_grid.V(points)
    np.testing.assert_allclose(fallback, expected, atol=1e-18, rtol=1e-12)


def _check_system_validation_and_numpy_two_m() -> None:
    """AB+CD_electric accepts Integral two_M and rejects unsupported parameters explicitly."""
    r0 = 2.0
    mass = 1000.0
    rotor = FSConstants(B=1.0 / (2.0 * mass * r0**2))
    pi_constants = FSConstants(A=0.01, B=rotor.B, gamma=0.0005, P=0.0002, Q=0.0001)
    sigma = _single_grid_monomer(r0, (0, 2), 0, 0, rotor)
    pi = _single_grid_monomer(r0, (1,), 2, 1, pi_constants)
    dressed_sigma = ticc.build_DiatomFSElectricBasis(sigma, _response(r0, 0.2), electric_strength=1.0e-3)
    dressed_pi = ticc.build_DiatomFSElectricBasis(pi, _response(r0, 0.3), electric_strength=1.0e-3)
    zero_pes = PESWrapper(interaction=lambda R, coords: np.zeros(coords.shape[1]))

    # np.int64 two_M is accepted and normalized to Python int.
    sys_np = ticc.build_ScattSystem(dressed_sigma, dressed_sigma, two_M=np.int64(0), lmax=0, potential=zero_pes, reduced_mass=2000.0)
    assert type(sys_np.two_M) is int and sys_np.two_M == 0

    # Unsupported parameters are explicitly rejected rather than silently ignored.
    with pytest.raises(ValueError, match="dd_ele_ele_coeff"):
        ticc.build_ScattSystem(dressed_pi, dressed_pi, two_M=0, lmax=0, potential=zero_pes, reduced_mass=2000.0, dd_ele_ele_coeff=1.0e-3)
    with pytest.raises(ValueError, match="two_M"):
        ticc.build_ScattSystem(dressed_sigma, dressed_sigma, two_M=0, lmax=0, M=0, potential=zero_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="Jtot"):
        ticc.build_ScattSystem(dressed_sigma, dressed_sigma, two_M=0, lmax=0, Jtot=0, potential=zero_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="Jtot"):
        ticc.build_ScattSystem(dressed_sigma, dressed_sigma, two_M=0, lmax=0, system_parity=1, potential=zero_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="K_cut"):
        ticc.build_ScattSystem(
            dressed_sigma,
            dressed_sigma,
            two_M=0,
            lmax=0,
            channel=ticc.ChannelSpec(K_cut=0),
            potential=zero_pes,
            reduced_mass=2000.0,
        )

    # Mismatched electronic-axis order in a shared .ptg is rejected.
    spins = allowed_total_spins(pi.two_S, pi.two_S)
    orbitals = orbital_product_states(pi, pi)
    rev_orbitals = tuple(reversed(orbitals))

    def const_spin_pes(R: float, coords: np.ndarray) -> np.ndarray:
        out = np.zeros((coords.shape[1], len(spins), len(orbitals), len(orbitals)), dtype=np.float64)
        for s in range(len(spins)):
            for o in range(len(orbitals)):
                out[:, s, o, o] = 1.0e-4
        return out

    pes_a = SpinResolvedPES(const_spin_pes, spins, orbitals)
    pes_b = SpinResolvedPES(const_spin_pes, spins, rev_orbitals)
    sys_a = ticc.build_ScattSystem(dressed_pi, dressed_pi, two_M=0, lmax=0, potential=pes_a, reduced_mass=2000.0)
    sys_b = ticc.build_ScattSystem(dressed_pi, dressed_pi, two_M=0, lmax=0, potential=pes_b, reduced_mass=2000.0)
    grid_a = ticc.prepare_potential(sys_a, (4.0, 6.0), (0.2,), n_theta_X=4, n_theta_Y=4, n_phi=6)
    with pytest.raises(ValueError, match="electronic-axis"):
        build_hamiltonian(sys_b, potential_grid=grid_a)


def test_stage3_fixed_m_scattering() -> None:
    """Exercise the system-to-observable path against free, BF, and independent SF references."""
    _check_system_validation_and_numpy_two_m()
    _check_free_scattering_analytical_phases_and_open_channels()
    _check_zero_field_matches_spin_resolved_bf_and_shares_ptg()
    _check_finite_field_matches_independent_7d_sf_benchmark()
    _check_true_complex_hermitian_propagation_matching_and_memory()


def _symmetric_open_shell_pes(pi: ticc.SpinMonomerBasis) -> SpinResolvedPES:
    """Build a small exchange- and reflection-symmetric 2Pi + 2Pi matrix PES."""
    spins = allowed_total_spins(pi.two_S, pi.two_S)
    orbitals = orbital_product_states(pi, pi)
    omap = {(o.two_a_X, o.two_a_Y): i for i, o in enumerate(orbitals)}
    i_mm = omap[(-2, -2)]
    i_pp = omap[(2, 2)]

    def interaction(R: float, coords: np.ndarray) -> np.ndarray:
        tX, tY, phi = coords[2], coords[3], coords[4]
        env = 2.0e-4 * np.exp(-(((R - 6.0) / 1.0) ** 2))
        ang = 1.0 + 0.2 * np.cos(tX) * np.cos(tY) + 0.1 * np.sin(tX) * np.sin(tY) * np.cos(phi)
        out = np.zeros((coords.shape[1], len(spins), len(orbitals), len(orbitals)), dtype=np.complex128)
        for s_idx, scale in enumerate((1.0, 0.85)):
            for o in range(len(orbitals)):
                out[:, s_idx, o, o] = scale * env * ang
            coup = 0.08 * scale * env * np.sin(tX) * np.sin(tY) * np.exp(1.0j * phi)
            out[:, s_idx, i_mm, i_pp] = coup
            out[:, s_idx, i_pp, i_mm] = coup.conj()
        return out

    return SpinResolvedPES(interaction=interaction, two_total_spins=spins, orbital_states=orbitals)


def test_electric_symmetry_and_propagation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _check_stage4_symmetry_blocking_recombines_to_unblocked_smatrix(tmp_path)
    _check_scalar_exchange_validates_archived_pes_in_radial_chunks(tmp_path, monkeypatch)
    _check_stage4_jax_device_path_and_multi_energy_logd_init()
    _check_stage4_toml_symmetry_and_optional_zero_response(tmp_path)


def _check_stage4_symmetry_blocking_recombines_to_unblocked_smatrix(tmp_path: Path) -> None:
    """Verify M=0 reflection, identical-molecule exchange, combined 4-block, +/-M, and empty blocks."""
    r0 = 2.0
    mass = 1000.0
    reduced_mass = 2000.0
    rotor = FSConstants(B=1.0 / (2.0 * mass * r0**2))
    pi_const = FSConstants(A=0.01, B=rotor.B, gamma=0.0005, P=0.0002, Q=0.0001)
    sigma = _single_grid_monomer(r0, (0, 2), 0, 0, rotor)
    pi = _single_grid_monomer(r0, (1,), 2, 1, pi_const)
    dressed_sigma = ticc.build_DiatomFSElectricBasis(sigma, _response(r0, 0.25), electric_strength=1.0e-3)
    dressed_pi = ticc.build_DiatomFSElectricBasis(pi, _response(r0, 0.30), electric_strength=1.0e-3)

    # 1. Closed-shell symmetric scalar PES: exchange alone, reflection alone, and all 4 (eta, sigma) blocks.
    def sym_scalar(R: float, coords: np.ndarray) -> np.ndarray:
        cX, cY, phi = np.cos(coords[2]), np.cos(coords[3]), coords[4]
        sX, sY = np.sqrt(np.clip(1.0 - cX**2, 0.0, None)), np.sqrt(np.clip(1.0 - cY**2, 0.0, None))
        env = 2.0e-4 * np.exp(-(((R - 5.5) / 1.0) ** 2))
        return env * (1.0 + 0.35 * cX * cY - 0.25 * sX * sY * np.cos(phi) + 0.12 * (sX**2) * (sY**2) * np.cos(2.0 * phi))

    sym_pes = PESWrapper(interaction=sym_scalar)
    sys_full = ticc.build_ScattSystem(dressed_sigma, dressed_sigma, two_M=0, lmax=1, potential=sym_pes, reduced_mass=reduced_mass)
    assert isinstance(sys_full.basis, ticc.FSElectricChannelBasis)
    grid_cs = ticc.prepare_potential(sys_full, (4.0, 8.5), (0.025,), n_theta_X=8, n_theta_Y=8, n_phi=10)
    E_cs = np.array([float(np.max(sys_full.basis.E_int) + 1.2e-3)])
    res_full = ticc.solve(sys_full, E_cs, grid_cs, ticc.Propagation(device="cpu"))
    assert isinstance(res_full, ticc.ScatteringResult)
    S_full = res_full.Smat[0]
    V_full_mid = build_hamiltonian(sys_full, potential_grid=grid_cs).V(5.5)
    full_transform = ticc.build_electric_transform(sigma, sigma, sys_full.basis)
    full_U = full_transform.U
    full_vk = ticc.extract_bf_vk(full_transform, sym_pes, [5.5], n_theta_X=8, n_theta_Y=8, n_phi=10)

    # 1a. Exchange-only recombination (+1 and -1).
    S_rec_ex = np.zeros_like(S_full)
    V_rec_ex = np.zeros_like(V_full_mid)
    P_sum_ex = np.zeros((sys_full.n_channel, sys_full.n_channel))
    for eta in (1, -1):
        sys_e = ticc.build_ScattSystem(
            dressed_sigma, dressed_sigma, two_M=0, lmax=1, molecule_exchange=eta, potential=sym_pes, reduced_mass=reduced_mass
        )
        assert isinstance(sys_e.basis, ticc.FSElectricChannelBasis)
        Q = sys_e.basis.adaptation_matrix()
        assert Q is not None
        np.testing.assert_allclose(Q.T @ Q, np.eye(sys_e.n_channel), atol=1e-14, rtol=0.0)
        transform = ticc.build_electric_transform(sigma, sigma, sys_e.basis)
        np.testing.assert_allclose(transform.U, full_U @ Q, atol=1e-14, rtol=0.0)
        P_sum_ex += Q @ Q.T
        V_rec_ex += Q @ build_hamiltonian(sys_e, potential_grid=grid_cs).V(5.5) @ Q.T
        res_e = ticc.solve(sys_e, E_cs, grid_cs, ticc.Propagation(device="cpu"))
        assert isinstance(res_e, ticc.ScatteringResult)
        S_rec_ex += Q @ res_e.Smat[0] @ Q.T
    np.testing.assert_allclose(P_sum_ex, np.eye(sys_full.n_channel), atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(V_rec_ex, V_full_mid, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(S_rec_ex, S_full, atol=1e-9, rtol=0.0)

    # 1b. Reflection-only recombination (+1 and -1).
    S_rec_ref = np.zeros_like(S_full)
    V_rec_ref = np.zeros_like(V_full_mid)
    for ref in (1, -1):
        sys_r = ticc.build_ScattSystem(
            dressed_sigma, dressed_sigma, two_M=0, lmax=1, reflection_symmetry=ref, potential=sym_pes, reduced_mass=reduced_mass
        )
        assert isinstance(sys_r.basis, ticc.FSElectricChannelBasis)
        Q = sys_r.basis.adaptation_matrix()
        assert Q is not None
        V_rec_ref += Q @ build_hamiltonian(sys_r, potential_grid=grid_cs).V(5.5) @ Q.T
        res_r = ticc.solve(sys_r, E_cs, grid_cs, ticc.Propagation(device="cpu"))
        assert isinstance(res_r, ticc.ScatteringResult)
        S_rec_ref += Q @ res_r.Smat[0] @ Q.T
    np.testing.assert_allclose(V_rec_ref, V_full_mid, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(S_rec_ref, S_full, atol=1e-9, rtol=0.0)

    # 1c. Combined 4-block (molecule_exchange, reflection_symmetry) recombination!
    S_rec_4 = np.zeros_like(S_full)
    V_rec_4 = np.zeros_like(V_full_mid)
    total_ch = 0
    for eta in (1, -1):
        for ref in (1, -1):
            sys_4 = ticc.build_ScattSystem(
                dressed_sigma,
                dressed_sigma,
                two_M=0,
                lmax=1,
                molecule_exchange=eta,
                reflection_symmetry=ref,
                potential=sym_pes,
                reduced_mass=reduced_mass,
            )
            assert isinstance(sys_4.basis, ticc.FSElectricChannelBasis)
            total_ch += sys_4.n_channel
            Q = sys_4.basis.adaptation_matrix()
            assert Q is not None
            transform = ticc.build_electric_transform(sigma, sigma, sys_4.basis)
            np.testing.assert_allclose(transform.U, full_U @ Q, atol=1e-14, rtol=0.0)
            _, vd = ticc.assemble_potential(transform, full_vk)
            np.testing.assert_allclose(vd[0], Q.T @ V_full_mid @ Q, atol=1e-14, rtol=0.0)
            V_rec_4 += Q @ build_hamiltonian(sys_4, potential_grid=grid_cs).V(5.5) @ Q.T
            res_4 = ticc.solve(sys_4, E_cs, grid_cs, ticc.Propagation(device="cpu"))
            assert isinstance(res_4, ticc.ScatteringResult)
            S_rec_4 += Q @ res_4.Smat[0] @ Q.T
    assert total_ch == sys_full.n_channel
    np.testing.assert_allclose(V_rec_4, V_full_mid, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(S_rec_4, S_full, atol=1e-9, rtol=0.0)

    # 2. Two-open-shell (2Pi + 2Pi) matrix PES: 4-block recombination.
    os_pes = _symmetric_open_shell_pes(pi)
    sys_os = ticc.build_ScattSystem(dressed_pi, dressed_pi, two_M=0, lmax=1, potential=os_pes, reduced_mass=reduced_mass)
    assert isinstance(sys_os.basis, ticc.FSElectricChannelBasis)
    grid_os = ticc.prepare_potential(sys_os, (5.0, 9.0), (0.025,), n_theta_X=6, n_theta_Y=6, n_phi=8)
    E_os = np.array([float(np.max(sys_os.basis.E_int) + 1.0e-3)])
    res_os = ticc.solve(sys_os, E_os, grid_os, ticc.Propagation(device="cpu"))
    assert isinstance(res_os, ticc.ScatteringResult)
    assert res_os.Y_propagated.dtype == np.complex128
    V_os_mid = build_hamiltonian(sys_os, potential_grid=grid_os).V(6.0)
    V_os_rec = np.zeros_like(V_os_mid)
    S_os_rec = np.zeros_like(res_os.Smat[0])
    for eta in (1, -1):
        for ref in (1, -1):
            sys_sub = ticc.build_ScattSystem(
                dressed_pi,
                dressed_pi,
                two_M=0,
                lmax=1,
                molecule_exchange=eta,
                reflection_symmetry=ref,
                potential=os_pes,
                reduced_mass=reduced_mass,
            )
            assert isinstance(sys_sub.basis, ticc.FSElectricChannelBasis)
            Q = sys_sub.basis.adaptation_matrix()
            assert Q is not None
            V_os_rec += Q @ build_hamiltonian(sys_sub, potential_grid=grid_os).V(6.0) @ Q.T
            res_sub = ticc.solve(sys_sub, E_os, grid_os, ticc.Propagation(device="cpu"))
            assert isinstance(res_sub, ticc.ScatteringResult)
            S_os_rec += Q @ res_sub.Smat[0] @ Q.T
    np.testing.assert_allclose(V_os_rec, V_os_mid, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(S_os_rec, res_os.Smat[0], atol=1e-9, rtol=0.0)

    # A constant term unequal on exchanged signed orbitals is Hermitian but breaks exchange.
    def asymmetric_interaction(R: float, coords: np.ndarray) -> np.ndarray:
        values = os_pes.interaction(R, coords)
        index = next(i for i, state in enumerate(os_pes.orbital_states) if state.two_a_X < state.two_a_Y)
        values[:, :, index, index] += 1.0e-4
        return values

    asymmetric = replace(os_pes, interaction=asymmetric_interaction)
    unblocked = replace(sys_os, potential=asymmetric)
    blocked = replace(sys_sub, potential=asymmetric)
    grid_options = dict(n_theta_X=4, n_theta_Y=4, n_phi=6)
    with pytest.raises(ValueError, match="Matrix PES violates complete-molecule exchange symmetry"):
        ticc.prepare_potential(blocked, (5.0, 6.0), (0.25,), **grid_options)
    bad_grid = ticc.prepare_potential(unblocked, (5.0, 6.0), (0.25,), **grid_options)
    for cached in (bad_grid, bad_grid.save(tmp_path / "asymmetric.ptg", radial_chunk=2)):
        with pytest.raises(ValueError, match="Matrix PES violates complete-molecule exchange symmetry"):
            build_hamiltonian(blocked, potential_grid=cached)
    with pytest.raises(ValueError, match="Matrix PES violates complete-molecule exchange symmetry"):
        build_hamiltonian(blocked, **grid_options).V(5.0)

    # 3. Interacting half-integer +/-M reflection mapping S^(-M) = R S^(+M) R^T.
    aniso_pes = PESWrapper(
        interaction=lambda R, c: 2.0e-4 * np.exp(-(((R - 6.0) / 0.8) ** 2)) * _anisotropic_scalar_pes(np.cos(c[2]), np.cos(c[3]), c[4])
    )
    sys_p1 = ticc.build_ScattSystem(dressed_sigma, dressed_pi, two_M=1, lmax=1, potential=aniso_pes, reduced_mass=reduced_mass)
    sys_m1 = ticc.build_ScattSystem(dressed_sigma, dressed_pi, two_M=-1, lmax=1, potential=aniso_pes, reduced_mass=reduced_mass)
    assert isinstance(sys_p1.basis, ticc.FSElectricChannelBasis) and isinstance(sys_m1.basis, ticc.FSElectricChannelBasis)
    grid_pm = ticc.prepare_potential(sys_p1, (4.0, 9.0), (0.08,), n_theta_X=8, n_theta_Y=8, n_phi=10)
    E_pm = np.array([float(np.max(sys_p1.basis.E_int) + 1.0e-3)])
    res_p1 = ticc.solve(sys_p1, E_pm, grid_pm, ticc.Propagation(device="cpu"))
    res_m1 = ticc.solve(sys_m1, E_pm, grid_pm, ticc.Propagation(device="cpu"))
    assert isinstance(res_p1, ticc.ScatteringResult) and isinstance(res_m1, ticc.ScatteringResult)
    R_pm = ticc.reflection_matrix(
        ticc.build_electric_transform(sigma, pi, sys_p1.basis),
        ticc.build_electric_transform(sigma, pi, sys_m1.basis),
    )
    np.testing.assert_allclose(res_m1.Smat[0], R_pm @ res_p1.Smat[0] @ R_pm.T, atol=1e-11, rtol=0.0)

    # 4. Empty symmetry block returns empty ScatteringResult without crashing, and asymmetric quadrature is rejected.
    sig0 = _single_grid_monomer(r0, (0,), 0, 0, rotor)
    dsig0 = ticc.build_DiatomFSElectricBasis(sig0, _response(r0, 0.2), electric_strength=1.0e-3)
    sys_empty = ticc.build_ScattSystem(dsig0, dsig0, two_M=0, lmax=0, molecule_exchange=-1, potential=sym_pes, reduced_mass=reduced_mass)
    assert sys_empty.n_channel == 0
    grid_empty = ticc.prepare_potential(sys_empty, (4.0, 6.0), (0.2,), n_theta_X=4, n_theta_Y=4, n_phi=6)
    res_empty = ticc.solve(sys_empty, np.array([1.0e-3]), grid_empty, ticc.Propagation(device="cpu"))
    assert isinstance(res_empty, ticc.ScatteringResult)
    assert res_empty.Smat[0].shape == (0, 0)
    with pytest.raises(ValueError):
        ticc.prepare_potential(sys_empty, (4.0, 6.0), (0.2,), n_theta_X=4, n_theta_Y=6, n_phi=6)
    with pytest.raises(ValueError, match="two_M=0"):
        ticc.build_ScattSystem(dressed_sigma, dressed_pi, two_M=1, lmax=1, reflection_symmetry=1, potential=aniso_pes, reduced_mass=reduced_mass)


def _check_scalar_exchange_validates_archived_pes_in_radial_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check scalar exchange symmetry across all chunks without materializing the archive."""
    monomer = _single_grid_monomer(2.0, (0, 2), 0, 0, FSConstants(B=1.25e-4))
    dressed = ticc.build_DiatomFSElectricBasis(monomer, electric_strength=0.0)
    pes = PESWrapper(interaction=lambda R, c: 1.0e-4 * np.cos(c[2]) * np.cos(c[3]))
    system = ticc.build_ScattSystem(dressed, dressed, two_M=0, lmax=1, molecule_exchange=1, potential=pes, reduced_mass=2000.0)
    grid = ticc.prepare_potential(system, (4.0, 6.0), (0.25,), n_theta_X=4, n_theta_Y=4, n_phi=4)
    expected = build_hamiltonian(system, potential_grid=grid).V(5.5)
    archived = grid.save(tmp_path / "symmetric_scalar.ptg", radial_chunk=2)
    asymmetric_values = np.asarray(grid.values).copy()
    asymmetric_values[-1, 0, 0, 0, 0, 0] += 1.0e-4
    asymmetric = replace(grid, values=asymmetric_values).save(tmp_path / "asymmetric_scalar.ptg", radial_chunk=2)

    getitem = ArchivedArray.__getitem__

    def require_one_chunk(array: ArchivedArray, selection: slice) -> np.ndarray:
        assert isinstance(selection, slice)
        assert len(range(*selection.indices(array.shape[0]))) <= array.radial_chunk
        return getitem(array, selection)

    with monkeypatch.context() as archive_patch:
        archive_patch.setattr(ArchivedArray, "__getitem__", require_one_chunk)
        hamiltonian = build_hamiltonian(system, potential_grid=archived)
        with pytest.raises(ValueError, match="PES violates complete-molecule exchange symmetry"):
            build_hamiltonian(system, potential_grid=asymmetric)
    np.testing.assert_allclose(hamiltonian.V(5.5), expected, atol=1e-14, rtol=0.0)


def _check_stage4_jax_device_path_and_multi_energy_logd_init() -> None:
    """Verify CPU vs JAX device_block_interaction equivalence and single-eigh multi-energy LogD init."""
    r0 = 2.0
    mass = 1000.0
    reduced_mass = 2000.0
    rotor = FSConstants(B=1.0 / (2.0 * mass * r0**2))
    pi_const = FSConstants(A=0.01, B=rotor.B, gamma=0.0005, P=0.0002, Q=0.0001)
    sigma = _single_grid_monomer(r0, (0, 2), 0, 0, rotor)
    pi = _single_grid_monomer(r0, (1,), 2, 1, pi_const)
    dressed_sigma = ticc.build_DiatomFSElectricBasis(sigma, _response(r0, 0.25), electric_strength=1.0e-3)
    dressed_pi = ticc.build_DiatomFSElectricBasis(pi, _response(r0, 0.30), electric_strength=1.0e-3)
    cpu_dev = jax.devices("cpu")[0]
    points = np.array([5.0, 6.0, 7.0])

    # Scalar PES with reflection_symmetry=+1 (unconstrained + tight-budget chunking).
    aniso_pes = PESWrapper(
        interaction=lambda R, c: 2.0e-4 * np.exp(-(((R - 6.0) / 1.0) ** 2)) * _anisotropic_scalar_pes(np.cos(c[2]), np.cos(c[3]), c[4])
    )
    sys_sc = ticc.build_ScattSystem(
        dressed_sigma, dressed_sigma, two_M=0, lmax=1, reflection_symmetry=1, potential=aniso_pes, reduced_mass=reduced_mass
    )
    grid_sc = ticc.prepare_potential(sys_sc, (5.0, 7.0), (0.5,), n_theta_X=6, n_theta_Y=6, n_phi=8)
    ham_sc = build_hamiltonian(sys_sc, potential_grid=grid_sc)
    assert ham_sc.device_block_interaction is not None
    v_sc_cpu = ham_sc.V(points)
    (vd_dev_sc,) = ham_sc.device_block_interaction(points, (tuple(range(sys_sc.n_channel)),), cpu_dev)
    assert vd_dev_sc.dtype == np.float64
    np.testing.assert_allclose(np.asarray(vd_dev_sc), v_sc_cpu, atol=1e-12, rtol=0.0)
    with interaction_workspace(64 * 1024):
        (vd_dev_sc_tiled,) = ham_sc.device_block_interaction(points, (tuple(range(sys_sc.n_channel)),), cpu_dev)
    np.testing.assert_allclose(np.asarray(vd_dev_sc_tiled), v_sc_cpu, atol=1e-12, rtol=0.0)

    # Open-shell 4x4 matrix PES with molecule_exchange=+1 and tight device workspace chunking.
    os_pes = _symmetric_open_shell_pes(pi)
    sys_os = ticc.build_ScattSystem(dressed_pi, dressed_pi, two_M=0, lmax=1, molecule_exchange=1, potential=os_pes, reduced_mass=reduced_mass)
    grid_os = ticc.prepare_potential(sys_os, (5.0, 7.0), (0.5,), n_theta_X=6, n_theta_Y=6, n_phi=8)
    ham_os = build_hamiltonian(sys_os, potential_grid=grid_os)
    assert ham_os.device_block_interaction is not None
    v_os_cpu = ham_os.V(points)
    (vd_dev_os,) = ham_os.device_block_interaction(points, (tuple(range(sys_os.n_channel)),), cpu_dev)
    assert vd_dev_os.dtype == np.complex128
    np.testing.assert_allclose(np.asarray(vd_dev_os), v_os_cpu, atol=1e-12, rtol=0.0)
    with interaction_workspace(128 * 1024):
        (vd_dev_os_tiled,) = ham_os.device_block_interaction(points, (tuple(range(sys_os.n_channel)),), cpu_dev)
    np.testing.assert_allclose(np.asarray(vd_dev_os_tiled), v_os_cpu, atol=1e-12, rtol=0.0)

    # Multi-vibrational open-shell PES (n_rad > 1 with angular q_size > 1) on GPU device path.
    vib2 = VibPODVR(np.array([1.8, 2.2]), np.array([0.0, 0.01]), np.eye(2))
    pi_vib2 = build_spin_monomer(build_diatom_fs_basis(vib2, (1,), 2, 1, pi_const))
    dressed_pi_vib2 = ticc.build_DiatomFSElectricBasis(pi_vib2, _response(r0, 0.30), electric_strength=1.0e-3)
    os_pes_vib2 = _symmetric_open_shell_pes(pi_vib2)
    sys_v2 = ticc.build_ScattSystem(dressed_pi_vib2, dressed_pi_vib2, two_M=0, lmax=0, potential=os_pes_vib2, reduced_mass=reduced_mass)
    grid_v2 = ticc.prepare_potential(sys_v2, (5.0, 7.0), (0.5,), n_theta_X=4, n_theta_Y=4, n_phi=6)
    ham_v2 = build_hamiltonian(sys_v2, potential_grid=grid_v2)
    assert ham_v2.device_block_interaction is not None
    with interaction_workspace(128 * 1024):
        (vd_dev_v2,) = ham_v2.device_block_interaction(points, (tuple(range(sys_v2.n_channel)),), cpu_dev)
    np.testing.assert_allclose(np.asarray(vd_dev_v2), ham_v2.V(points), atol=1e-12, rtol=0.0)

    # Genuine complex matrix PES preserves complex128 on GPU device path and matches CPU.
    spins = allowed_total_spins(pi.two_S, pi.two_S)
    orbitals = orbital_product_states(pi, pi)
    mirror = [orbitals.index(type(o)(-o.two_a_X, -o.two_a_Y)) for o in orbitals]
    n_orb = len(orbitals)
    rng = np.random.default_rng(11)
    rand_o = rng.normal(size=(n_orb, n_orb)) + 1.0j * rng.normal(size=(n_orb, n_orb))
    herm_o = rand_o + rand_o.conj().T
    even_o = 0.5 * (herm_o + herm_o[np.ix_(mirror, mirror)])
    odd_o = 0.5 * (herm_o - herm_o[np.ix_(mirror, mirror)])

    def complex_dev_pes(R: float, coords: np.ndarray) -> np.ndarray:
        phi = coords[-1]
        W = 1.0e-4 * ((np.sin(coords[2]) * np.cos(phi))[:, None, None] * even_o + (np.sin(coords[3]) * np.sin(phi))[:, None, None] * odd_o)
        return np.stack([(1.0 + 0.2 * s) * W for s in spins], axis=1)

    sys_cx = ticc.build_ScattSystem(
        dressed_pi, dressed_pi, two_M=2, lmax=0, potential=SpinResolvedPES(complex_dev_pes, spins, orbitals), reduced_mass=reduced_mass
    )
    ham_cx = build_hamiltonian(sys_cx, n_theta_X=6, n_theta_Y=6, n_phi=10)
    assert ham_cx.device_block_interaction is not None
    v_cx_cpu = ham_cx.V(points[:2])
    (vd_dev_cx,) = ham_cx.device_block_interaction(points[:2], (tuple(range(sys_cx.n_channel)),), cpu_dev)
    assert vd_dev_cx.dtype == np.complex128
    np.testing.assert_allclose(np.asarray(vd_dev_cx), v_cx_cpu, atol=1e-12, rtol=0.0)

    # Multi-energy single-eigh LogD initialization matches per-energy initialization for adiabatic & capture.
    W0 = ham_sc.W(5.0, 0.0)
    energies = np.array([1.0e-4, 5.0e-4, 1.5e-3])
    W_batch = W0[None, :, :] - 2.0 * reduced_mass * energies[:, None, None] * np.eye(W0.shape[0])
    np.testing.assert_allclose(
        np.asarray(initialize_logD_energies(W0, energies, reduced_mass, mode="inelastic", adiabatic=True)),
        np.asarray(initialize_logD_inelastic(W_batch, adiabatic=True)),
        atol=1e-13,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(initialize_logD_energies(W0, energies, reduced_mass, mode="capture")),
        np.asarray(initialize_logD_capture(W_batch)),
        atol=1e-13,
        rtol=0.0,
    )


def _check_stage4_toml_symmetry_and_optional_zero_response(tmp_path: Path) -> None:
    """TOML runner supports omitted zero-dipole CSVs, molecule_exchange, reflection_symmetry, and reports."""
    input_toml = tmp_path / "input.toml"
    input_toml.write_text(
        """
type = "AB+CD_electric"
diatom_X = ["H", "H"]
diatom_Y = ["H", "H"]
two_M = 0
lmax = 1
molecule_exchange = 1
reflection_symmetry = 1
energies_cm = [100.0]

[basis_X]
r = [0.4, 3.5]
n_dvr = 20
n_podvr = 2
vmax = 0

[basis_Y]
r = [0.4, 3.5]
n_dvr = 20
n_podvr = 2
vmax = 0

[spin.diatom_X]
two_lambda_abs = 0
two_S = 0
two_jmax = 2
constants = { unit = "cm-1", B = 60.853 }

[spin.diatom_Y]
two_lambda_abs = 0
two_S = 0
two_jmax = 2
constants = { unit = "cm-1", B = 60.853 }

[electric]
strength_au = 1.0e-3

[quadrature]
n_theta_X = 4
n_theta_Y = 4
n_phi = 4

[channels]
E_X_cut_cm = 1000.0
E_Y_cut_cm = 1000.0

[potential_grid]
radial_boundaries = [4.0, 8.0]
radial_half_steps = [0.2]
processes = 1

[propagation]
mode = "inelastic"
inelastic_boundary = "adiabatic"
device = "cpu"
"""
    )

    def monomer_potential(r: np.ndarray) -> np.ndarray:
        return 0.1 * (r - 1.4) ** 2

    def sym_interaction(R: float, coords: np.ndarray) -> np.ndarray:
        return 1.0e-4 * np.exp(-(((R - 5.5) / 1.0) ** 2)) * (1.0 + 0.2 * np.cos(coords[2]) * np.cos(coords[3]))

    pes = PESWrapper(interaction=sym_interaction, monomer_X=monomer_potential, monomer_Y=monomer_potential)
    result = ticc.run(input_toml, pes=pes)
    assert isinstance(result, ticc.ScatteringResult)
    assert isinstance(result.basis, ticc.FSElectricChannelBasis)
    assert result.basis.molecule_exchange == 1
    assert result.basis.reflection_symmetry == 1
    ch_text = ticc.report.channels(result.basis)
    s_text = ticc.report.smatrix(result)
    assert "molecule_exchange=+1" in ch_text and "reflection_symmetry=+1" in ch_text
    assert "molecule_exchange=+1" in s_text and "reflection_symmetry=+1" in s_text

    valid_input = input_toml.read_text()
    kv_input = valid_input.replace("strength_au = 1.0e-3", "strength_kv_cm = 5142.20675112")
    input_toml.write_text(kv_input)
    kv_result = ticc.run(input_toml, pes=pes)
    assert isinstance(kv_result, ticc.ScatteringResult) and isinstance(kv_result.basis, ticc.FSElectricChannelBasis)
    assert kv_result.basis.monomer_X.electric_strength == pytest.approx(1.0e-3)
    assert kv_result.basis.monomer_Y.electric_strength == pytest.approx(1.0e-3)
    np.testing.assert_allclose(kv_result.Smat[0], result.Smat[0], atol=1e-14, rtol=0.0)

    for invalid in ("", "strength_au = 1.0e-3\nstrength_kv_cm = 5142.20675112"):
        input_toml.write_text(valid_input.replace("strength_au = 1.0e-3", invalid))
        with pytest.raises(ValueError, match="Specify exactly one.*strength_au.*strength_kv_cm"):
            ticc.run(input_toml, pes=pes)

    for key, original, invalid in (
        ("two_M", 0, "0.9"),
        ("lmax", 1, "1.9"),
        ("molecule_exchange", 1, '"1"'),
        ("reflection_symmetry", 1, "true"),
    ):
        input_toml.write_text(valid_input.replace(f"{key} = {original}\n", f"{key} = {invalid}\n"))
        with pytest.raises(ValueError, match=f"{key} must be an integer"):
            ticc.run(input_toml, pes=pes)
