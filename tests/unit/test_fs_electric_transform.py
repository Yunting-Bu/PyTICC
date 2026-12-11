"""Tests for the BF/SF and field-dressed transformation and V^K projection."""

from dataclasses import replace

import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.angle import gauss_legendre_dvr, norm_YjK
from pyticc.basis.podvr import VibPODVR
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.spin_resolved import SpinResolvedPES, allowed_total_spins, orbital_product_states
from pyticc.spin import FSConstants, build_diatom_fs_basis, build_spin_monomer


def _response(r0: float, mu: float) -> ticc.ElectricResponseTable:
    r = np.array([r0 - 0.5, r0 + 0.5])
    zeros = np.zeros(2)
    return ticc.ElectricResponseTable(
        r=r,
        mu_z=np.full(2, mu),
        alpha_xx=zeros,
        alpha_zz=zeros,
        beta_zzz=zeros,
        beta_xxz=zeros,
    )


def _single_grid_monomer(grid: float, mass: float, two_js: tuple[int, ...], two_lambda_abs: int, two_S: int, constants) -> ticc.SpinMonomerBasis:
    vib = VibPODVR(np.array([grid]), np.array([0.0]), np.ones((1, 1)))
    return build_spin_monomer(build_diatom_fs_basis(vib, two_js, two_lambda_abs, two_S, constants))


def _anisotropic_scalar_pes(cos_tX: np.ndarray, cos_tY: np.ndarray, phi: np.ndarray) -> np.ndarray:
    sin_tX = np.sqrt(np.clip(1.0 - cos_tX**2, 0.0, None))
    sin_tY = np.sqrt(np.clip(1.0 - cos_tY**2, 0.0, None))
    return (
        0.7
        + 0.35 * cos_tX * cos_tY
        - 0.25 * sin_tX * sin_tY * np.cos(phi)
        + 0.15 * (3.0 * cos_tX**2 - 1.0) * cos_tY
        + 0.12 * (sin_tX**2) * (sin_tY**2) * np.cos(2.0 * phi)
    )


def _direct_sf_7d_scalar_matrix(channels: ticc.FSElectricChannelBasis, nt: int = 8, nd: int = 10) -> np.ndarray:
    """Direct 7D SF angular quadrature benchmark for a single-grid 1Sigma + 1Sigma system."""
    xX, wxX = gauss_legendre_dvr(-1.0, 1.0, nt)
    xY, wxY = gauss_legendre_dvr(-1.0, 1.0, nt)
    xR, wxR = gauss_legendre_dvr(-1.0, 1.0, nt)
    dX = np.linspace(0.0, 2.0 * np.pi, nd, endpoint=False)
    dY = np.linspace(0.0, 2.0 * np.pi, nd, endpoint=False)
    wd = 2.0 * np.pi / nd
    sX, sY, sR = np.sqrt(1.0 - xX**2), np.sqrt(1.0 - xY**2), np.sqrt(1.0 - xR**2)
    bshape = (nt, nt, nt, nd, nd)

    X_x = np.broadcast_to(sX[:, None, None, None, None] * np.cos(dX)[None, None, None, :, None], bshape)
    X_y = np.broadcast_to(sX[:, None, None, None, None] * np.sin(dX)[None, None, None, :, None], bshape)
    X_z = np.broadcast_to(xX[:, None, None, None, None], bshape)
    Y_x = np.broadcast_to(sY[None, :, None, None, None] * np.cos(dY)[None, None, None, None, :], bshape)
    Y_y = np.broadcast_to(sY[None, :, None, None, None] * np.sin(dY)[None, None, None, None, :], bshape)
    Y_z = np.broadcast_to(xY[None, :, None, None, None], bshape)
    cR_b = np.broadcast_to(xR[None, None, :, None, None], bshape)
    sR_b = np.broadcast_to(sR[None, None, :, None, None], bshape)

    bx_X, by_X, bz_X = cR_b * X_x - sR_b * X_z, X_y, sR_b * X_x + cR_b * X_z
    bx_Y, by_Y, bz_Y = cR_b * Y_x - sR_b * Y_z, Y_y, sR_b * Y_x + cR_b * Y_z
    phi_bf = np.arctan2(by_X, bx_X) - np.arctan2(by_Y, bx_Y)
    V_grid = _anisotropic_scalar_pes(bz_X, bz_Y, phi_bf)
    sqrt_W = np.sqrt(wxX[:, None, None, None, None] * wxY[None, :, None, None, None] * wxR[None, None, :, None, None] * (wd * wd))

    mon_X = channels.monomer_X.monomer
    mon_Y = channels.monomer_Y.monomer
    psi = np.zeros((channels.n_channel, *bshape), dtype=np.complex128)
    for idx, ch in enumerate(channels):
        bX = channels.monomer_X.block(ch.two_m_X)
        bY = channels.monomer_Y.block(ch.two_m_Y)
        mX, mY = ch.two_m_X // 2, ch.two_m_Y // 2
        ampX = np.zeros_like(xX)
        ampY = np.zeros_like(xY)
        for li, lvl in enumerate(bX.levels):
            ampX += bX.coefficients[li, ch.alpha_X] * norm_YjK(mon_X.blocks[lvl.block].two_f // 2, mX, xX)
        for li, lvl in enumerate(bY.levels):
            ampY += bY.coefficients[li, ch.alpha_Y] * norm_YjK(mon_Y.blocks[lvl.block].two_f // 2, mY, xY)
        ampR = norm_YjK(ch.l, ch.m_l, xR)
        phase = np.exp(1j * (mX * dX[:, None] + mY * dY[None, :])) / (2.0 * np.pi)
        psi[idx] = (
            ampX[:, None, None, None, None]
            * ampY[None, :, None, None, None]
            * ampR[None, None, :, None, None]
            * phase[None, None, None, :, :]
            * sqrt_W
        )
    psi_flat = psi.reshape(channels.n_channel, -1)
    V_sf = (psi_flat.conj() * V_grid.ravel()[None, :]) @ psi_flat.T
    assert np.max(np.abs(V_sf.imag)) < 1e-14
    return V_sf.real


def test_fs_electric_transform_bf_sf_and_field_dressed_potentials(tmp_path) -> None:
    """Check orthonormality, unit & anisotropic 7D SF benchmark, half/full matrix PES, and pruning."""
    grid = 2.0
    mass = 1000.0
    rotor_constant = FSConstants(B=1.0 / (2.0 * mass * grid**2))
    pi_constants = FSConstants(A=0.01, B=rotor_constant.B, gamma=0.0005, P=0.0002, Q=0.0001)

    sigma = _single_grid_monomer(grid, mass, (0, 2), 0, 0, rotor_constant)
    pi = _single_grid_monomer(grid, mass, (1, 3), 2, 1, pi_constants)
    dressed_sigma = ticc.build_DiatomFSElectricBasis(sigma, _response(grid, 0.2), electric_strength=1.0e-3)
    dressed_pi = ticc.build_DiatomFSElectricBasis(pi, _response(grid, 0.3), electric_strength=1.0e-3)

    # 1. Closed-shell integer-J: orthonormality, unit scalar PES, scalar phi_full == phi_half, real dtype.
    channels = ticc.build_FSElectricChannels(dressed_sigma, dressed_sigma, two_M=0, lmax=1)
    transform = ticc.build_electric_transform(sigma, sigma, channels)
    np.testing.assert_allclose(transform.Tt.T @ transform.Tt, np.eye(transform.n_coupled), atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(transform.B().T @ transform.B(), np.eye(channels.n_channel), atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(transform.U.T @ transform.U, np.eye(channels.n_channel), atol=1e-14, rtol=0.0)
    assert min(state.two_K for state in transform.bf) == 0
    assert len({label.two_fXY for label in transform.a_labels}) > 1

    constant = PESWrapper(interaction=lambda R, coordinates: np.ones(coordinates.shape[1]))
    vk_half = ticc.extract_bf_vk(transform, constant, np.array([5.0]), n_theta_X=8, n_theta_Y=8, n_phi=10)
    vk_full = ticc.extract_bf_vk(transform, constant, np.array([5.0]), n_theta_X=8, n_theta_Y=8, n_phi=20, phi_full=True)
    matrix_zero = vk_half.matrix(0)
    assert matrix_zero is not None
    assert matrix_zero.dtype == np.float64
    vc, vd = ticc.assemble_potential(transform, vk_half)
    _, vd_full = ticc.assemble_potential(transform, vk_full)
    vd_only = ticc.assemble_dressed_potential(transform, vk_half)
    np.testing.assert_allclose(vd, np.eye(channels.n_channel)[None, :, :], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(vd_full, vd, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(vd_only, vd, atol=1e-15, rtol=0.0)

    # Reuse across M and the Stark diagonalization requires the same underlying monomers.
    zero_dressed = ticc.build_DiatomFSElectricBasis(sigma, None, electric_strength=0.0)
    zero_channels = ticc.build_FSElectricChannels(zero_dressed, zero_dressed, two_M=2, lmax=1)
    zero_transform = ticc.build_electric_transform(sigma, sigma, zero_channels)
    np.testing.assert_allclose(ticc.assemble_dressed_potential(zero_transform, vk_half)[0], np.eye(zero_channels.n_channel), atol=1e-12, rtol=0.0)

    other = _single_grid_monomer(3.0, mass, (0, 2), 0, 0, rotor_constant)
    dressed_other = ticc.build_DiatomFSElectricBasis(other, _response(3.0, 0.2), electric_strength=1.0e-3)
    other_channels = ticc.build_FSElectricChannels(dressed_other, dressed_sigma, two_M=0, lmax=1)
    other_transform = ticc.build_electric_transform(other, sigma, other_channels)
    assert other_transform.a_labels == transform.a_labels
    with pytest.raises(ValueError, match="same field-free monomer basis objects"):
        ticc.assemble_dressed_potential(other_transform, vk_half)

    last_K = max(vk_half.two_K)
    missing_K = {k: matrix for k, matrix in vk_half.matrices.items() if k != last_K}
    with pytest.raises(ValueError, match=rf"missing required two_K blocks \[{last_K}\]"):
        ticc.assemble_potential(transform, replace(vk_half, matrices=missing_K, two_K=vk_half.two_K[:-1]))

    assert vk_half.a_indices_by_K is not None
    missing_row = dict(vk_half.a_indices_by_K)
    missing_row[0] = missing_row[0][1:]
    smaller_block = {**vk_half.matrices, 0: vk_half.matrices[0][..., 1:, 1:]}
    with pytest.raises(ValueError, match="two_K=0 is missing required a labels"):
        ticc.assemble_dressed_potential(transform, replace(vk_half, matrices=smaller_block, a_indices_by_K=missing_row))

    assert len(vk_half.matrices) > 1
    assert all(matrix.flags.owndata for matrix in vk_half.matrices.values())
    prepared = ticc.prepare_electric_bf_vbasis(transform, constant, n_theta_X=8, n_theta_Y=8, n_phi=10)
    raw = np.ones(prepared.vbasis.grid_shape)
    single = ticc.contract_electric_bf_vk(prepared, raw)
    np.testing.assert_allclose(ticc.assemble_dressed_potential(transform, single), vd[0], atol=1e-15, rtol=0.0)
    batch = ticc.contract_electric_bf_vk(prepared, np.stack((raw, 2.0 * raw)))
    np.testing.assert_allclose(ticc.assemble_dressed_potential(transform, batch), np.stack((vd[0], 2.0 * vd[0])), atol=1e-15, rtol=0.0)

    missing_radial_slice = {**batch.matrices, last_K: batch.matrices[last_K][:1]}
    with pytest.raises(ValueError, match=rf"two_K={last_K} has shape"):
        ticc.assemble_dressed_potential(transform, replace(batch, matrices=missing_radial_slice))

    # 2. Non-trivial anisotropic scalar PES: BF 5D -> SF dressed vs direct SF 7D quadrature (M=0 & M=1, cut).
    aniso_pes = PESWrapper(interaction=lambda R, coords: _anisotropic_scalar_pes(np.cos(coords[2]), np.cos(coords[3]), coords[4]))
    e_cut = float(np.sort(dressed_sigma.relative_energies(0))[1])
    for two_M, cut in ((0, np.inf), (2, np.inf), (0, e_cut)):
        ch_m = ticc.build_FSElectricChannels(dressed_sigma, dressed_sigma, two_M=two_M, lmax=1, E_X_cut=cut, E_Y_cut=cut)
        tr_m = ticc.build_electric_transform(sigma, sigma, ch_m)
        vk_m = ticc.extract_bf_vk(tr_m, aniso_pes, np.array([5.0]), n_theta_X=8, n_theta_Y=8, n_phi=12)
        vc_m, vd_m = ticc.assemble_potential(tr_m, vk_m)
        vd_7d = _direct_sf_7d_scalar_matrix(ch_m, nt=8, nd=10)
        np.testing.assert_allclose(vd_m[0], vd_7d, atol=1e-12, rtol=0.0)
        if cut is np.inf and two_M == 0:
            # Verify non-zero off-diagonal coupling between different j_XY channels in Vc.
            diff_fxy = [
                abs(vc_m[0, i, j]) for i, left in enumerate(tr_m.coupled) for j, right in enumerate(tr_m.coupled) if left.a.two_fXY != right.a.two_fXY
            ]
            assert max(diff_fxy) > 1e-2

    # 3. 2Pi + 2Pi anisotropic matrix PES (spin-dependent + off-diagonal Lambda' != Lambda): half vs full phi.
    pi_channels = ticc.build_FSElectricChannels(dressed_pi, dressed_pi, two_M=0, lmax=0)
    pi_transform = ticc.build_electric_transform(pi, pi, pi_channels)
    assert any(state.two_K == 0 for state in pi_transform.bf)
    spins = allowed_total_spins(pi.two_S, pi.two_S)
    orbitals = orbital_product_states(pi, pi)
    orb_map = {(o.two_a_X, o.two_a_Y): idx for idx, o in enumerate(orbitals)}

    def aniso_matrix_interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        cX, cY, phi = np.cos(coordinates[2]), np.cos(coordinates[3]), coordinates[4]
        sX, sY = np.sin(coordinates[2]), np.sin(coordinates[3])
        n_grid = coordinates.shape[1]
        values = np.zeros((n_grid, len(spins), len(orbitals), len(orbitals)), dtype=np.complex128)
        for s_idx, two_S_tot in enumerate(spins):
            s_scale = 1.0 + 0.3 * two_S_tot
            base = s_scale * (0.8 + 0.25 * cX * cY + 0.15 * sX * sY * np.cos(phi))
            for idx, o in enumerate(orbitals):
                # Diagonal term obeys W_{lambda,lambda}(-phi) = W_{-lambda,-lambda}(phi).
                asym = 0.08 * (o.two_a_X * o.two_a_Y / 4.0) * sX * sY * np.cos(phi)
                values[:, s_idx, idx, idx] = base + asym
            # Off-diagonal Lambda' != Lambda coupling obeying W_{l',l}(-phi) = W_{-l',-l}(phi) and Hermiticity.
            i_pp = orb_map[(2, 2)]
            i_mm = orb_map[(-2, -2)]
            i_pm = orb_map[(2, -2)]
            i_mp = orb_map[(-2, 2)]
            coup1 = s_scale * 0.12 * sX * sY * np.exp(1j * phi)
            values[:, s_idx, i_pp, i_mm] = coup1
            values[:, s_idx, i_mm, i_pp] = coup1.conj()
            coup2 = s_scale * 0.09 * (sX**2) * (sY**2) * np.exp(-2j * phi)
            values[:, s_idx, i_pm, i_mp] = coup2
            values[:, s_idx, i_mp, i_pm] = coup2.conj()
        return values

    matrix_pes = SpinResolvedPES(aniso_matrix_interaction, spins, orbitals)
    half = ticc.extract_bf_vk(pi_transform, matrix_pes, np.array([5.0]), n_theta_X=8, n_theta_Y=8, n_phi=16)
    full = ticc.extract_bf_vk(pi_transform, matrix_pes, np.array([5.0]), n_theta_X=8, n_theta_Y=8, n_phi=32, phi_full=True)
    for helicity in half.two_K:
        half_matrix = half.matrix(helicity)
        full_matrix = full.matrix(helicity)
        assert half_matrix is not None and full_matrix is not None
        assert half_matrix.flags.owndata and full_matrix.flags.owndata
        np.testing.assert_allclose(half_matrix, full_matrix, atol=1e-11, rtol=0.0)
    vc_pi, vd_pi = ticc.assemble_potential(pi_transform, half)
    _, vd_pi_full = ticc.assemble_potential(pi_transform, full)
    np.testing.assert_allclose(vd_pi, vd_pi_full, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(vd_pi, vd_pi.conj().swapaxes(-1, -2), atol=1e-14, rtol=0.0)
    assert np.max(np.abs(vd_pi - np.diag(np.diag(vd_pi[0])))) > 1e-3

    # 4. Sigma + 2Pi: half-integer K ladders, multiple j_XY values, anisotropic scalar half vs full.
    mixed_channels = ticc.build_FSElectricChannels(dressed_sigma, dressed_pi, two_M=1, lmax=1)
    mixed = ticc.build_electric_transform(sigma, pi, mixed_channels)
    assert all(state.two_K % 2 == 1 for state in mixed.bf)
    assert len({label.two_fXY for label in mixed.a_labels}) > 1
    np.testing.assert_allclose(mixed.Tt.T @ mixed.Tt, np.eye(mixed.n_coupled), atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(mixed.B().T @ mixed.B(), np.eye(mixed_channels.n_channel), atol=1e-14, rtol=0.0)
    vk_mix_h = ticc.extract_bf_vk(mixed, aniso_pes, np.array([5.0]), n_theta_X=8, n_theta_Y=8, n_phi=12)
    vk_mix_f = ticc.extract_bf_vk(mixed, aniso_pes, np.array([5.0]), n_theta_X=8, n_theta_Y=8, n_phi=24, phi_full=True)
    np.testing.assert_allclose(
        ticc.assemble_dressed_potential(mixed, vk_mix_h),
        ticc.assemble_dressed_potential(mixed, vk_mix_f),
        atol=1e-11,
        rtol=0.0,
    )

    # 5. Zero-field pruning: unused field-free monomer levels are not pulled into coupled/a_labels.
    sigma_big = _single_grid_monomer(grid, mass, (0, 2, 4, 6), 0, 0, rotor_constant)
    zero_dressed = ticc.build_DiatomFSElectricBasis(sigma_big, None, electric_strength=0.0)
    ch_ground = ticc.build_FSElectricChannels(zero_dressed, zero_dressed, two_M=0, lmax=1, E_X_cut=1e-12, E_Y_cut=1e-12)
    tr_ground = ticc.build_electric_transform(sigma_big, sigma_big, ch_ground)
    assert tr_ground.n_channel == 2
    assert tr_ground.n_coupled == 2
    assert len(tr_ground.a_labels) == 1

    # 6. Fixed-M propagation: system construction, PES grid, free and inelastic S matrices.
    def phase3_interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        envelope = np.exp(-(((R - 5.0) / 1.2) ** 2))
        return 1.0e-4 * envelope * _anisotropic_scalar_pes(np.cos(coordinates[2]), np.cos(coordinates[3]), coordinates[4])

    zero_pes = PESWrapper(interaction=lambda R, coordinates: np.zeros(coordinates.shape[1]))
    phase3_pes = PESWrapper(interaction=phase3_interaction)
    for pes, expect_inelastic in ((zero_pes, False), (phase3_pes, True)):
        system = ticc.build_ScattSystem(dressed_sigma, dressed_sigma, two_M=0, lmax=1, potential=pes, reduced_mass=2000.0)
        assert system.scattering_type is ticc.ScatteringType.DIATOM_DIATOM_ELECTRIC
        assert isinstance(system.basis, ticc.FSElectricChannelBasis)
        assert system.basis is not None
        potential_grid = ticc.prepare_potential(system, (4.0, 10.0), (0.1,), n_theta_X=8, n_theta_Y=8, n_phi=12)
        energy = np.array([float(np.max(system.basis.E_int) + 2.0e-3)])
        result = ticc.solve(system, energy, potential_grid, ticc.Propagation(device="cpu"))
        assert isinstance(result, ticc.ScatteringResult)
        smat = result.Smat[0]
        np.testing.assert_allclose(smat.conj().T @ smat, np.eye(smat.shape[0]), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(smat, smat.T, atol=1e-12, rtol=0.0)
        off_diagonal = np.max(np.abs(smat - np.diag(np.diag(smat))))
        if expect_inelastic:
            assert off_diagonal > 1e-6
        else:
            assert off_diagonal < 1e-12

    # Complex matrix-PES propagation: Hermitian electronic coupling and unitary S^(M).
    small_pi = _single_grid_monomer(grid, mass, (1,), 2, 1, pi_constants)
    dressed_small_pi = ticc.build_DiatomFSElectricBasis(small_pi, _response(grid, 0.3), electric_strength=1.0e-3)
    small_spins = allowed_total_spins(small_pi.two_S, small_pi.two_S)
    small_orbitals = orbital_product_states(small_pi, small_pi)
    small_map = {(o.two_a_X, o.two_a_Y): i for i, o in enumerate(small_orbitals)}
    i_plus = small_map[(2, 2)]
    i_minus = small_map[(-2, -2)]

    def complex_interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        n_grid = coordinates.shape[1]
        phi = coordinates[4]
        envelope = 1.0e-4 * np.exp(-(((R - 5.0) / 1.2) ** 2))
        values = np.zeros((n_grid, len(small_spins), len(small_orbitals), len(small_orbitals)), dtype=np.complex128)
        for spin in range(len(small_spins)):
            for orbital in range(len(small_orbitals)):
                values[:, spin, orbital, orbital] = envelope
            values[:, spin, i_plus, i_minus] = 0.2 * np.exp(1.0j * phi) * envelope
            values[:, spin, i_minus, i_plus] = 0.2 * np.exp(-1.0j * phi) * envelope
        return values

    complex_pes = SpinResolvedPES(complex_interaction, small_spins, small_orbitals)
    complex_system = ticc.build_ScattSystem(
        dressed_small_pi,
        dressed_small_pi,
        two_M=0,
        lmax=0,
        potential=complex_pes,
        reduced_mass=2000.0,
    )
    assert complex_system.basis is not None
    complex_grid = ticc.prepare_potential(complex_system, (4.0, 8.0), (0.1,), n_theta_X=8, n_theta_Y=8, n_phi=12)
    complex_energy = np.array([float(np.max(complex_system.basis.E_int) + 2.0e-3)])
    complex_result = ticc.solve(complex_system, complex_energy, complex_grid, ticc.Propagation(device="cpu"))
    assert isinstance(complex_result, ticc.ScatteringResult)
    complex_smat = complex_result.Smat[0]
    np.testing.assert_allclose(complex_smat.conj().T @ complex_smat, np.eye(complex_smat.shape[0]), atol=1e-12, rtol=0.0)

    # 7. M=0 reflection: +/-1 eigenvalues, orthonormality, and commutation with V_d.
    full_channels = ticc.build_FSElectricChannels(dressed_sigma, dressed_sigma, two_M=0, lmax=1)
    full_transform = ticc.build_electric_transform(sigma, sigma, full_channels)
    reflection = ticc.reflection_matrix(full_transform)
    np.testing.assert_allclose(reflection @ reflection, np.eye(reflection.shape[0]), atol=1e-14, rtol=0.0)
    plus_reflection, minus_reflection = ticc.reflection_eigenbasis(reflection)
    assert plus_reflection.shape[1] + minus_reflection.shape[1] == reflection.shape[0]
    vk_reflection = ticc.extract_bf_vk(full_transform, aniso_pes, np.array([5.0]), n_theta_X=8, n_theta_Y=8, n_phi=12)
    _, vd_reflection = ticc.assemble_potential(full_transform, vk_reflection)
    np.testing.assert_allclose(reflection @ vd_reflection[0], vd_reflection[0] @ reflection, atol=1e-12, rtol=0.0)

    # 8. Identical-molecule exchange adaptation: normalized channels and unitary adapted S.
    exchange_basis = ticc.build_FSElectricChannels(dressed_sigma, dressed_sigma, two_M=0, lmax=1, molecule_exchange=1)
    assert exchange_basis.molecule_exchange == 1
    assert exchange_basis.exchange is not None
    np.testing.assert_allclose(np.sum(exchange_basis.exchange.coefficients**2, axis=1), 1.0, atol=1e-14, rtol=0.0)
    exchange_system = ticc.build_ScattSystem(
        dressed_sigma,
        dressed_sigma,
        two_M=0,
        lmax=1,
        potential=zero_pes,
        reduced_mass=2000.0,
        molecule_exchange=1,
    )
    exchange_grid = ticc.prepare_potential(exchange_system, (4.0, 8.0), (0.2,), n_theta_X=8, n_theta_Y=8, n_phi=10)
    exchange_energy = np.array([float(np.max(exchange_system.basis.E_int) + 1.0e-3)])  # type: ignore[union-attr]
    exchange_result = ticc.solve(exchange_system, exchange_energy, exchange_grid, ticc.Propagation(device="cpu"))
    assert isinstance(exchange_result, ticc.ScatteringResult)
    exchange_smat = exchange_result.Smat[0]
    np.testing.assert_allclose(exchange_smat.conj().T @ exchange_smat, np.eye(exchange_smat.shape[0]), atol=1e-12, rtol=0.0)

    # 9. TOML route for AB+CD_electric with a synthetic PES.
    response_csv = tmp_path / "zero_response.csv"
    response_csv.write_text("r,mu_z,alpha_xx,alpha_zz,beta_zzz,beta_xxz\n0.4,0,0,0,0,0\n1.5,0,0,0,0,0\n3.5,0,0,0,0,0\n")
    input_toml = tmp_path / "input.toml"
    input_toml.write_text(
        """
type = "AB+CD_electric"
diatom_X = ["H", "H"]
diatom_Y = ["H", "H"]
two_M = 0
lmax = 1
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
strength_au = 0.0
response_X_csv = "zero_response.csv"
response_Y_csv = "zero_response.csv"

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
device = "cpu"
"""
    )

    def monomer_potential(r: np.ndarray) -> np.ndarray:
        return 0.1 * (r - 1.4) ** 2

    toml_pes = PESWrapper(
        interaction=lambda R, coordinates: np.zeros(coordinates.shape[1]),
        monomer_X=monomer_potential,
        monomer_Y=monomer_potential,
    )
    toml_result = ticc.run(input_toml, pes=toml_pes)
    assert isinstance(toml_result, ticc.ScatteringResult)
    assert isinstance(toml_result.basis, ticc.FSElectricChannelBasis)
    assert "Etot/cm-1" in ticc.report.smatrix(toml_result)
    assert "alpha_X" in ticc.report.channels(toml_result.basis)

    # 10. +/-M mapping: S^(-M) = R S^(M) R^T from the field-dressed reflection.
    plus_M_channels = ticc.build_FSElectricChannels(dressed_sigma, dressed_pi, two_M=1, lmax=1)
    minus_M_channels = ticc.build_FSElectricChannels(dressed_sigma, dressed_pi, two_M=-1, lmax=1)
    plus_M_transform = ticc.build_electric_transform(sigma, pi, plus_M_channels)
    minus_M_transform = ticc.build_electric_transform(sigma, pi, minus_M_channels)
    between = ticc.reflection_matrix(plus_M_transform, minus_M_transform)
    np.testing.assert_allclose(between @ between.T, np.eye(between.shape[0]), atol=1e-14, rtol=0.0)

    def free_smatrix(two_M: int) -> np.ndarray:
        system = ticc.build_ScattSystem(dressed_sigma, dressed_pi, two_M=two_M, lmax=1, potential=zero_pes, reduced_mass=2000.0)
        assert system.basis is not None
        grid = ticc.prepare_potential(system, (4.0, 8.0), (0.2,), n_theta_X=6, n_theta_Y=6, n_phi=8)
        energy = np.array([float(np.max(system.basis.E_int) + 1.0e-3)])
        result = ticc.solve(system, energy, grid, ticc.Propagation(device="cpu"))
        assert isinstance(result, ticc.ScatteringResult)
        return result.Smat[0]

    plus_smat = free_smatrix(1)
    minus_smat = free_smatrix(-1)
    np.testing.assert_allclose(minus_smat, between @ plus_smat @ between.T, atol=1e-12, rtol=0.0)
