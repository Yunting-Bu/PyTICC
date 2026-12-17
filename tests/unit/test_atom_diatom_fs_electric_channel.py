"""Stage 1-2 tests for A+BC fine-structure electric-field blocks, channels, transforms, and grids."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.angle import gauss_legendre_dvr, norm_YjK
from pyticc.basis.podvr import VibPODVR
from pyticc.matrix.interaction import spin_kernels as vmat
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import (
    SpinResolvedPES,
    allowed_total_spins,
    as_spin_resolved_pes,
    get_spin_resolved_grid,
    orbital_product_states,
)
from pyticc.scattering.energy_transfer.electric_bf import build_hamiltonian as build_atom_diatom_fs_hamiltonian
from pyticc.scattering.energy_transfer.spin_resolved import build_hamiltonian as build_spin_resolved_hamiltonian
from pyticc.scattering.potential import ArchivedArray
from pyticc.spin import FSConstants, SpinChannel, SpinChannelBasis, build_diatom_fs_basis, build_spin_monomer


def _response(r0: float = 2.0, mu: float = 0.3) -> ticc.ElectricResponseTable:
    r = np.linspace(r0 - 1.0, r0 + 1.0, 5)
    zeros = np.zeros_like(r)
    return ticc.ElectricResponseTable(
        r=r,
        mu_z=np.full_like(r, mu),
        alpha_xx=zeros,
        alpha_zz=zeros,
        beta_zzz=zeros,
        beta_xxz=zeros,
    )


def _sigma_monomer(r0: float = 2.0, mass: float = 1000.0, jmax: int = 2) -> tuple[ticc.SpinMonomerBasis, float]:
    vib = VibPODVR(np.array([r0]), np.array([0.0]), np.ones((1, 1)))
    rotor = FSConstants(B=1.0 / (2.0 * mass * r0**2))
    fs = build_diatom_fs_basis(vib, tuple(2 * j for j in range(jmax + 1)), 0, 0, rotor)
    return build_spin_monomer(fs), float(rotor.B)


def _pi_monomer(r0: float = 2.0, mass: float = 1000.0) -> ticc.SpinMonomerBasis:
    vib = VibPODVR(np.array([r0]), np.array([0.0]), np.ones((1, 1)))
    constants = FSConstants(A=0.01, B=1.0 / (2.0 * mass * r0**2), gamma=0.0005, P=0.0002, Q=0.0001)
    fs = build_diatom_fs_basis(vib, (1, 3), 2, 1, constants)
    return build_spin_monomer(fs)


def _odd_parity_p_atom() -> ticc.SpinMonomerBasis:
    return ticc.prepare_atom_monomer(2, 1, -1, (1, 3), (0.0, 0.03), unit="au", energy_zero=0.0)


def _dressed_sigma(
    strength: float = 1.0e-3,
    *,
    mu: float = 0.3,
    jmax: int = 2,
    two_m_values: tuple[int, ...] | None = None,
) -> tuple[ticc.DiatomFSElectricBasis, float]:
    monomer, rotor_b = _sigma_monomer(jmax=jmax)
    basis = ticc.build_DiatomFSElectricBasis(
        monomer,
        _response(mu=mu),
        electric_strength=strength,
        two_m_values=two_m_values,
    )
    return basis, rotor_b


def _independent_channels(
    atom: ticc.AtomFSElectricBasis,
    diatom: ticc.DiatomFSElectricBasis,
    two_M: int,
    lmax: int,
    E_X_cut: float = np.inf,
    E_Y_cut: float = np.inf,
) -> list[tuple[int, int, int, int, int, int, int, float]]:
    M = two_M / 2.0
    expected: list[tuple[int, int, int, int, int, int, int, float]] = []
    for atom_block in atom.blocks:
        m_X = atom_block.two_m / 2.0
        for alpha_X, energy_X in enumerate(atom_block.relative_energies):
            if float(energy_X) > E_X_cut:
                continue
            beta_X = atom_block.levels[alpha_X]
            for diatom_block in diatom.blocks:
                m_Y = diatom_block.two_m / 2.0
                for alpha_Y, energy_Y in enumerate(diatom_block.relative_energies):
                    if float(energy_Y) > E_Y_cut:
                        continue
                    m_l_float = M - m_X - m_Y
                    m_l = int(round(m_l_float))
                    if abs(m_l_float - m_l) > 1e-12 or abs(m_l) > lmax:
                        continue
                    for ell in range(abs(m_l), lmax + 1):
                        expected.append(
                            (
                                beta_X.block,
                                beta_X.tau,
                                atom_block.two_m,
                                alpha_Y,
                                diatom_block.two_m,
                                ell,
                                m_l,
                                float(energy_X) + float(energy_Y),
                            )
                        )
    return expected


def _channel_records(basis: ticc.FSElectricChannelBasis) -> list[tuple[int, int, int, int, int, int, int, float]]:
    records = []
    for channel in basis:
        beta_X = basis.level_X(channel)
        records.append(
            (
                beta_X.block,
                beta_X.tau,
                channel.two_m_X,
                channel.alpha_Y,
                channel.two_m_Y,
                channel.l,
                channel.m_l,
                float(channel.E_int),
            )
        )
    return records


def _assert_basis_matches_independent(
    basis: ticc.FSElectricChannelBasis,
    two_M: int,
    lmax: int,
    E_X_cut: float = np.inf,
    E_Y_cut: float = np.inf,
) -> None:
    assert isinstance(basis.monomer_X, ticc.AtomFSElectricBasis)
    assert isinstance(basis.monomer_Y, ticc.DiatomFSElectricBasis)
    expected = _independent_channels(basis.monomer_X, basis.monomer_Y, two_M, lmax, E_X_cut, E_Y_cut)
    actual = _channel_records(basis)
    assert len(actual) == len(expected)
    actual_sorted = sorted(actual)
    expected_sorted = sorted(expected)
    assert [row[:7] for row in actual_sorted] == [row[:7] for row in expected_sorted]
    np.testing.assert_allclose(
        [row[7] for row in actual_sorted],
        [row[7] for row in expected_sorted],
        atol=1e-14,
        rtol=0.0,
    )
    np.testing.assert_array_equal(basis.E_int, [channel.E_int for channel in basis])
    assert basis.two_M == two_M
    assert basis.M == two_M / 2.0
    assert basis.lmax == lmax
    assert basis.E_X_cut == float(E_X_cut)
    assert basis.E_Y_cut == float(E_Y_cut)
    assert basis.molecule_exchange == 0
    assert basis.reflection_symmetry == 0
    assert basis.energy_zero == basis.monomer_X.energy_zero + basis.monomer_Y.energy_zero
    assert basis.electric_strength == basis.monomer_Y.electric_strength


def _scalar_anisotropic_pes(R: float, coords: np.ndarray) -> np.ndarray:
    cos_theta = np.cos(coords[1])
    return 0.002 + 0.001 * cos_theta + 0.0007 * (3.0 * cos_theta**2 - 1.0)


def _direct_sigma_scalar_sf_matrix(
    channels: ticc.FSElectricChannelBasis,
    diatom_basis: ticc.DiatomFSElectricBasis,
    diatom_monomer: ticc.SpinMonomerBasis,
    interaction,
    *,
    R: float = 5.0,
    n_theta_r: int = 10,
    n_delta: int = 16,
) -> np.ndarray:
    """Independent SF integral for A(1S)+BC(1Sigma) field-dressed channels."""
    vib = diatom_monomer.vib
    x_r, w_r = gauss_legendre_dvr(-1.0, 1.0, n_theta_r)
    x_R, w_R = gauss_legendre_dvr(-1.0, 1.0, n_theta_r)
    delta, w_delta = gauss_legendre_dvr(0.0, 2.0 * np.pi, n_delta)
    sin_r = np.sqrt(1.0 - x_r**2)
    sin_R = np.sqrt(1.0 - x_R**2)
    cos_gamma = x_r[:, None, None] * x_R[None, :, None] + sin_r[:, None, None] * sin_R[None, :, None] * np.cos(delta)[None, None, :]
    gamma = np.arccos(np.clip(cos_gamma, -1.0, 1.0))
    n_r = vib.grids.size
    r_grid = np.broadcast_to(vib.grids[:, None, None, None], (n_r, x_r.size, x_R.size, delta.size))
    gamma_grid = np.broadcast_to(gamma[None, :, :, :], (n_r, x_r.size, x_R.size, delta.size))
    coordinates = np.vstack((r_grid.reshape(-1), gamma_grid.reshape(-1)))
    potential = np.asarray(interaction(R, coordinates), dtype=np.float64).reshape(n_r, x_r.size, x_R.size, delta.size)

    def amplitude(channel: ticc.FSElectricChannel) -> np.ndarray:
        block = diatom_basis.block(channel.two_m_Y)
        result = np.zeros((n_r, x_r.size), dtype=np.float64)
        for level_index, level in enumerate(block.levels):
            coefficient = block.coefficients[level_index, channel.alpha_Y]
            if coefficient == 0.0:
                continue
            spin_block = diatom_monomer.blocks[level.block]
            assert isinstance(diatom_monomer.fs, ticc.DiatomFSBasis)
            fs_block = diatom_monomer.fs.blocks[spin_block.coupled_states[level.tau].fs_block]
            primitive = spin_block.primitive_coefficients[:, level.tau]
            radial = vib.wavefunctions[:, spin_block.v]
            result += float(coefficient * primitive[0]) * radial[:, None] * norm_YjK(fs_block.two_j // 2, channel.two_m_Y // 2, x_r)[None, :]
        return result

    amplitudes = [amplitude(channel) for channel in channels]
    matrix = np.zeros((channels.n_channel, channels.n_channel), dtype=np.complex128)
    for i, bra in enumerate(channels):
        for j, ket in enumerate(channels):
            if bra.two_m_Y + 2 * bra.m_l != ket.two_m_Y + 2 * ket.m_l:
                continue
            phase = np.exp(1j * ((ket.two_m_Y - bra.two_m_Y) / 2.0) * delta)
            after_delta = np.einsum("pqrd,d->pqr", potential, w_delta * phase)
            bra_orbital = norm_YjK(bra.l, bra.m_l, x_R)
            ket_orbital = norm_YjK(ket.l, ket.m_l, x_R)
            after_R = np.einsum("pqr,r,r->pq", after_delta, bra_orbital * ket_orbital, w_R)
            value = (0.5 / np.pi) * np.einsum("pq,pq,pq->", amplitudes[i], amplitudes[j], after_R * w_r[None, :])
            matrix[i, j] = value
    assert np.max(np.abs(matrix.imag)) < 1e-12
    return matrix.real


def _matrix_pes(
    atom_monomer: ticc.SpinMonomerBasis,
    diatom_monomer: ticc.SpinMonomerBasis,
    *,
    unit: bool = False,
) -> tuple[SpinResolvedPES, tuple[int, ...], tuple]:
    spins = allowed_total_spins(atom_monomer.two_S, diatom_monomer.two_S)
    orbitals = orbital_product_states(atom_monomer, diatom_monomer)
    n_orb = len(orbitals)

    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        n_grid = coordinates.shape[1]
        theta = coordinates[1]
        out = np.zeros((n_grid, len(spins), n_orb, n_orb), dtype=np.complex128)
        if unit:
            for spin_index in range(len(spins)):
                out[:, spin_index, :, :] = np.eye(n_orb)
            return out
        for spin_index in range(len(spins)):
            scale = 1.0 + 0.2 * spin_index
            for i in range(n_orb):
                out[:, spin_index, i, i] = 1.0e-4 * scale * (1.0 + 0.2 * np.cos(theta) + 0.1 * np.cos(2.0 * theta))
            for i in range(n_orb):
                for j in range(i + 1, n_orb):
                    value = 1.0e-5 * scale * np.exp(1j * (i + j + 1) * theta)
                    out[:, spin_index, i, j] = value
                    out[:, spin_index, j, i] = value.conj()
        return out

    return SpinResolvedPES(interaction, spins, orbitals), spins, orbitals


def _fixed_jp_block_differences(
    transform: ticc.ElectricTransformBasis,
    potential: SpinResolvedPES,
    quadrature: AngularQuadrature,
    *,
    R: float = 5.0,
) -> float:
    """Compare V_c blocks against independent field-free fixed-(J,P) spin kernels."""
    atom_monomer, diatom_monomer = transform.monomer_X, transform.monomer_Y
    assert quadrature.theta_Y is not None
    raw = get_spin_resolved_grid(potential, R, diatom_monomer.vib.grids, quadrature.theta_Y)
    vk = ticc.extract_bf_vk(transform, potential, [R], quadrature=quadrature)
    vc, _ = ticc.assemble_potential(transform, vk)
    t_full = transform.Tt
    max_diff = 0.0
    for block in transform.jp_blocks:
        bf_entries = [(index, state) for index, state in enumerate(transform.bf) if state.two_J == block.two_J and state.parity == block.parity]
        channels = tuple(
            SpinChannel(
                block_X=state.a.beta_X.block,
                tau_X=state.a.beta_X.tau,
                block_Y=state.a.beta_Y.block,
                tau_Y=state.a.beta_Y.tau,
                two_fXY=state.a.two_fXY,
                two_K=state.two_K,
                E_int=0.0,
            )
            for _, state in bf_entries
        )
        spin_basis = SpinChannelBasis(channels, atom_monomer, diatom_monomer, two_J=block.two_J, system_parity=block.parity)
        vb = vmat.prepare_spin_vbasis(
            spin_basis,
            quadrature,
            two_total_spins=potential.two_total_spins,
            orbital_states=potential.orbital_states,
            reflect_orbitals=False,
        )
        v_bf = vmat.contract_spin_vbasis(vb, raw)
        bf_global = [index for index, _ in bf_entries]
        t_block = t_full[np.ix_(bf_global, range(block.coupled_slice.start, block.coupled_slice.stop))]
        reference = t_block.T @ v_bf @ t_block
        ours = vc[0][block.coupled_slice, block.coupled_slice]
        max_diff = max(max_diff, float(np.max(np.abs(ours - reference))))
    return max_diff


def _assert_hamiltonian_device_matches(hamiltonian: ticc.ScattHamiltonian, points: np.ndarray) -> None:
    device = jax.devices("cpu")[0]
    expected = hamiltonian.V(points)
    full = tuple(range(hamiltonian.basis.n_channel))
    assert hamiltonian.device_block_interaction is not None
    (actual,) = hamiltonian.device_block_interaction(points, (full,), device)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-12, rtol=0.0)
    if hamiltonian.basis.n_channel > 4:
        subsets = (tuple(range(0, 3)), tuple(range(hamiltonian.basis.n_channel - 2, hamiltonian.basis.n_channel)))
        device_blocks = hamiltonian.device_block_interaction(points, subsets, device)
        for indices, block in zip(subsets, device_blocks, strict=True):
            assert block.dtype == expected.dtype
            index_array = np.asarray(indices)
            np.testing.assert_allclose(
                np.asarray(block),
                expected[:, index_array[:, None], index_array[None, :]],
                atol=1e-12,
                rtol=0.0,
            )


def test_atom_fs_electric_stage1_blocks_channels_and_coverage() -> None:
    """Check atom blocks, independent channel enumeration, coverage, cutoffs, and field independence."""
    structureless = ticc.prepare_structureless_atom()
    structureless_basis = ticc.build_AtomFSElectricBasis(structureless)
    assert structureless_basis.two_m_values == (0,)
    zero_block = structureless_basis.block(0)
    assert zero_block.levels == (ticc.FSElectricLevelRef(0, 0),)
    np.testing.assert_allclose(zero_block.relative_energies, [0.0], atol=0.0, rtol=0.0)
    np.testing.assert_array_equal(zero_block.coefficients, np.eye(1))
    assert structureless_basis.relative_energies(0) is zero_block.relative_energies

    atom = _odd_parity_p_atom()
    atom_basis = ticc.build_AtomFSElectricBasis(atom)
    assert atom_basis.two_m_values == (-3, -1, 1, 3)
    assert atom_basis.block(-1).n_state == 2
    assert atom_basis.block(1).n_state == 2
    assert atom_basis.block(-3).n_state == 1
    assert atom_basis.block(3).n_state == 1
    np.testing.assert_allclose(atom_basis.relative_energies(1), [0.0, 0.03], atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(atom_basis.relative_energies(3), [0.03], atol=1e-15, rtol=0.0)
    for block in atom_basis.blocks:
        np.testing.assert_array_equal(block.coefficients, np.eye(block.n_state))
        for level in block.levels:
            spin_block = atom.blocks[level.block]
            assert spin_block.parity == -1
            assert abs(block.two_m) <= spin_block.two_f
            assert (spin_block.two_f - block.two_m) % 2 == 0
            assert level.tau == 0
    assert ticc.available_atom_two_m_values(atom) == (-3, -1, 1, 3)

    sigma_basis, _ = _dressed_sigma(strength=1.0e-3, mu=0.3, jmax=2)
    for two_M in (0, 2):
        for lmax in (0, 1):
            channels = ticc.build_FSElectricChannels(structureless_basis, sigma_basis, two_M, lmax)
            _assert_basis_matches_independent(channels, two_M, lmax)
    sigma_small, _ = _dressed_sigma(strength=1.0e-3, mu=0.25, jmax=1)
    for two_M in (-1, 1):
        channels = ticc.build_FSElectricChannels(atom_basis, sigma_small, two_M, 2)
        _assert_basis_matches_independent(channels, two_M, 2)
        assert channels.n_channel > 0
        assert all(channel.two_m_X % 2 for channel in channels)
        assert all(channel.two_m_Y % 2 == 0 for channel in channels)
    pi_basis = ticc.build_DiatomFSElectricBasis(_pi_monomer(), _response(mu=0.2), electric_strength=1.0e-3)
    pi_channels = ticc.build_FSElectricChannels(structureless_basis, pi_basis, two_M=1, lmax=1)
    _assert_basis_matches_independent(pi_channels, 1, 1)
    assert pi_channels.n_channel > 0
    bare_atom_channels = ticc.build_FSElectricChannels(atom, sigma_small, two_M=1, lmax=1)
    assert bare_atom_channels.monomer_X.monomer == atom
    _assert_basis_matches_independent(bare_atom_channels, 1, 1)

    integer_atom = ticc.prepare_atom_monomer(2, 0, 1, (2,), (0.0,), unit="au", energy_zero=0.0)
    atom_full = ticc.build_AtomFSElectricBasis(integer_atom)
    diatom_partial, _ = _dressed_sigma(strength=1.0e-3, mu=0.3, jmax=1, two_m_values=(2,))
    with pytest.raises(ValueError, match="missing two_m_Y"):
        ticc.build_FSElectricChannels(atom_full, diatom_partial, two_M=0, lmax=0)
    atom_partial = ticc.build_AtomFSElectricBasis(integer_atom, two_m_values=(0,))
    diatom_full, rotor_b = _dressed_sigma(strength=1.0e-3, mu=0.3, jmax=1)
    with pytest.raises(ValueError, match="missing two_m_X"):
        ticc.build_FSElectricChannels(atom_partial, diatom_full, two_M=2, lmax=0)
    cutoff_basis = ticc.build_FSElectricChannels(atom_partial, diatom_full, two_M=0, lmax=0, E_Y_cut=1.5 * rotor_b)
    _assert_basis_matches_independent(cutoff_basis, 0, 0, E_Y_cut=1.5 * rotor_b)
    assert cutoff_basis.n_channel > 0
    assert {channel.two_m_Y for channel in cutoff_basis} == {0}
    atom_odd_basis = ticc.build_AtomFSElectricBasis(_odd_parity_p_atom())
    diatom_j2, _ = _dressed_sigma(strength=1.0e-3, mu=0.3, jmax=2)
    for E_X_cut in (0.01, np.inf):
        filtered = ticc.build_FSElectricChannels(atom_odd_basis, diatom_j2, two_M=1, lmax=2, E_X_cut=E_X_cut)
        _assert_basis_matches_independent(filtered, 1, 2, E_X_cut=E_X_cut)
    min_energy = min(float(energy) for block in diatom_j2.blocks for energy in block.relative_energies)
    lowest_only = ticc.build_FSElectricChannels(
        atom_odd_basis,
        diatom_j2,
        two_M=1,
        lmax=2,
        E_Y_cut=min_energy + 1e-12,
    )
    _assert_basis_matches_independent(lowest_only, 1, 2, E_Y_cut=min_energy + 1e-12)
    assert lowest_only.n_channel > 0
    empty = ticc.build_FSElectricChannels(atom_full, diatom_full, two_M=0, lmax=1, E_Y_cut=-np.inf)
    assert empty.n_channel == 0
    assert empty.E_int.shape == (0,)
    with pytest.raises(ValueError, match="two_M must be an integer"):
        ticc.build_FSElectricChannels(atom_full, diatom_full, two_M=0.5, lmax=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lmax must be nonnegative"):
        ticc.build_FSElectricChannels(atom_full, diatom_full, two_M=0, lmax=-1)

    reference_energies = [block.relative_energies.copy() for block in atom_basis.blocks]
    reference_coefficients = [block.coefficients.copy() for block in atom_basis.blocks]
    zero_diatom, _ = _dressed_sigma(strength=0.0, mu=0.3, jmax=2)
    field_diatom, _ = _dressed_sigma(strength=2.0e-3, mu=0.3, jmax=2)
    zero_channels = ticc.build_FSElectricChannels(atom_basis, zero_diatom, two_M=1, lmax=1)
    field_channels = ticc.build_FSElectricChannels(atom_basis, field_diatom, two_M=1, lmax=1)
    assert zero_channels.monomer_X is atom_basis
    assert field_channels.monomer_X is atom_basis
    assert zero_channels.molecule_exchange == 0
    assert field_channels.molecule_exchange == 0
    assert zero_channels.reflection_symmetry == 0
    assert field_channels.reflection_symmetry == 0
    for block, energies, coefficients in zip(atom_basis.blocks, reference_energies, reference_coefficients, strict=True):
        np.testing.assert_array_equal(block.relative_energies, energies)
        np.testing.assert_array_equal(block.coefficients, coefficients)
    assert not np.allclose(zero_channels.E_int, field_channels.E_int)


def _check_bf_projection() -> None:
    """Check orthonormality, unit/BF/SF potentials, fixed-JP kernels, matrix PES, and device parity."""
    atom = ticc.prepare_structureless_atom()
    atom_basis = ticc.build_AtomFSElectricBasis(atom)
    sigma_basis, _ = _dressed_sigma(strength=1.0e-3, mu=0.3, jmax=2)
    channels = ticc.build_FSElectricChannels(atom_basis, sigma_basis, two_M=0, lmax=1)
    transform = ticc.build_electric_transform(atom, sigma_basis.monomer, channels)
    np.testing.assert_allclose(transform.Tt.T @ transform.Tt, np.eye(transform.n_coupled), atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(transform.U.T @ transform.U, np.eye(channels.n_channel), atol=1e-14, rtol=0.0)
    b_matrix = transform.B()
    np.testing.assert_allclose(b_matrix.T @ b_matrix, np.eye(channels.n_channel), atol=1e-14, rtol=0.0)
    assert min(state.two_K for state in transform.bf) == 0
    assert len({label.two_fXY for label in transform.a_labels}) > 1

    scalar_pes = PESWrapper(interaction=_scalar_anisotropic_pes)
    unit_vk = ticc.extract_bf_vk(transform, PESWrapper(interaction=lambda R, c: np.ones(c.shape[1])), [5.0], n_theta=8)
    _, unit_vd = ticc.assemble_potential(transform, unit_vk)
    np.testing.assert_allclose(unit_vd, np.eye(channels.n_channel)[None, :, :], atol=1e-12, rtol=0.0)
    vk = ticc.extract_bf_vk(transform, scalar_pes, [5.0], n_theta=8)
    vc, vd = ticc.assemble_potential(transform, vk)
    np.testing.assert_allclose(vd[0], vd[0].T, atol=1e-14, rtol=0.0)
    direct_sf = _direct_sigma_scalar_sf_matrix(channels, sigma_basis, sigma_basis.monomer, _scalar_anisotropic_pes)
    np.testing.assert_allclose(vd[0], direct_sf, atol=1e-11, rtol=0.0)
    jxy_couplings = [
        abs(vc[0, i, j])
        for i, left in enumerate(transform.coupled)
        for j, right in enumerate(transform.coupled)
        if i != j and left.a.two_fXY != right.a.two_fXY
    ]
    assert max(jxy_couplings) > 1.0e-5

    scalar_system = ticc.build_ScattSystem(atom, sigma_basis, two_M=0, lmax=1, potential=scalar_pes, reduced_mass=2000.0)
    scalar_hamiltonian = build_atom_diatom_fs_hamiltonian(scalar_system, n_theta=8)
    assert scalar_hamiltonian.interaction_itemsize == 8
    assert scalar_hamiltonian.V(5.0).dtype == np.float64
    _assert_hamiltonian_device_matches(scalar_hamiltonian, np.array([4.5, 5.0]))

    # Half-integer K with nonzero atom orbital/spin and a spin-resolved matrix PES.
    odd_atom = _odd_parity_p_atom()
    odd_atom_basis = ticc.build_AtomFSElectricBasis(odd_atom)
    sigma_small, _ = _dressed_sigma(strength=1.0e-3, mu=0.25, jmax=1)
    half_channels = ticc.build_FSElectricChannels(odd_atom_basis, sigma_small, two_M=1, lmax=1)
    half_transform = ticc.build_electric_transform(odd_atom, sigma_small.monomer, half_channels)
    assert all(state.two_K % 2 == 1 for state in half_transform.bf)
    assert len({label.two_fXY for label in half_transform.a_labels}) > 1
    np.testing.assert_allclose(half_transform.B().T @ half_transform.B(), np.eye(half_channels.n_channel), atol=1e-13, rtol=0.0)
    unit_pes, _, _ = _matrix_pes(odd_atom, sigma_small.monomer, unit=True)
    unit_matrix_vk = ticc.extract_bf_vk(half_transform, unit_pes, [5.0], n_theta=8)
    unit_matrix_vd = ticc.assemble_dressed_potential(half_transform, unit_matrix_vk)
    np.testing.assert_allclose(unit_matrix_vd[0], np.eye(half_channels.n_channel), atol=1e-12, rtol=0.0)
    matrix_pes, _, _ = _matrix_pes(odd_atom, sigma_small.monomer)
    matrix_vk = ticc.extract_bf_vk(half_transform, matrix_pes, [5.0], n_theta=8)
    _, matrix_vd = ticc.assemble_potential(half_transform, matrix_vk)
    np.testing.assert_allclose(matrix_vd[0], matrix_vd[0].conj().T, atol=1e-13, rtol=0.0)
    assert np.max(np.abs(matrix_vd[0] - np.diag(np.diag(matrix_vd[0])))) > 1e-7
    matrix_system = ticc.build_ScattSystem(odd_atom, sigma_small, two_M=1, lmax=1, potential=matrix_pes, reduced_mass=2000.0)
    matrix_hamiltonian = build_atom_diatom_fs_hamiltonian(matrix_system, n_theta=8)
    _assert_hamiltonian_device_matches(matrix_hamiltonian, np.array([4.5, 5.0]))

    # Lambda-doublet 2Pi + 2P matrix PES: unit operator, Hermiticity, and zero-field fixed-(J,P) kernel.
    pi_monomer = _pi_monomer()
    pi_zero = ticc.build_DiatomFSElectricBasis(pi_monomer, None, electric_strength=0.0)
    pi_zero_channels = ticc.build_FSElectricChannels(odd_atom_basis, pi_zero, two_M=0, lmax=0)
    pi_transform = ticc.build_electric_transform(odd_atom, pi_monomer, pi_zero_channels)
    pi_pes, _, _ = _matrix_pes(odd_atom, pi_monomer)
    pi_unit, _, _ = _matrix_pes(odd_atom, pi_monomer, unit=True)
    pi_unit_vk = ticc.extract_bf_vk(pi_transform, pi_unit, [5.0], n_theta=8)
    np.testing.assert_allclose(
        ticc.assemble_dressed_potential(pi_transform, pi_unit_vk)[0],
        np.eye(pi_zero_channels.n_channel),
        atol=1e-12,
        rtol=0.0,
    )
    pi_vk = ticc.extract_bf_vk(pi_transform, pi_pes, [5.0], n_theta=8)
    _, pi_vd = ticc.assemble_potential(pi_transform, pi_vk)
    np.testing.assert_allclose(pi_vd[0], pi_vd[0].conj().T, atol=1e-13, rtol=0.0)
    cos_t, w_t = gauss_legendre_dvr(-1.0, 1.0, 8)
    quadrature = AngularQuadrature(theta_Y=np.arccos(cos_t), theta_weights_Y=w_t)
    assert len({label.two_fXY for label in pi_transform.a_labels}) > 1
    assert _fixed_jp_block_differences(pi_transform, pi_pes, quadrature) < 1e-12


def test_atom_diatom_fs_electric_grid_system_and_ptg_validation(tmp_path: Path) -> None:
    """Check system validation, 2D grid preparation/sharing, .ptg roundtrip, and grid rejection."""
    _check_bf_projection()
    atom = ticc.prepare_structureless_atom()
    sigma_monomer, _ = _sigma_monomer(jmax=1)
    sigma_basis = ticc.build_DiatomFSElectricBasis(sigma_monomer, _response(mu=0.3), electric_strength=1.0e-3)
    scalar_pes = PESWrapper(interaction=_scalar_anisotropic_pes)
    system = ticc.build_ScattSystem(atom, sigma_basis, two_M=0, lmax=1, potential=scalar_pes, reduced_mass=2000.0)
    assert system.scattering_type is ticc.ScatteringType.ATOM_DIATOM_ELECTRIC
    assert isinstance(system.basis, ticc.FSElectricChannelBasis)
    assert system.basis.is_atom_diatom
    # Verify require_electric_system catches mismatched AtomFSElectricBasis objects.
    shifted_atom_basis = ticc.build_AtomFSElectricBasis(atom, energy_zero=1.0)
    mismatched_system = replace(system, monomer_X=shifted_atom_basis)
    with pytest.raises(ValueError, match="AtomFSElectricBasis"):
        build_atom_diatom_fs_hamiltonian(mismatched_system, n_theta=6)

    with pytest.raises(ValueError, match="two_M and lmax"):
        ticc.build_ScattSystem(atom, sigma_basis, lmax=1, potential=scalar_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="two_M and lmax"):
        ticc.build_ScattSystem(atom, sigma_basis, two_M=0, potential=scalar_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="not M"):
        ticc.build_ScattSystem(atom, sigma_basis, two_M=0, lmax=1, M=0, potential=scalar_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="Jtot"):
        ticc.build_ScattSystem(atom, sigma_basis, two_M=0, lmax=1, Jtot=0, potential=scalar_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="exact CC"):
        ticc.build_ScattSystem(atom, sigma_basis, two_M=0, lmax=1, approx=ticc.Approx.CS, potential=scalar_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="molecule_exchange"):
        ticc.build_ScattSystem(atom, sigma_basis, two_M=0, lmax=1, molecule_exchange=1, potential=scalar_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="K_cut"):
        ticc.build_ScattSystem(
            atom,
            sigma_basis,
            two_M=0,
            lmax=1,
            channel=ticc.ChannelSpec(K_cut=0),
            potential=scalar_pes,
            reduced_mass=2000.0,
        )
    with pytest.raises(ValueError, match="two_M=0"):
        ticc.build_ScattSystem(atom, sigma_basis, two_M=2, lmax=1, reflection_symmetry=1, potential=scalar_pes, reduced_mass=2000.0)

    grid = ticc.prepare_potential(system, (4.0, 6.0), (0.5,), n_theta=6)
    assert grid.scattering_type is ticc.ScatteringType.ATOM_DIATOM_ELECTRIC
    assert [name for name, _ in grid.coordinates] == ["r_Y", "cos_theta_Y"]
    assert [name for name, _ in grid.weights] == ["theta_Y"]
    np.testing.assert_allclose(grid.coordinate("r_Y"), sigma_monomer.vib.grids, atol=1e-15, rtol=0.0)
    assert grid.coordinate("cos_theta_Y").shape == (6,)
    assert grid.weight("theta_Y").shape == (6,)
    assert np.isclose(float(np.sum(grid.weight("theta_Y"))), 2.0, atol=1e-12)
    assert isinstance(grid.values, np.ndarray | ArchivedArray)
    assert grid.values.shape == (5, 1, 6)
    hamiltonian_grid = build_atom_diatom_fs_hamiltonian(system, potential_grid=grid)
    hamiltonian_fresh = build_atom_diatom_fs_hamiltonian(system, n_theta=6)
    points = np.array([4.5, 5.0, 5.5])
    np.testing.assert_allclose(hamiltonian_grid.V(points), hamiltonian_fresh.V(points), atol=1e-13, rtol=0.0)
    _assert_hamiltonian_device_matches(hamiltonian_grid, points)
    archived = grid.save(tmp_path / "atom_diatom_fs.ptg", radial_chunk=2)
    with pytest.raises(ValueError, match="quadrature"):
        ticc.prepare_potential(system, (4.,6.), (.5,), n_theta=12, storage=tmp_path / "atom_diatom_fs.ptg")
    loaded = ticc.load_potential_grid(tmp_path / "atom_diatom_fs.ptg")
    np.testing.assert_allclose(
        build_atom_diatom_fs_hamiltonian(system, potential_grid=loaded).V(points), hamiltonian_grid.V(points), atol=1e-13, rtol=0.0
    )
    streamed = ticc.prepare_potential(system, (4.0, 6.0), (0.5,), n_theta=6, storage=tmp_path / "streamed.ptg", overwrite=True)
    np.testing.assert_allclose(np.asarray(streamed.take(points)), np.asarray(grid.take(points)), atol=0.0, rtol=0.0)
    assert isinstance(archived.values, ArchivedArray)

    # Field-free SPIN_RESOLVED .ptg is accepted by the electric A+BC_electric driver, and vice versa.
    spin_system = ticc.build_ScattSystem(atom, sigma_monomer, two_J=2, system_parity=-1, potential=scalar_pes, reduced_mass=2000.0)
    assert spin_system.n_channel > 0
    spin_grid = ticc.prepare_potential(spin_system, (4.0, 6.0), (0.5,), n_theta=6)
    assert spin_grid.scattering_type is ticc.ScatteringType.SPIN_RESOLVED
    np.testing.assert_allclose(
        build_atom_diatom_fs_hamiltonian(system, potential_grid=spin_grid).V(points), hamiltonian_grid.V(points), atol=1e-13, rtol=0.0
    )
    np.testing.assert_allclose(
        build_spin_resolved_hamiltonian(spin_system, potential_grid=grid).V(points),
        build_spin_resolved_hamiltonian(spin_system, potential_grid=spin_grid).V(points),
        atol=1e-13,
        rtol=0.0,
    )
    with pytest.raises(TypeError, match="AB\\+CD_electric"):
        build_spin_resolved_hamiltonian(spin_system, potential_grid=replace(grid, scattering_type=ticc.ScatteringType.DIATOM_DIATOM_ELECTRIC))
    with pytest.raises(TypeError, match="A\\+BC_electric requires"):
        build_atom_diatom_fs_hamiltonian(system, potential_grid=replace(grid, scattering_type=ticc.ScatteringType.ATOM_DIATOM))
    with pytest.raises(TypeError, match="AB\\+CD_electric"):
        build_atom_diatom_fs_hamiltonian(system, potential_grid=replace(grid, scattering_type=ticc.ScatteringType.DIATOM_DIATOM_ELECTRIC))
    with pytest.raises(ValueError, match="coordinates"):
        build_atom_diatom_fs_hamiltonian(
            system,
            potential_grid=replace(
                grid,
                scattering_type=ticc.ScatteringType.SPIN_RESOLVED,
                coordinates=grid.coordinates + (("phi", np.zeros(2)),),
            ),
        )

    # Radial segmentation, PODVR nodes, angular weights, and electronic-axis spin blocks are validated.
    with pytest.raises(ValueError, match="radial"):
        build_atom_diatom_fs_hamiltonian(system, potential_grid=replace(grid, radial_points=grid.radial_points + 1.0e-3))
    with pytest.raises(ValueError, match="radial"):
        build_atom_diatom_fs_hamiltonian(system, potential_grid=replace(grid, half_steps=(0.4,)))
    bad_r_coords = tuple((name, values + 1.0e-3 if name == "r_Y" else values) for name, values in grid.coordinates)
    with pytest.raises(ValueError, match="r_Y"):
        build_atom_diatom_fs_hamiltonian(system, potential_grid=replace(grid, coordinates=bad_r_coords))
    bad_weights = (("theta_Y", np.ones_like(grid.weight("theta_Y"))),)
    with pytest.raises(ValueError, match="theta_Y"):
        build_atom_diatom_fs_hamiltonian(system, potential_grid=replace(grid, weights=bad_weights))

    # Matrix PES grid stores spin-block axes and rejects reversed electronic-axis order.
    odd_atom = _odd_parity_p_atom()
    odd_atom_basis = ticc.build_AtomFSElectricBasis(odd_atom)
    sigma_small = ticc.build_DiatomFSElectricBasis(_sigma_monomer(jmax=1)[0], _response(mu=0.25), electric_strength=1.0e-3)
    matrix_pes, spins, orbitals = _matrix_pes(odd_atom, sigma_small.monomer)
    matrix_system = ticc.build_ScattSystem(odd_atom_basis, sigma_small, two_M=1, lmax=1, potential=matrix_pes, reduced_mass=2000.0)
    matrix_grid = ticc.prepare_potential(matrix_system, (4.0, 6.0), (0.5,), n_theta=6)
    assert [name for name, _ in matrix_grid.coordinates] == ["r_Y", "cos_theta_Y", "two_total_spins", "orbital_two_a_X", "orbital_two_a_Y"]
    assert isinstance(matrix_grid.values, np.ndarray | ArchivedArray)
    assert matrix_grid.values.shape == (5, 1, 6, len(spins), len(orbitals), len(orbitals))
    matrix_hamiltonian = build_atom_diatom_fs_hamiltonian(matrix_system, potential_grid=matrix_grid)
    np.testing.assert_allclose(
        matrix_hamiltonian.V(points), build_atom_diatom_fs_hamiltonian(matrix_system, n_theta=6).V(points), atol=1e-13, rtol=0.0
    )
    reversed_pes = SpinResolvedPES(matrix_pes.interaction, spins, tuple(reversed(orbitals)))
    reversed_system = ticc.build_ScattSystem(odd_atom_basis, sigma_small, two_M=1, lmax=1, potential=reversed_pes, reduced_mass=2000.0)
    with pytest.raises(ValueError, match="electronic-axis"):
        build_atom_diatom_fs_hamiltonian(reversed_system, potential_grid=matrix_grid)
    with pytest.raises(ValueError, match="coordinates"):
        build_atom_diatom_fs_hamiltonian(system, potential_grid=matrix_grid)

    # Signed-Lambda (A', A'') PES promotion exercises spin-identity real matrix PES fast paths (CPU + GPU).
    pi_monomer = _pi_monomer()
    pi_basis = ticc.build_DiatomFSElectricBasis(pi_monomer, _response(mu=0.2), electric_strength=1.0e-3)

    def lambda_interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        cos_theta = np.cos(coordinates[1])
        values = 1.0e-3 * (1.0 + 0.2 * cos_theta)
        return np.stack((values, 0.1 * values * (1.0 - cos_theta**2)), axis=-1)

    lambda_pes = LambdaPES(interaction=lambda_interaction)
    lambda_system = ticc.build_ScattSystem(
        atom,
        pi_basis,
        two_M=1,
        lmax=1,
        potential=lambda_pes,
        reduced_mass=2000.0,
    )
    lambda_grid = ticc.prepare_potential(lambda_system, (4.0, 6.0), (0.5,), n_theta=6)
    assert [name for name, _ in lambda_grid.coordinates] == ["r_Y", "cos_theta_Y", "two_total_spins", "orbital_two_a_X", "orbital_two_a_Y"]
    assert lambda_grid.values.dtype == np.float64
    lambda_hamiltonian = build_atom_diatom_fs_hamiltonian(lambda_system, potential_grid=lambda_grid)
    assert lambda_hamiltonian.interaction_itemsize == 8
    lambda_values = lambda_hamiltonian.V(points)
    assert lambda_values.shape == (3, lambda_system.n_channel, lambda_system.n_channel)
    assert lambda_values.dtype == np.float64
    np.testing.assert_allclose(lambda_values[0], lambda_values[0].T, atol=1e-14, rtol=0.0)
    assert np.max(np.abs(lambda_values[0] - np.diag(np.diag(lambda_values[0])))) > 1e-6
    _assert_hamiltonian_device_matches(lambda_hamiltonian, points)
    # Tight workspace budget forces chunking on both CPU and device paths.
    full = tuple(range(lambda_system.n_channel))
    (chunked_cpu,) = lambda_hamiltonian.V_blocks(points, (full,), workspace_bytes=128)
    np.testing.assert_allclose(chunked_cpu, lambda_values, atol=1e-13, rtol=0.0)
    # Verify exact fixed-(J, P) block agreement on promoted A'/A'' LambdaPES.
    promoted_lambda = as_spin_resolved_pes(lambda_pes, atom, pi_monomer)
    cos_t, w_t = gauss_legendre_dvr(-1.0, 1.0, 6)
    lambda_quad = AngularQuadrature(theta_Y=np.arccos(cos_t), theta_weights_Y=w_t)
    assert isinstance(lambda_system.basis, ticc.FSElectricChannelBasis)
    lambda_transform = ticc.build_electric_transform(atom, pi_monomer, lambda_system.basis)
    assert _fixed_jp_block_differences(lambda_transform, promoted_lambda, lambda_quad) < 1e-12
    for value in lambda_values:
        np.testing.assert_allclose(value, value.conj().T, atol=1e-13, rtol=0.0)
    assert np.max(np.abs(lambda_values[0] - np.diag(np.diag(lambda_values[0])))) > 1e-6
