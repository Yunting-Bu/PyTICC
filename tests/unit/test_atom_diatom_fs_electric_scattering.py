"""Stage 3 acceptance tests for fixed-M field-dressed 1+2 propagation, matching, and reports."""

from __future__ import annotations

import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.match.smatrix import get_Smat
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES, allowed_total_spins, orbital_product_states
from pyticc.propagation.logd import initialize_logD_inelastic
from pyticc.scattering.energy_transfer.electric_bf import build_hamiltonian
from pyticc.spin import FSConstants, build_diatom_fs_basis, build_spin_monomer
from tests.unit.test_atom_diatom_fs_electric_channel import _direct_sigma_scalar_sf_matrix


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


def _sigma_monomer(jmax: int = 2, r0: float = 2.0, mass: float = 1000.0) -> ticc.Monomer:
    vib = VibPODVR(np.array([r0]), np.array([0.0]), np.ones((1, 1)))
    rotor = FSConstants(B=1.0 / (2.0 * mass * r0**2))
    return build_spin_monomer(build_diatom_fs_basis(vib, tuple(2 * j for j in range(jmax + 1)), 0, 0, rotor))


def _pi_monomer(two_js: tuple[int, ...] = (1, 3), r0: float = 2.0, mass: float = 1000.0) -> ticc.Monomer:
    vib = VibPODVR(np.array([r0]), np.array([0.0]), np.ones((1, 1)))
    constants = FSConstants(A=0.008, B=1.0 / (2.0 * mass * r0**2), gamma=0.0004, P=0.0002, Q=0.0001)
    return build_spin_monomer(build_diatom_fs_basis(vib, two_js, 2, 1, constants))


def _odd_p_atom() -> ticc.Monomer:
    return ticc.prepare_atom(1, 0.5, -1, (0.5, 1.5), (0.0, 4.0e-4), unit="au", energy_zero=0.0)


def _scalar_anisotropic_envelope(R: float | np.ndarray, coords: np.ndarray, *, center: float = 5.0, width: float = 1.2) -> np.ndarray:
    cos_t = np.cos(coords[1])
    env = 2.0e-4 * np.exp(-(((np.asarray(R, dtype=np.float64) - center) / width) ** 2))
    return env * (1.0 + 0.5 * cos_t + 0.25 * (3.0 * cos_t**2 - 1.0))


def _lambda_anisotropic_pes(*, attractive: bool = False) -> LambdaPES:
    def interaction(R: float, coords: np.ndarray) -> np.ndarray:
        cos_t = np.cos(coords[1])
        if attractive:
            env = -8.0e-4 * np.exp(-(((R - 4.0) / 1.4) ** 2)) - 2.0e-2 / R**6
            v_sum = env * (1.0 + 0.25 * cos_t)
            v_dif = 0.2 * abs(env) * (1.0 - cos_t**2)
        else:
            env = 8.0e-4 * np.exp(-(((R - 4.0) / 0.45) ** 2))
            v_sum = env * (1.0 + 0.35 * cos_t + 0.2 * (3.0 * cos_t**2 - 1.0))
            v_dif = 0.25 * env * (1.0 - cos_t**2)
        return np.stack((v_sum, v_dif), axis=-1)

    return LambdaPES(interaction=interaction)


def _complex_atom_diatom_pes(
    atom: ticc.Monomer,
    diatom: ticc.Monomer,
    *,
    attractive: bool = False,
) -> SpinResolvedPES:
    spins = allowed_total_spins(atom.S, diatom.S)
    orbitals = orbital_product_states(atom, diatom)
    n_orb = len(orbitals)

    def interaction(R: float, coords: np.ndarray) -> np.ndarray:
        theta = coords[1]
        n_grid = coords.shape[1]
        if attractive:
            env = -6.0e-4 * np.exp(-(((R - 4.0) / 1.3) ** 2)) - 1.5e-2 / R**6
            off_scale = 2.0e-4 * np.exp(-(((R - 4.5) / 1.2) ** 2))
        else:
            env = 8.0e-4 * np.exp(-(((R - 4.0) / 0.45) ** 2))
            off_scale = 2.0e-4 * np.exp(-(((R - 4.0) / 0.45) ** 2))
        out = np.zeros((n_grid, len(spins), n_orb, n_orb), dtype=np.complex128)
        for s_idx in range(len(spins)):
            scale = 1.0 + 0.15 * s_idx
            for i in range(n_orb):
                out[:, s_idx, i, i] = scale * env * (1.0 + 0.2 * np.cos(theta) + 0.1 * np.cos(2.0 * theta))
            for i in range(n_orb):
                for j in range(i + 1, n_orb):
                    val = scale * off_scale * (0.6 * np.sin(theta) + 0.4j * np.sin(2.0 * theta))
                    out[:, s_idx, i, j] = val
                    out[:, s_idx, j, i] = val.conj()
        return out

    return SpinResolvedPES(interaction=interaction, total_spins=spins, orbital_states=orbitals)


def _assert_zero_field_jp_blocks_match(
    atom: ticc.Monomer,
    diatom: ticc.Monomer,
    pes: PESWrapper | LambdaPES | SpinResolvedPES,
    *,
    two_M: int,
    lmax: int,
    target_two_J: int,
    energies: np.ndarray,
    reduced_mass: float = 2000.0,
    n_theta: int = 8,
    boundaries: tuple[float, float] = (4.0, 8.5),
    half_step: float = 0.01,
) -> None:
    """Verify zero-field S^(M) decouples across (J, P) and matches field-free spin_resolved BF."""
    dressed_zero = ticc.prepare_electric(diatom, None, strength=0.0)
    sys_ele = ticc.build_system(atom, dressed_zero, M=two_M / 2, lmax=lmax, potential=pes, reduced_mass=reduced_mass)
    assert isinstance(sys_ele.basis, ticc.ElectricChannelBasis)
    grid_ele = ticc.prepare_potential(sys_ele, boundaries, (half_step,), n_theta=n_theta)
    res_ele = ticc.solve(sys_ele, energies, grid_ele, ticc.Propagation(device="cpu", boundary="adiabatic"))
    assert isinstance(res_ele, ticc.ScatteringResult)

    # Check unitarity on every open block.
    for smat in res_ele.Smat:
        np.testing.assert_allclose(smat.conj().T @ smat, np.eye(smat.shape[0]), atol=1e-11, rtol=0.0)

    transform = ticc.build_electric_transform(atom, diatom, sys_ele.basis)
    U = transform.U
    Tt = transform.Tt
    jp_labels = [(state.two_J, state.parity) for state in transform.coupled]
    coupled_thresholds = np.asarray(
        [
            float(atom.blocks[s.a.beta_X.block].energies[s.a.beta_X.tau] - atom.energy_zero)
            + float(diatom.blocks[s.a.beta_Y.block].energies[s.a.beta_Y.tau] - diatom.energy_zero)
            for s in transform.coupled
        ],
        dtype=np.float64,
    )

    ham_ele = build_hamiltonian(sys_ele, potential_grid=grid_ele)
    W_start_coupled = U @ ham_ele.W(boundaries[0], float(energies[-1])) @ U.conj().T
    for i, jp_i in enumerate(jp_labels):
        for j, jp_j in enumerate(jp_labels):
            if jp_i != jp_j:
                assert abs(W_start_coupled[i, j]) < 1e-13

    for parity in (1, -1):
        idx_jp_all = [i for i, jp in enumerate(jp_labels) if jp == (target_two_J, parity)]
        sys_bf = ticc.build_system(atom, diatom, Jtot=target_two_J / 2, system_parity=parity, potential=pes, reduced_mass=reduced_mass)
        assert isinstance(sys_bf.basis, ticc.SpinChannelBasis)
        if sys_bf.n_channel == 0:
            assert idx_jp_all == []
            continue
        res_bf = ticc.solve(sys_bf, energies, grid_ele, ticc.Propagation(device="cpu", boundary="adiabatic"))
        assert isinstance(res_bf, ticc.ScatteringResult)
        bf_indices = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_fXY, c.two_K): i for i, c in enumerate(sys_bf.basis)}
        bf_rows = [i for i, row in enumerate(transform.bf) if (row.two_J, row.parity) == (target_two_J, parity)]
        row_order = [
            bf_indices[(row.a.beta_X.block, row.a.beta_X.tau, row.a.beta_Y.block, row.a.beta_Y.tau, row.a.two_fXY, row.two_K)]
            for row in (transform.bf[i] for i in bf_rows)
        ]
        to_coupled_full = Tt[np.ix_(bf_rows, idx_jp_all)].T @ res_bf.asymptotic_transform[row_order]

        for e_idx, energy in enumerate(energies):
            open_ele = res_ele.open_channel_indices[e_idx]
            open_coupled = np.flatnonzero(coupled_thresholds < energy)
            U_open = U[np.ix_(open_coupled, open_ele)]
            np.testing.assert_allclose(U_open.conj().T @ U_open, np.eye(open_ele.size), atol=1e-13, rtol=0.0)
            S_coupled = U_open @ res_ele.Smat[e_idx] @ U_open.conj().T

            # Inter-(J, P) coupling vanishes in the coupled SF basis.
            open_jp = [jp_labels[int(i)] for i in open_coupled]
            for i, jp_i in enumerate(open_jp):
                for j, jp_j in enumerate(open_jp):
                    if jp_i != jp_j:
                        assert abs(S_coupled[i, j]) < 1e-8

            local_jp = [i for i, jp in enumerate(open_jp) if jp == (target_two_J, parity)]
            S_ele_jp = S_coupled[np.ix_(local_jp, local_jp)]
            S_bf = res_bf.Smat[e_idx]
            assert S_ele_jp.shape == S_bf.shape

            open_bf = res_bf.open_channel_indices[e_idx]
            local_in_jp = [idx_jp_all.index(int(open_coupled[i])) for i in local_jp]
            to_coupled_open = to_coupled_full[np.ix_(local_in_jp, open_bf)]
            np.testing.assert_allclose(S_ele_jp, to_coupled_open @ S_bf @ to_coupled_open.T, atol=1e-8, rtol=0.0)


def _check_free_scattering_and_reports() -> None:
    """Check analytical free-scattering phases, multi-energy outputs, and atom-diatom report filters."""
    atom = _odd_p_atom()
    sigma = _sigma_monomer(jmax=2)
    dressed = ticc.prepare_electric(sigma, _response(mu=0.3), strength=1.0e-3)
    zero_pes = PESWrapper(interaction=lambda R, coords: np.zeros(coords.shape[1]))
    reduced_mass = 2000.0
    system = ticc.build_system(atom, dressed, M=0.5, lmax=1, potential=zero_pes, reduced_mass=reduced_mass)
    assert isinstance(system.basis, ticc.ElectricChannelBasis)
    R_start, R_end = 4.0, 9.0
    pgrid = ticc.prepare_potential(system, (R_start, R_end), (0.02,), n_theta=6)

    thresholds = np.unique(np.round(system.basis.E_int, 14))
    assert thresholds.size >= 3
    energies = np.array([0.5 * (thresholds[0] + thresholds[1]), float(thresholds[-1] + 2.0e-3)])
    result = ticc.solve(system, energies, pgrid, ticc.Propagation(device="cpu"))
    assert isinstance(result, ticc.ScatteringResult)
    assert result.basis.electric_strength == pytest.approx(1.0e-3)
    assert result.basis.two_M == 1 and result.basis.M == pytest.approx(0.5)
    assert result.basis.energy_zero == pytest.approx(atom.energy_zero + dressed.energy_zero)

    for e_idx, energy in enumerate(energies):
        expected_open = np.flatnonzero(system.basis.E_int < energy)
        np.testing.assert_array_equal(result.open_channel_indices[e_idx], expected_open)
        assert result.Smat[e_idx].dtype == np.complex128
        assert result.Smat[e_idx].shape == (expected_open.size, expected_open.size)

    # Exact analytical free-scattering S matrix from inner boundary condition at R_start.
    L = np.asarray([ch.l for ch in system.basis], dtype=np.float64)
    W_initial = np.zeros((energies.size, system.basis.n_channel, system.basis.n_channel), dtype=np.float64)
    diag = np.arange(system.basis.n_channel)
    for e_idx, energy in enumerate(energies):
        W_initial[e_idx, diag, diag] = L * (L + 1.0) / R_start**2 + 2.0 * reduced_mass * (system.basis.E_int - energy)
    Y_start = np.asarray(initialize_logD_inelastic(W_initial))
    S_analytical = get_Smat(Y_start, R_start, energies, reduced_mass, system.basis.E_int, L)
    for e_idx in range(energies.size):
        open_L = L[result.open_channel_indices[e_idx]]
        s_wave = np.flatnonzero(open_L == 0.0)
        np.testing.assert_allclose(result.Smat[e_idx][np.ix_(s_wave, s_wave)], S_analytical[e_idx][np.ix_(s_wave, s_wave)], atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(result.Smat[e_idx], S_analytical[e_idx], atol=1e-9, rtol=0.0)

    # Report formatting and new channel-label filter validation.
    ch_table = ticc.report.channels(result.basis)
    assert "electric_strength=1.000000e-03 a.u." in ch_table
    assert "M=0.5" in ch_table and "energy_zero=" in ch_table
    assert "j_X" in ch_table and "alpha_Y" in ch_table and "alpha_X" not in ch_table

    full_s = ticc.report.smatrix(result, energy_indices=0)
    assert "j_X" in full_s and "j_X'" in full_s and "alpha_Y" in full_s
    filtered_s = ticc.report.smatrix(result, energy_indices=1, j_X=0.5, m_X=0.5, alpha_Y=0, l=0, j_X_prime=1.5, l_prime=1)
    assert "Etot/cm-1" in filtered_s and len(filtered_s.splitlines()) > 3
    with pytest.raises(ValueError, match="initial electric-field selection"):
        ticc.report.smatrix(result, j_X=4.5)
    with pytest.raises(ValueError, match="final electric-field selection"):
        ticc.report.smatrix(result, l_prime=99)
    with pytest.raises(ValueError, match="Filters v do not apply to A\\+BC_electric"):
        ticc.report.smatrix(result, v=0)
    with pytest.raises(ValueError, match="Filters block_index do not apply to A\\+BC_electric"):
        ticc.report.smatrix(result, block_index=0)

    # Atom-only two_j_X filter is rejected on AB+CD_electric.
    sys_22 = ticc.build_system(dressed, dressed, M=0, lmax=0, potential=zero_pes, reduced_mass=reduced_mass)
    grid_22 = ticc.prepare_potential(sys_22, (4.0, 5.0), (0.5,), n_theta_X=4, n_theta_Y=4, n_phi=4)
    res_22 = ticc.solve(sys_22, np.array([2.0e-3]), grid_22, ticc.Propagation(device="cpu"))
    assert isinstance(res_22, ticc.ScatteringResult)
    with pytest.raises(ValueError, match="Filters j_X do not apply to AB\\+CD_electric"):
        ticc.report.smatrix(res_22, j_X=0)


def _check_zero_field_matches_spin_resolved_bf() -> None:
    """Zero-field S^(M) matches spin_resolved BF for 1S+1Sigma, 1S+2Pi (LambdaPES), and 2P+1Sigma (complex)."""
    atom_s = ticc.prepare_atom()
    sigma = _sigma_monomer(jmax=2)
    scalar_pes = PESWrapper(interaction=lambda R, c: 8.0e-4 * np.exp(-(((R - 4.0) / 0.4) ** 2)) * (1.0 + 0.4 * np.cos(c[1]) + 0.2 * np.cos(2 * c[1])))

    # 1. Integer M=0: 1S + 1Sigma, complete J=0, P=+/-1 blocks with shared .ptg and on-the-fly parity.
    dressed_zero = ticc.prepare_electric(sigma, None, strength=0.0)
    sys_ele = ticc.build_system(atom_s, dressed_zero, M=0, lmax=2, potential=scalar_pes, reduced_mass=2000.0)
    assert isinstance(sys_ele.basis, ticc.ElectricChannelBasis)
    E_sigma = np.array([float(np.max(sys_ele.basis.E_int) + 2.0e-4)])
    sys_sr = ticc.build_system(atom_s, sigma, Jtot=0, system_parity=1, potential=scalar_pes, reduced_mass=2000.0)
    grid_sr = ticc.prepare_potential(sys_sr, (4.0, 8.0), (0.01,), n_theta=8)
    grid_ele = ticc.prepare_potential(sys_ele, (4.0, 8.0), (0.01,), n_theta=8)
    res_own = ticc.solve(sys_ele, E_sigma, grid_ele, ticc.Propagation(device="cpu"))
    res_shared = ticc.solve(sys_ele, E_sigma, grid_sr, ticc.Propagation(device="cpu"))
    res_otf = ticc.solve(build_hamiltonian(sys_ele, n_theta=8, potential_grid=None), E_sigma, grid_ele.sectors, ticc.Propagation(device="cpu"))
    assert isinstance(res_own, ticc.ScatteringResult) and isinstance(res_shared, ticc.ScatteringResult) and isinstance(res_otf, ticc.ScatteringResult)
    np.testing.assert_allclose(res_shared.Smat[0], res_own.Smat[0], atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(res_otf.Smat[0], res_own.Smat[0], atol=1e-14, rtol=0.0)
    _assert_zero_field_jp_blocks_match(atom_s, sigma, scalar_pes, two_M=0, lmax=2, target_two_J=0, energies=E_sigma)

    # Nuclear spins on both partners, with a nonzero diatom spin-rotation coupling.
    nucleus = ticc.NuclearSpinSpec
    atom_hfs = build_spin_monomer(atom_s.fs, nuclear=nucleus((0.5,)))
    diatom_hfs = build_spin_monomer(
        _sigma_monomer(1).fs, nuclear=nucleus((0, 0.5)), hfs_constants=ticc.HFSConstants.from_unit("MHz", spin_rotation=(0, 50))
    )
    _assert_zero_field_jp_blocks_match(atom_hfs, diatom_hfs, scalar_pes, two_M=0, lmax=2, target_two_J=0, energies=E_sigma)
    dressed = ticc.prepare_electric(diatom_hfs, _response(), strength=1e-4)
    system = ticc.build_system(atom_hfs, dressed, M=0, lmax=1, potential=scalar_pes, reduced_mass=2000.0)
    grid = ticc.prepare_potential(system, (4.0, 8.0), (0.05,), n_theta=8)
    prop = ticc.Propagation(device="cpu")
    reference = ticc.solve(system, E_sigma, grid, prop)
    assert "alpha_X" in ticc.report.channels(system.basis)
    assert "alpha_X" in ticc.report.smatrix(reference)
    with pytest.raises(ValueError):
        ticc.report.smatrix(reference, j_X=0)
    scan = ticc.scan_electric(
        atom_hfs,
        diatom_hfs,
        None,
        _response(),
        [0.0, 1e-4],
        E_sigma,
        M=0,
        lmax=1,
        potential=scalar_pes,
        reduced_mass=2000.0,
        boundaries=(4.0, 8.0),
        half_steps=(0.05,),
        potential_grid=grid,
        propagation=prop,
    )
    np.testing.assert_allclose(scan[1].result.Smat[0], reference.Smat[0], atol=1e-11, rtol=0)

    # 2. Half-integer M=1/2: 1S + 2Pi with A'/A'' LambdaPES, both partially open (closed channels!) and all-open.
    pi = _pi_monomer(two_js=(1, 3))
    pi_thresholds = sorted({float(energy - pi.energy_zero) for block in pi.blocks for energy in block.energies})
    E_pi = np.array([0.5 * (pi_thresholds[1] + pi_thresholds[2]), pi_thresholds[-1] + 5.0e-4])
    _assert_zero_field_jp_blocks_match(
        atom_s,
        pi,
        _lambda_anisotropic_pes(attractive=False),
        two_M=1,
        lmax=2,
        target_two_J=1,
        energies=E_pi,
    )

    # 3. Open-shell 2P atom + 1Sigma diatom with genuine complex Hermitian matrix PES, M=1/2, J=1/2, P=+/-1.
    atom_p = _odd_p_atom()
    sigma_j1 = _sigma_monomer(jmax=1)
    complex_pes = _complex_atom_diatom_pes(atom_p, sigma_j1, attractive=False)
    E_p = np.array([2.0e-3])
    _assert_zero_field_jp_blocks_match(atom_p, sigma_j1, complex_pes, two_M=1, lmax=3, target_two_J=1, energies=E_p)


def _check_finite_field_benchmark_and_symmetries() -> None:
    """Match finite-field S^(M) against 4D direct SF, verify M=0 reflection blocking, and +/-M mapping."""
    atom_s = ticc.prepare_atom()
    sigma = _sigma_monomer(jmax=2)
    dressed = ticc.prepare_electric(sigma, _response(mu=0.35), strength=1.5e-3)
    reduced_mass = 2000.0
    pes = PESWrapper(interaction=_scalar_anisotropic_envelope)

    center = ticc.build_system(atom_s, dressed, M=0, lmax=1, potential=pes, reduced_mass=reduced_mass)
    assert isinstance(center.basis, ticc.ElectricChannelBasis)
    pgrid = ticc.prepare_potential(center, (4.0, 9.5), (0.01,), n_theta=8)
    thresholds = np.unique(np.round(center.basis.E_int, 14))
    energies = np.array([0.5 * (thresholds[0] + thresholds[1]), float(thresholds[-1] + 1.5e-3)])

    # 1. Compare M = -1, 0, +1 against independent 4D SF integral propagation.
    for two_M in (-2, 0, 2):
        system = ticc.build_system(atom_s, dressed, M=two_M / 2, lmax=1, potential=pes, reduced_mass=reduced_mass)
        assert isinstance(system.basis, ticc.ElectricChannelBasis)
        result = ticc.solve(system, energies, pgrid, ticc.Propagation(device="cpu"))
        assert isinstance(result, ticc.ScatteringResult)
        for smat in result.Smat:
            np.testing.assert_allclose(smat.conj().T @ smat, np.eye(smat.shape[0]), atol=1e-11, rtol=0.0)
            np.testing.assert_allclose(smat, smat.T, atol=1e-11, rtol=0.0)

        V_sf_ang = _direct_sigma_scalar_sf_matrix(
            system.basis,
            dressed,
            sigma,
            lambda R, c: 1.0 + 0.5 * np.cos(c[1]) + 0.25 * (3.0 * np.cos(c[1]) ** 2 - 1.0),
            R=5.0,
            n_theta_r=10,
            n_delta=18,
        )

        def sf_interaction(R: float | np.ndarray, potential: np.ndarray = V_sf_ang) -> np.ndarray:
            env = 2.0e-4 * np.exp(-(((np.asarray(R, dtype=np.float64) - 5.0) / 1.2) ** 2))
            return env[..., None, None] * potential

        ham_sf = ticc.ScattHamiltonian(basis=system.basis, reduced_mass=reduced_mass, interaction=sf_interaction)
        ref = ticc.solve(ham_sf, energies, pgrid.sectors, ticc.Propagation(device="cpu"))
        assert isinstance(ref, ticc.ScatteringResult)
        for actual, expected in zip(result.Smat, ref.Smat, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0.0)

    # 2. M=0 reflection_symmetry blocking (+1/-1) recombines to unblocked S^(0) (including empty block).
    prop_ad = ticc.Propagation(device="cpu", boundary="adiabatic")
    res_full = ticc.solve(center, energies[1:], pgrid, prop_ad)
    assert isinstance(res_full, ticc.ScatteringResult)
    V_full_mid = build_hamiltonian(center, potential_grid=pgrid).V(5.0)
    V_rec = np.zeros_like(V_full_mid)
    S_rec = np.zeros_like(res_full.Smat[0])
    total_ch = 0
    for sigma_ref in (1, -1):
        sys_ref = ticc.build_system(atom_s, dressed, M=0, lmax=1, reflection_symmetry=sigma_ref, potential=pes, reduced_mass=reduced_mass)
        assert isinstance(sys_ref.basis, ticc.ElectricChannelBasis)
        total_ch += sys_ref.n_channel
        Q = sys_ref.basis.adaptation_matrix()
        assert Q is not None
        V_rec += Q @ build_hamiltonian(sys_ref, potential_grid=pgrid).V(5.0) @ Q.T
        res_ref = ticc.solve(sys_ref, energies[1:], pgrid, prop_ad)
        assert isinstance(res_ref, ticc.ScatteringResult)
        with pytest.raises(ValueError, match="projection"):
            ticc.report.smatrix(res_ref, m_Y=1)
        S_rec += Q @ res_ref.Smat[0] @ Q.T
    assert total_ch == center.n_channel
    np.testing.assert_allclose(V_rec, V_full_mid, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(S_rec, res_full.Smat[0], atol=1e-9, rtol=0.0)

    # Empty reflection block (1S + 1Sigma, j=0, lmax=0 has only sigma=+1; sigma=-1 has 0 channels).
    sig0 = _sigma_monomer(jmax=0)
    dsig0 = ticc.prepare_electric(sig0, _response(mu=0.3), strength=1.0e-3)
    sys_empty = ticc.build_system(atom_s, dsig0, M=0, lmax=0, reflection_symmetry=-1, potential=pes, reduced_mass=reduced_mass)
    assert sys_empty.n_channel == 0
    res_empty = ticc.solve(sys_empty, np.array([1.0e-3]), pgrid, ticc.Propagation(device="cpu"))
    assert isinstance(res_empty, ticc.ScatteringResult)
    assert res_empty.Smat[0].shape == (0, 0)

    # 3. Half-integer +/-M reflection relation S^(-1/2) = R S^(+1/2) R^T on 1S + 2Pi LambdaPES.
    pi = _pi_monomer(two_js=(1, 3))
    dressed_pi = ticc.prepare_electric(pi, _response(mu=0.3), strength=1.0e-3)
    lambda_pes = _lambda_anisotropic_pes(attractive=False)
    sys_p = ticc.build_system(atom_s, dressed_pi, M=0.5, lmax=1, potential=lambda_pes, reduced_mass=reduced_mass)
    sys_m = ticc.build_system(atom_s, dressed_pi, M=-0.5, lmax=1, potential=lambda_pes, reduced_mass=reduced_mass)
    assert isinstance(sys_p.basis, ticc.ElectricChannelBasis) and isinstance(sys_m.basis, ticc.ElectricChannelBasis)
    grid_pi = ticc.prepare_potential(sys_p, (4.0, 8.5), (0.04,), n_theta=8)
    E_pi = np.array([float(np.max(sys_p.basis.E_int) + 1.0e-3)])
    res_p = ticc.solve(sys_p, E_pi, grid_pi, ticc.Propagation(device="cpu"))
    res_m = ticc.solve(sys_m, E_pi, grid_pi, ticc.Propagation(device="cpu"))
    assert isinstance(res_p, ticc.ScatteringResult) and isinstance(res_m, ticc.ScatteringResult)
    R_pm = ticc.reflection_matrix(
        ticc.build_electric_transform(atom_s, pi, sys_p.basis),
        ticc.build_electric_transform(atom_s, pi, sys_m.basis),
    )
    np.testing.assert_allclose(res_m.Smat[0], R_pm @ res_p.Smat[0] @ R_pm.T, atol=1e-11, rtol=0.0)


def _check_capture_boundary_and_convergence() -> None:
    """Check capture flux loss & R_max convergence (real & complex V_d), plus parameter sensitivity."""
    atom_s = ticc.prepare_atom()
    reduced_mass = 2000.0

    # 1. Capture mode on 1S + 2Pi attractive LambdaPES (real V_d, multi-energy).
    pi = _pi_monomer(two_js=(1,))
    dressed_pi = ticc.prepare_electric(pi, _response(mu=0.25), strength=1.0e-3)
    cap_pes = _lambda_anisotropic_pes(attractive=True)
    sys_cap = ticc.build_system(atom_s, dressed_pi, M=0.5, lmax=1, potential=cap_pes, reduced_mass=reduced_mass)
    assert isinstance(sys_cap.basis, ticc.ElectricChannelBasis)
    energies_cap = np.array([float(sys_cap.basis.E_int[0] + 4.0e-4), float(np.max(sys_cap.basis.E_int) + 1.2e-3)])

    cap_results = []
    for R_end in (8.0, 10.0, 12.0):
        grid = ticc.prepare_potential(sys_cap, (3.5, R_end), (0.04,), n_theta=6)
        res = ticc.solve(sys_cap, energies_cap, grid, ticc.Propagation(boundary="capture", device="cpu"))
        assert isinstance(res, ticc.ScatteringResult)
        assert res.Y_propagated.dtype == np.complex128
        for smat in res.Smat:
            loss_op = np.eye(smat.shape[0]) - smat.conj().T @ smat
            eigvals = np.linalg.eigvalsh(loss_op)
            assert float(np.min(eigvals)) >= -1e-12
            flux_loss = 1.0 - np.sum(np.abs(smat) ** 2, axis=0)
            assert float(np.max(flux_loss)) > 1e-2
        cap_results.append(res)
    # Matching-distance convergence of capture S-matrix and total absorption probability.
    diff_8_10 = float(np.max(np.abs(cap_results[0].Smat[1] - cap_results[1].Smat[1])))
    diff_10_12 = float(np.max(np.abs(cap_results[1].Smat[1] - cap_results[2].Smat[1])))
    assert diff_10_12 < diff_8_10 and diff_10_12 < 1e-2

    # 2. Capture mode on open-shell 2P + 1Sigma attractive complex matrix PES.
    atom_p = _odd_p_atom()
    sigma_j1 = _sigma_monomer(jmax=1)
    dressed_sig1 = ticc.prepare_electric(sigma_j1, _response(mu=0.25), strength=1.0e-3)
    cx_cap_pes = _complex_atom_diatom_pes(atom_p, sigma_j1, attractive=True)
    sys_cx_cap = ticc.build_system(atom_p, dressed_sig1, M=0.5, lmax=0, potential=cx_cap_pes, reduced_mass=reduced_mass)
    grid_cx = ticc.prepare_potential(sys_cx_cap, (3.5, 9.0), (0.05,), n_theta=6)
    res_cx_cap = ticc.solve(sys_cx_cap, np.array([1.2e-3]), grid_cx, ticc.Propagation(boundary="capture", device="cpu"))
    assert isinstance(res_cx_cap, ticc.ScatteringResult)
    smat_cx = res_cx_cap.Smat[0]
    loss_cx = np.eye(smat_cx.shape[0]) - smat_cx.conj().T @ smat_cx
    assert float(np.min(np.linalg.eigvalsh(loss_cx))) >= -1e-12
    assert float(np.max(1.0 - np.sum(np.abs(smat_cx) ** 2, axis=0))) > 1e-2

    # 3. Convergence checks: radial step h, angular n_theta, matching R_max, monomer jmax, lmax, and E_Y_cut.
    def poly_pes(R: float, coords: np.ndarray) -> np.ndarray:
        c = np.cos(coords[1])
        env = 4.0e-4 * np.exp(-(((R - 5.0) / 1.0) ** 2))
        return env * (1.0 + 0.5 * c + 0.3 * c**2 + 0.15 * c**3)

    pes_conv = PESWrapper(interaction=poly_pes)
    sigma2 = _sigma_monomer(jmax=2)
    dressed2 = ticc.prepare_electric(sigma2, _response(mu=0.35), strength=1.5e-3)
    sys_base = ticc.build_system(atom_s, dressed2, M=0, lmax=1, potential=pes_conv, reduced_mass=reduced_mass)
    assert isinstance(sys_base.basis, ticc.ElectricChannelBasis)
    E_test = np.array([float(dressed2.relative_energies(0)[0] + 1.0e-4)])  # Only ground-state channels open; excited closed.

    # Radial half-step h convergence (O(h^4)).
    S_h = []
    for h in (0.08, 0.04, 0.02):
        g = ticc.prepare_potential(sys_base, (4.0, 9.0), (h,), n_theta=8)
        r = ticc.solve(sys_base, E_test, g, ticc.Propagation(device="cpu"))
        assert isinstance(r, ticc.ScatteringResult)
        S_h.append(r.Smat[0])
    err_coarse = float(np.max(np.abs(S_h[0] - S_h[2])))
    err_fine = float(np.max(np.abs(S_h[1] - S_h[2])))
    assert err_fine < err_coarse / 8.0

    # Angular quadrature n_theta convergence.
    S_ang = []
    for n_theta in (3, 5, 8):
        g = ticc.prepare_potential(sys_base, (4.0, 9.0), (0.04,), n_theta=n_theta)
        r = ticc.solve(sys_base, E_test, g, ticc.Propagation(device="cpu"))
        assert isinstance(r, ticc.ScatteringResult)
        S_ang.append(r.Smat[0])
    assert float(np.max(np.abs(S_ang[1] - S_ang[2]))) < float(np.max(np.abs(S_ang[0] - S_ang[2])))
    assert float(np.max(np.abs(S_ang[1] - S_ang[2]))) < 1e-12

    # Matching radius R_max convergence.
    S_rmax = []
    for R_end in (7.0, 9.0, 11.0):
        g = ticc.prepare_potential(sys_base, (4.0, R_end), (0.04,), n_theta=8)
        r = ticc.solve(sys_base, E_test, g, ticc.Propagation(device="cpu"))
        assert isinstance(r, ticc.ScatteringResult)
        S_rmax.append(r.Smat[0])
    assert float(np.max(np.abs(S_rmax[1] - S_rmax[2]))) < float(np.max(np.abs(S_rmax[0] - S_rmax[2])))

    # Monomer basis jmax, closed-channel E_Y_cut, and lmax sensitivity on elastic ground-state s-wave S_{00}.
    def solve_s00(sys_obj: ticc.ScattSystem) -> complex:
        g = ticc.prepare_potential(sys_obj, (4.0, 9.0), (0.04,), n_theta=8)
        r = ticc.solve(sys_obj, E_test, g, ticc.Propagation(device="cpu"))
        assert isinstance(r, ticc.ScatteringResult)
        return complex(r.Smat[0][0, 0])

    s00_j1 = solve_s00(
        ticc.build_system(
            atom_s,
            ticc.prepare_electric(_sigma_monomer(jmax=1), _response(mu=0.35), strength=1.5e-3),
            M=0,
            lmax=1,
            potential=pes_conv,
            reduced_mass=reduced_mass,
        )
    )
    s00_j2 = solve_s00(sys_base)
    s00_j3 = solve_s00(
        ticc.build_system(
            atom_s,
            ticc.prepare_electric(_sigma_monomer(jmax=3), _response(mu=0.35), strength=1.5e-3),
            M=0,
            lmax=1,
            potential=pes_conv,
            reduced_mass=reduced_mass,
        )
    )
    assert abs(s00_j2 - s00_j3) < abs(s00_j1 - s00_j3)

    s00_no_closed = solve_s00(
        ticc.build_system(
            atom_s,
            dressed2,
            M=0,
            lmax=1,
            channel=ticc.ChannelSpec(E_Y_cut=1.0e-6),
            potential=pes_conv,
            reduced_mass=reduced_mass,
        )
    )
    assert abs(s00_no_closed - s00_j2) > 1e-6

    s00_l0 = solve_s00(ticc.build_system(atom_s, dressed2, M=0, lmax=0, potential=pes_conv, reduced_mass=reduced_mass))
    s00_l2 = solve_s00(ticc.build_system(atom_s, dressed2, M=0, lmax=2, potential=pes_conv, reduced_mass=reduced_mass))
    assert abs(s00_j2 - s00_l2) < abs(s00_l0 - s00_l2)


def test_atom_diatom_electric_stage3_scattering() -> None:
    """Run all Stage 3 1+2 propagation, matching, symmetry, capture, convergence, and report checks."""
    _check_free_scattering_and_reports()
    _check_zero_field_matches_spin_resolved_bf()
    _check_finite_field_benchmark_and_symmetries()
    _check_capture_boundary_and_convergence()
    atom, pi = _odd_p_atom(), _pi_monomer((1,))
    dressed = ticc.prepare_electric(pi, _response(), strength=1e-4)
    system = ticc.build_system(atom, dressed, M=0, lmax=1, potential=_complex_atom_diatom_pes(atom, pi), reduced_mass=2000.0)
    transform = ticc.build_electric_transform(atom, pi, system.basis)
    b = transform.Tt @ transform.U
    np.testing.assert_allclose(b.conj().T @ b, np.eye(system.n_channel), atol=1e-12, rtol=0)
    grid = ticc.prepare_potential(system, (4.0, 8.0), (0.05,), n_theta=8)
    v = build_hamiltonian(system, potential_grid=grid).V(5.0)
    np.testing.assert_allclose(v, v.conj().T, atol=1e-13, rtol=0)
    smat = ticc.solve(system, [0.002], grid, ticc.Propagation(device="cpu")).Smat[0]
    assert len(smat) > 1
    np.testing.assert_allclose(smat.conj().T @ smat, np.eye(len(smat)), atol=1e-11, rtol=0)

    scan = ticc.scan_electric(
        atom,
        pi,
        None,
        _response(),
        [0.0, 1e-4],
        [0.002],
        M=0,
        lmax=1,
        potential=system.potential,
        reduced_mass=2000.0,
        boundaries=(4.0, 8.0),
        half_steps=(0.05,),
        potential_grid=grid,
        propagation=ticc.Propagation(device="cpu", memory_mb=0.15),
        _use_device_kernels=True,
    )
    np.testing.assert_allclose(scan[1].result.Smat[0], smat, atol=1e-11, rtol=0)
    assert scan[0].result.basis.monomer_X is scan[1].result.basis.monomer_X
    assert scan[0].result.basis.monomer_X.electric_strength is None
    assert scan[0].result.basis.electric_strength != scan[1].result.basis.electric_strength

    from pyticc.tensor import derive

    scan = ticc.scan_electric(
        atom,
        pi,
        None,
        None,
        [0.0, 1e-4],
        [0.002],
        field_terms_Y=derive("Electric", "-mu*E*C(1)").bind({"mu": 0.3}),
        M=0,
        lmax=1,
        potential=system.potential,
        reduced_mass=2000.0,
        boundaries=(4.0, 8.0),
        half_steps=(0.05,),
        potential_grid=grid,
        propagation=ticc.Propagation(device="cpu", memory_mb=0.15),
        _use_device_kernels=True,
    )
    np.testing.assert_allclose(scan[1].result.Smat[0], smat, atol=1e-11, rtol=0)
