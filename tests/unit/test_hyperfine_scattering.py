"""End-to-end exact HFS scattering tests, independent of user examples."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.fine_structure import FSConstants, build_fs_monomer_basis
from pyticc.match import get_Bmat_HFS_DiatomDiatom_BF_to_SF
from pyticc.match.smatrix import get_Smat
from pyticc.pes import SpinResolvedDiatomDiatomPES, orbital_product_states
from pyticc.propagation.grid import build_radial_sectors
from pyticc.propagation.logd import initialize_logD_inelastic
from pyticc.scattering.energy_transfer import hyperfine_diatom_diatom as hfs_model
from tests.hyperfine_models import one_f_monomer

RUNTIME = ticc.Propagation(device="cpu", memory_mb=16)


def _zero(R, q):
    return np.zeros(q.shape[1])


def _system(left=None, right=None, **kwargs):
    return ticc.build_ScattSystem(
        one_f_monomer(1) if left is None else left,
        one_f_monomer(1) if right is None else right,
        two_J=kwargs.pop("two_J", 2),
        system_parity=kwargs.pop("system_parity", 1),
        potential=kwargs.pop("potential", ticc.PESWrapper(interaction=_zero)),
        reduced_mass=2.0,
        **kwargs,
    )


def _prepare(system, half_step=0.05):
    return ticc.prepare_potential(system, (3.0, 4.0), (half_step,), n_theta_X=3, n_theta_Y=3, n_phi=4)


@pytest.mark.parametrize("P", [-1, 1])
def test_free_radial_propagation_matches_analytic_boundary_matching(P):
    system = _system(system_parity=P)
    grid = _prepare(system, 0.01)
    hamiltonian = hfs_model.build_hamiltonian(system, potential_grid=grid)
    energies = np.array([0.05, 0.2])
    result = ticc.solve(system, energies, grid, RUNTIME)
    B, ell = get_Bmat_HFS_DiatomDiatom_BF_to_SF(system.basis)
    # The existing inelastic inner condition is diagonal in BF. Match that
    # same boundary analytically at R0; free propagation must preserve S.
    Y0 = np.asarray(initialize_logD_inelastic(np.stack([hamiltonian.W(3.0, energy) for energy in energies])))
    reference = get_Smat(np.einsum("ai,eab,bj->eij", B, Y0, B), 3.0, energies, 2.0, system.basis.E_int, ell)
    np.testing.assert_allclose(result.Smat, reference, atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(
        result.asymptotic_transform.T @ hamiltonian.U @ result.asymptotic_transform, np.diag(result.L * (result.L + 1)), atol=1e-14
    )
    assert result.timing.wall_seconds >= 0
    text = ticc.report.smatrix(result)
    assert "f_X" in text and "f_12" in text and "j_X" not in text
    assert "K" in ticc.report.channels(system.basis)


def test_coupled_open_closed_hfs_propagation_matches_independent_ode():
    left, right = one_f_monomer(1, energies=(0.0, 0.3)), one_f_monomer(0)
    system = _system(left, right, two_J=1)
    basis = system.basis
    assert basis.n_channel == 2

    def interaction(R):
        radial = np.asarray(R)
        return np.exp(-((radial - 3) ** 2))[..., None, None] * np.array([[0.03, 0.02], [0.02, -0.04]])

    ham = ticc.ScattHamiltonian(basis, 2.0, interaction)
    energies = np.array([0.1, 0.5])
    sectors = build_radial_sectors((3.0, 6.0), (0.005,))
    result = ticc.solve(ham, energies, sectors, RUNTIME)
    B, ell = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)
    expected = []
    for energy in energies:
        Y0 = np.asarray(initialize_logD_inelastic(ham.W(3.0, energy)))

        def rhs(R, value, energy=energy):
            F, derivative = value.reshape(2, 2, 2)
            return np.stack((derivative, ham.W(R, energy) @ F)).ravel()

        initial = np.stack((np.eye(2), Y0)).ravel()
        integration = solve_ivp(rhs, (3.0, 6.0), initial, method="DOP853", rtol=2e-12, atol=2e-13)
        assert integration.success
        F, derivative = integration.y[:, -1].reshape(2, 2, 2)
        Y = np.linalg.solve(F.T, derivative.T).T
        expected.append(get_Smat((B.T @ Y @ B)[None], 6.0, [energy], 2.0, basis.E_int, ell)[0])
    assert result.Smat[0].shape == (1, 1) and result.Smat[1].shape == (2, 2)
    for actual, reference in zip(result.Smat, expected, strict=True):
        np.testing.assert_allclose(actual, reference, atol=2e-10, rtol=2e-10)
        np.testing.assert_allclose(actual.conj().T @ actual, np.eye(len(actual)), atol=2e-12)
        np.testing.assert_allclose(actual, actual.T, atol=2e-12)
    assert abs(result.Smat[1][0, 1]) > 1e-3


@pytest.mark.parametrize("P", [-1, 1])
@pytest.mark.parametrize("electronic", [False, True])
def test_zero_I_full_solve_reduces_to_existing_fs_scattering(P, electronic):
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    left = build_fs_monomer_basis(vib, (1, 3), 2, 1, FSConstants(A=0.5, B=0.02))
    right = build_fs_monomer_basis(vib, (0, 2), 0, 0, FSConstants(B=0.03))

    def scalar(R, q):
        return 0.01 * np.exp(-((R - 3) ** 2)) * (1 + 0.2 * np.cos(q[2]) + 0.1 * np.cos(q[3]) ** 2)

    def orbital(R, q):
        values = scalar(R, q)
        matrix = values[:, None, None, None] * np.eye(2)[None, None]
        matrix = matrix.astype(complex)
        off = 0.002 * np.exp(-((R - 3) ** 2)) * np.sin(q[2]) ** 2 * (1 + 0.2j * np.sin(q[4]))
        matrix[:, 0, 1, 0], matrix[:, 0, 0, 1] = off, off.conj()
        return matrix

    pes = (
        SpinResolvedDiatomDiatomPES(two_total_spins=(1,), orbital_states=orbital_product_states(2, 0), interaction=orbital)
        if electronic
        else ticc.PESWrapper(interaction=scalar)
    )
    old = ticc.build_ScattSystem(left, right, two_J=1, system_parity=P, potential=pes, reduced_mass=2.0)
    hx = ticc.build_hfs_monomer_basis(left, ticc.NuclearSpinSpec((0, 0)), ticc.HFSConstants())
    hy = ticc.build_hfs_monomer_basis(right, ticc.NuclearSpinSpec((0, 0)), ticc.HFSConstants())
    new = _system(hx, hy, two_J=1, system_parity=P, potential=pes)
    grids = [_prepare(system) for system in (old, new)]
    prepared_ham = hfs_model.build_hamiltonian(new, potential_grid=grids[1])
    radial = grids[1].radial_points[:3]
    selected = ((new.n_channel - 1, 0),)
    expected = prepared_ham.V(radial)[:, selected[0]][:, :, selected[0]]
    on_device = prepared_ham.device_block_interaction(radial, selected, jax.devices("cpu")[0])[0]
    np.testing.assert_allclose(on_device, expected, atol=2e-15, rtol=2e-13)
    results = [ticc.solve(system, [0.08, 0.3], grid, RUNTIME) for system, grid in zip((old, new), grids, strict=True)]
    lookup = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_j12, c.two_K): i for i, c in enumerate(old.basis)}
    permutation = [lookup[(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_f12, c.two_K)] for c in new.basis]
    np.testing.assert_allclose(new.basis.E_int, old.basis.E_int[permutation], atol=1e-15)
    for k, (previous, actual) in enumerate(zip(results[0].Smat, results[1].Smat, strict=True)):
        previous_open = {int(index): pos for pos, index in enumerate(results[0].open_channel_indices[k])}
        positions = [previous_open[permutation[i]] for i in results[1].open_channel_indices[k]]
        np.testing.assert_allclose(actual, previous[np.ix_(positions, positions)], atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize("eta", [-1, 1])
def test_exchange_hfs_scattering_equals_projected_labeled_solution(eta):
    monomer = one_f_monomer(1)
    full, adapted = _system(monomer, monomer), _system(monomer, monomer, molecule_exchange=eta)
    results = [ticc.solve(s, [0.1], _prepare(s), RUNTIME) for s in (full, adapted)]
    Bfull, _ = get_Bmat_HFS_DiatomDiatom_BF_to_SF(full.basis)
    T = np.zeros((full.n_channel, adapted.n_channel))
    for col, (indices, values) in enumerate(zip(adapted.basis.exchange.source_indices, adapted.basis.exchange.coefficients, strict=True)):
        np.add.at(T[:, col], indices, values)
    C = Bfull.T @ T @ results[1].asymptotic_transform
    np.testing.assert_allclose(results[1].Smat[0], C.T @ results[0].Smat[0] @ C, atol=2e-11)
    assert results[1].molecule_exchange == eta
    assert "molecule_exchange" in ticc.report.smatrix(results[1])


def test_exchange_empty_block_skips_propagation():
    monomer = one_f_monomer(0)
    system = _system(monomer, monomer, two_J=0, molecule_exchange=-1)
    result = ticc.solve(system, [0.1], _prepare(system), RUNTIME)
    assert result.Y_propagated.shape == (1, 0, 0)
    assert result.Smat[0].shape == (0, 0)
    assert "No allowed channels" in ticc.report.smatrix(result)


def test_cached_uncached_host_and_jax_hfs_hamiltonians_agree():
    system = _system()
    grid = _prepare(system)
    cached = hfs_model.build_hamiltonian(system, potential_grid=grid)
    direct = hfs_model.build_hamiltonian(system, n_theta_X=3, n_theta_Y=3, n_phi=4)
    radial = grid.radial_points[:3]
    indices = ((1, 0),)
    expected = cached.V(radial)[:, [1, 0]][:, :, [1, 0]]
    np.testing.assert_allclose(direct.V(radial), cached.V(radial), atol=1e-15)
    np.testing.assert_allclose(cached.block_interaction(radial, indices)[0], expected, atol=1e-15)
    np.testing.assert_allclose(cached.device_block_interaction(radial, indices, jax.devices("cpu")[0])[0], expected, atol=1e-15)


@pytest.mark.parametrize(
    "options",
    [
        dict(approx=ticc.Approx.CS),
        dict(approx=ticc.Approx.NNCC),
        dict(magnetic_dipole_coefficient=1.0),
        dict(M=0),
        dict(channel=ticc.ChannelSpec(exchange_parity_X=1)),
    ],
)
def test_hfs_system_rejects_unsupported_settings(options):
    with pytest.raises(ValueError):
        _system(**options)


def test_incomplete_K_ladders_are_rejected_before_propagation():
    with pytest.raises(ValueError, match="complete K ladders"):
        _system(channel=ticc.ChannelSpec(K_cut=0))
    system = _system()
    incomplete = replace(system.basis, channels=tuple(c for c in system.basis if c.two_K == 0))
    with pytest.raises(ValueError, match="complete K ladders"):
        ticc.ScattHamiltonian(incomplete, 2.0, lambda R: np.zeros((len(incomplete), len(incomplete))))


def test_hfs_cached_grids_reject_wrong_vibration_and_geometry_type():
    system = _system()
    grid = _prepare(system)
    coordinates = tuple((name, value + 0.1 if name == "r_X" else value) for name, value in grid.coordinates)
    with pytest.raises(ValueError, match="radial grids"):
        hfs_model.build_hamiltonian(system, potential_grid=replace(grid, coordinates=coordinates))
    with pytest.raises(TypeError, match="potential grid"):
        ticc.solve(system, [0.1], replace(grid, scattering_type=ticc.ScatteringType.DIATOM_DIATOM_FINE_STRUCTURE), RUNTIME)
    with pytest.raises(ValueError, match="positive finite"):
        hfs_model.build_hamiltonian(replace(system, reduced_mass=None), potential_grid=grid)


def test_electronic_cached_grid_rejects_reordered_orbital_metadata():
    from tests.hyperfine_models import no_monomer

    no = no_monomer(1)
    pes = SpinResolvedDiatomDiatomPES(
        interaction=lambda R, q: np.broadcast_to(np.eye(2)[None], (q.shape[1], 1, 2, 2)),
        two_total_spins=(1,),
        orbital_states=orbital_product_states(2, 0),
    )
    system = _system(no, one_f_monomer(0), two_J=1, potential=pes)
    grid = _prepare(system)
    coordinates = tuple((name, values[::-1] if name == "orbital_two_lambda_X" else values) for name, values in grid.coordinates)
    with pytest.raises(ValueError, match="electronic-axis order"):
        hfs_model.build_hamiltonian(system, potential_grid=replace(grid, coordinates=coordinates))


def test_hfs_exchange_rejects_asymmetric_pes_without_symmetrizing_it():
    from tests.hyperfine_models import h2_monomer

    monomer = h2_monomer()
    pes = ticc.PESWrapper(interaction=lambda R, q: np.cos(q[2]) ** 2 + 2 * np.cos(q[3]) ** 2)
    system = _system(monomer, monomer, two_J=0, molecule_exchange=1, potential=pes)
    with pytest.raises(ValueError, match="exchange symmetry"):
        _prepare(system)


def test_low_level_hfs_hamiltonian_rejects_coupled_states_approximation():
    basis = _system().basis
    with pytest.raises(ValueError, match="exact CC"):
        ticc.ScattHamiltonian(basis, 2.0, lambda R: np.zeros((len(basis), len(basis))), approx=ticc.Approx.CS)
