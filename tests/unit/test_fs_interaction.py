import jax
import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.matrix.interaction import spin_kernels as vmat
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
from pyticc.pes import LambdaPES, orbital_product_states
from pyticc.scattering import spin_resolved
from pyticc.spin import (
    FSConstants,
    build_diatom_fs_basis,
    build_spin_channels,
    build_spin_monomer,
    prepare_structureless_atom,
)


def _contraction_devices():
    devices = [jax.devices("cpu")[0]]
    try:
        devices.extend(jax.devices("gpu")[:1])
    except RuntimeError:
        pass
    return tuple(devices)


def _pi_basis():
    vib = VibPODVR(np.array([2.0]), np.array([0.0]), np.ones((1, 1)))
    diatom = build_spin_monomer(build_diatom_fs_basis(vib, (1, 3), 2, 1, FSConstants(A=0.01, B=0.001)))
    atom = prepare_structureless_atom()
    return build_spin_channels(atom, diatom, two_J=3, system_parity=1)


def test_constant_vsum_is_identity_and_vdif_is_hermitian() -> None:
    basis = _pi_basis()
    x, weights = np.polynomial.legendre.leggauss(24)
    quad = AngularQuadrature(theta_Y=np.arccos(x), theta_weights_Y=weights)
    orbitals = orbital_product_states(basis.monomer_X, basis.monomer_Y)
    V_basis = vmat.prepare_spin_vbasis(basis, quad, two_total_spins=(1,), orbital_states=orbitals)

    potential = np.zeros((1, x.size, 1, 2, 2))
    potential[..., 0, 0, 0] = 2.5
    potential[..., 0, 1, 1] = 2.5
    sum_matrix = vmat.contract_spin_vbasis(V_basis, potential)
    np.testing.assert_allclose(sum_matrix, 2.5 * np.eye(basis.n_channel), atol=2.0e-13)

    potential[...] = 0.0
    potential[..., 0, 0, 1] = 0.3 * (1.0 - x**2)
    potential[..., 0, 1, 0] = 0.3 * (1.0 - x**2)
    matrix = vmat.contract_spin_vbasis(V_basis, potential)
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=2.0e-14)


@pytest.mark.parametrize("device", _contraction_devices(), ids=lambda device: device.platform)
def test_fs_device_contraction_matches_numpy_for_batch_and_channel_selection(device, monkeypatch: pytest.MonkeyPatch) -> None:
    basis = _pi_basis()
    x, weights = np.polynomial.legendre.leggauss(16)
    quad = AngularQuadrature(theta_Y=np.arccos(x), theta_weights_Y=weights)
    orbitals = orbital_product_states(basis.monomer_X, basis.monomer_Y)
    V_basis = vmat.prepare_spin_vbasis(basis, quad, two_total_spins=(1,), orbital_states=orbitals)
    rng = np.random.default_rng(42)
    v_sum = rng.normal(size=(3, 1, x.size))
    v_dif = rng.normal(size=(3, 1, x.size))
    potential = np.empty((3, 1, x.size, 1, 2, 2))
    potential[..., 0, 0, 0] = v_sum
    potential[..., 0, 1, 1] = v_sum
    potential[..., 0, 0, 1] = v_dif
    potential[..., 0, 1, 0] = v_dif
    selected = tuple(range(basis.n_channel - 1, -1, -2))

    expected_full = vmat.contract_spin_vbasis(V_basis, potential)
    expected = expected_full[:, selected, :][:, :, selected]
    np.testing.assert_allclose(vmat.contract_spin_vbasis(V_basis, potential, selected), expected, rtol=2.0e-13, atol=2.0e-13)
    np.testing.assert_allclose(vmat.contract_spin_vbasis(V_basis, potential[0], selected), expected[0], rtol=2.0e-13, atol=2.0e-13)

    handle = vmat.device_spin_vbasis(V_basis, device)
    result = vmat.contract_spin_vbasis_device(V_basis, handle, potential, device, selected)
    resident_result = vmat.contract_spin_vbasis_device(V_basis, handle, jax.device_put(potential, device), device, selected)
    assert result.devices() == {device}
    np.testing.assert_allclose(result, expected, rtol=2.0e-13, atol=2.0e-13)
    np.testing.assert_allclose(resident_result, expected, rtol=2.0e-13, atol=2.0e-13)


def test_half_integer_fs_channels_propagate_and_match() -> None:
    basis = _pi_basis()
    potential = LambdaPES(lambda R, coordinates: np.zeros((coordinates.shape[1], 2)))
    system = ticc.build_ScattSystem(
        basis.monomer_X,
        basis.monomer_Y,
        two_J=basis.two_J,
        system_parity=basis.system_parity,
        potential=potential,
        reduced_mass=2.0,
    )
    potential_grid = spin_resolved.prepare_potential(
        system,
        (4.0, 4.2),
        (0.1,),
        n_theta=16,
    )
    hamiltonian = spin_resolved.build_hamiltonian(system, potential_grid=potential_grid)
    energy = float(np.max(basis.E_int) + 0.1)

    assert hamiltonian.device_block_interaction is not None
    device = jax.devices("cpu")[0]
    radial_points = np.array([4.0, 4.1])
    indices = tuple(range(basis.n_channel))
    device_matrix = hamiltonian.device_block_interaction(radial_points, (indices,), device)[0]
    np.testing.assert_allclose(device_matrix, hamiltonian.V(radial_points), rtol=2.0e-13, atol=2.0e-13)

    result = ticc.solve(system, [energy], potential_grid, ticc.Propagation())

    assert isinstance(result, ticc.ScatteringResult)
    assert result.basis.n_channel == basis.n_channel
    np.testing.assert_allclose(result.Smat[0].conj().T @ result.Smat[0], np.eye(basis.n_channel), atol=2.0e-12)
