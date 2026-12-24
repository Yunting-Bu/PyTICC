from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.matrix.interaction import spin_kernels as vmat
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
from pyticc.pes import LambdaPES, orbital_product_states
from pyticc.plugins import load_plugin
from pyticc.scattering import spin_resolved
from pyticc.spin import (
    FSConstants,
    build_diatom_fs_basis,
    build_spin_channels,
    build_spin_monomer,
    prepare_atom_monomer,
    prepare_structureless_atom,
)
from pyticc.tensor import channel_block, derive, dot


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


def test_half_integer_fs_channels_propagate_and_match(tmp_path: Path) -> None:
    _check_field_plugins(tmp_path)
    basis = _pi_basis()
    potential = LambdaPES(lambda R, coordinates: np.zeros((coordinates.shape[1], 2)))
    system = ticc.build_system(
        basis.monomer_X,
        basis.monomer_Y,
        Jtot=basis.Jtot,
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

    block = channel_block(basis)
    angular = derive("atom_diatom_fs", dot("L", "Y.spin") + dot("L", "Y.rotation"))
    j = np.array([c.two_fXY / 2 for c in basis])
    expected = (np.diag(basis.Jtot * (basis.Jtot + 1) - j * (j + 1)) - hamiltonian.U) / 2
    np.testing.assert_allclose(angular.operator.matrix(block), expected, atol=2e-14)
    directory = derive("AtomDiatom_FS", "xi(R)*dot(L,j_Y)").export(tmp_path / "so")
    coupled = replace(system, interaction_terms=load_plugin(directory, {"xi": lambda r: 0.1 / r**3}))
    grid = derive("AtomDiatom_FS", "g(R,r,theta)")
    terms = grid.bind({"g": lambda R, r, theta: np.ones_like(theta) / R})
    gh = spin_resolved.build_hamiltonian(replace(system, interaction_terms=terms), potential_grid=potential_grid)
    identity = np.eye(len(basis))[None, :, :] / radial_points[:, None, None]
    np.testing.assert_allclose(gh.V(4.0), identity[0], atol=1e-14)
    np.testing.assert_allclose(gh.V(radial_points), identity, atol=1e-14)
    assert gh.device_block_interaction is not None
    np.testing.assert_allclose(gh.device_block_interaction(radial_points, (indices,), device)[0], identity, atol=1e-14)
    # A constant grid times l_0 S_0 must equal the molecular spin-orbit matrix in the FS eigenbasis.
    diagonal = derive("AtomDiatom_FS", "g(R,r,theta)*l_Y[0]*S_Y[0]")
    terms = diagonal.bind({"g": lambda R, r, theta: 1.0})
    gh = spin_resolved.build_hamiltonian(replace(system, interaction_terms=terms), potential_grid=potential_grid)
    expected_grid = np.zeros_like(expected)
    for i, bra in enumerate(basis):
        level = basis.monomer_Y.blocks[bra.block_Y]
        weights = np.array([s.fs_state.two_lambda * s.fs_state.two_sigma / 4 for s in level.primitive_states])
        c = level.primitive_coefficients
        for j, ket in enumerate(basis):
            if bra.block_Y == ket.block_Y and bra.two_K == ket.two_K:
                expected_grid[i, j] = (c[:, bra.tau_Y] * weights) @ c[:, ket.tau_Y]
    np.testing.assert_allclose(gh.V(4.0), expected_grid, atol=1e-14)
    with pytest.raises(ValueError, match="Grid"):
        derive("AtomDiatom_FS", "g(R,r,theta)*dot(L,S_Y)")
    h = spin_resolved.build_hamiltonian(coupled, potential_grid=potential_grid)
    target = 0.1 * expected / radial_points[:, None, None] ** 3
    np.testing.assert_allclose(h.V(4.0), target[0], atol=1e-15)
    np.testing.assert_allclose(h.V(radial_points), target, atol=1e-15)
    selection = indices[::-2]
    for func, args in ((h.block_interaction, ()), (h.device_block_interaction, (device,))):
        assert func is not None
        actual = func(radial_points, (selection,), *args)[0]
        np.testing.assert_allclose(actual, target[:, selection, :][:, :, selection], atol=1e-15)
    updated = ticc.solve(coupled, [energy], potential_grid, ticc.Propagation(device="cpu"))
    assert isinstance(updated, ticc.ScatteringResult)
    assert not np.allclose(updated.Smat[0], result.Smat[0])
    np.testing.assert_allclose(updated.Smat[0].conj().T @ updated.Smat[0], np.eye(len(basis)), atol=2e-12)

    atom = prepare_atom_monomer(2, 0, -1, [2], [0.0])
    channels = build_spin_channels(atom, basis.monomer_Y, two_J=3, system_parity=-1)
    scalar = derive("atom_diatom_fs", dot("X.orbital", "Y.spin") + dot("X.orbital", "Y.rotation"))
    j = np.array([basis.monomer_Y.blocks[c.block_Y].two_f / 2 for c in channels])
    f = np.array([c.two_fXY / 2 for c in channels])
    np.testing.assert_allclose(scalar.operator.matrix(channel_block(channels)), np.diag((f * (f + 1) - 2 - j * (j + 1)) / 2), atol=2e-14)


def _check_field_plugins(tmp_path):
    import runpy

    from pyticc.scattering.energy_transfer.electric_bf import build_hamiltonian
    from tests.unit.test_atom_diatom_fs_electric_scattering import _sigma_monomer

    rotor = _sigma_monomer(1)
    op = derive("Electric", "-mu*E*C(1)-a*E**2")
    path = op.export(tmp_path / "stark")
    params = {"mu": 0.3, "a": 2.0}
    loaded = load_plugin(path, params)
    kernel = runpy.run_path(str(path / "kernel.py"))
    prepared = kernel["prepare"](rotor, params)
    d = ticc.prepare_electric(rotor, strength=0.001, field_terms=loaded)
    for m in d.m_values:
        np.testing.assert_allclose(kernel["evaluate"](prepared, d.block(m).levels, m, 0.001), d.stark_matrix(m), atol=1e-16)
    with pytest.raises(ValueError, match="basis"):
        load_plugin(path, params, expected=("Magnetic",))
    with pytest.raises(FileExistsError):
        op.export(path)

    # Compare the tensor kernel with the same potential evaluated on the five-dimensional PES grid.
    def dipole(r, q):
        x, y, phi = q[2:]
        return 0.01 / r**3 * (np.sin(x) * np.sin(y) * np.cos(phi) - 2 * np.cos(x) * np.cos(y))

    pair = derive("DiatomDiatom_FS", "-sqrt(6)*d(R)*dot(C(2,R),T(2,mu_X,mu_Y))")
    terms = load_plugin(pair.export(tmp_path / "dipole"), {"d": lambda r: 0.01 / r**3})
    zero = ticc.PESWrapper(interaction=lambda r, q: q[0] * 0.0)
    orders = dict(n_theta_X=4, n_theta_Y=4, n_phi=6)
    r = np.array([4.8, 5.0])
    for exchange in (0, 1):
        system = ticc.build_system(d, d, M=0, lmax=1, potential=ticc.PESWrapper(interaction=dipole), reduced_mass=2000.0, molecule_exchange=exchange)
        expected = build_hamiltonian(system, **orders).V(r)
        assert np.max(abs(expected)) > 1e-8
        custom = replace(system, potential=zero, interaction_terms=terms)
        h = build_hamiltonian(custom, **orders)
        np.testing.assert_allclose(h.V(r), expected, atol=1e-15)
        selection = tuple(range(system.n_channel))
        np.testing.assert_allclose(h.device_block_interaction(r, (selection,), jax.devices("cpu")[0])[0], expected, atol=1e-15)
    scan_args = dict(
        monomer_X=rotor,
        monomer_Y=rotor,
        response_X=None,
        response_Y=None,
        field_terms_X=loaded,
        field_terms_Y=loaded,
        strengths=(0.0, 0.001),
        energies=[0.005],
        M=0,
        lmax=1,
        reduced_mass=2000.0,
        boundaries=(4.0, 4.4),
        half_steps=(0.05,),
        propagation=ticc.Propagation(device="cpu"),
        **orders,
    )
    ref = ticc.scan_electric(**scan_args, potential=ticc.PESWrapper(interaction=dipole))
    calc = ticc.scan_electric(**scan_args, potential=zero, interaction_terms=terms, _use_device_kernels=True)
    for x, y in zip(ref, calc, strict=True):
        np.testing.assert_allclose(x.result.Smat[0], y.result.Smat[0], atol=1e-11, rtol=0)
