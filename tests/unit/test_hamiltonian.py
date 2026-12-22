import numpy as np

import pyticc as ticc
from pyticc.basis.channel import ChannelBasis, build_ChannelBasis
from pyticc.basis.podvr import VibPODVR
from pyticc.basis.rovib import RovibBasis
from pyticc.matrix.interaction.projection import kernel_budget_bytes
from pyticc.scattering.energy_transfer.electric_bf import build_hamiltonian as build_electric_hamiltonian
from pyticc.spin import FSConstants, build_diatom_fs_basis, build_spin_monomer


def _hamiltonian() -> ticc.ScattHamiltonian:
    rovib = RovibBasis(grids=np.array([1.5]), E_vj=np.array([[0.02]]), WF_vj=np.ones((1, 1, 1)))
    diatom = ticc.DiatomBasis(rovib=rovib, energy_zero=0.0)
    potential = ticc.PESWrapper(interaction=lambda R, coordinates: np.zeros(coordinates.shape[1]))
    system = ticc.ScattSystem(
        ticc.AtomSpec(),
        diatom,
        Jtot=0,
        system_parity=1,
        potential=potential,
        reduced_mass=2.0,
    )
    basis = build_ChannelBasis(system, ticc.ChannelSpec())
    return ticc.ScattHamiltonian(
        basis=basis,
        reduced_mass=2.0,
        interaction=lambda R: np.array([[0.01]]),
    )


def _electric_monomer() -> ticc.DiatomFSElectricBasis:
    vib = VibPODVR(grids=np.array([1.5]), energies=np.array([0.02]), wavefunctions=np.ones((1, 1)))
    fs = build_diatom_fs_basis(vib, (0,), 0, 0, FSConstants(B=0.0))
    free = build_spin_monomer(fs, energy_zero=0.01)
    return ticc.build_DiatomFSElectricBasis(free, None, electric_strength=1.0e-3, energy_zero=0.01)


def _electric_system(pes: ticc.PESWrapper) -> ticc.ScattSystem:
    return ticc.build_ScattSystem(
        ticc.prepare_structureless_atom(),
        _electric_monomer(),
        two_M=0,
        lmax=1,
        potential=pes,
        reduced_mass=2.0,
    )


def test_scatt_hamiltonian_exposes_V_H_and_W() -> None:
    hamiltonian = _hamiltonian()

    np.testing.assert_allclose(hamiltonian.V(4.0), [[0.01]])
    np.testing.assert_allclose(hamiltonian.H(4.0), [[0.03]])
    np.testing.assert_allclose(hamiltonian.W(4.0, 0.025), [[0.02]])


def test_V_blocks_applies_and_restores_runtime_interaction_workspace(monkeypatch) -> None:
    monkeypatch.setenv("PYTICC_KERNEL_BUDGET_MB", "8")
    observed: list[int] = []
    original = _hamiltonian()

    def blocks(radial_points, channel_blocks):
        observed.append(kernel_budget_bytes())
        return tuple(np.zeros((radial_points.size, len(indices), len(indices))) for indices in channel_blocks)

    hamiltonian = ticc.ScattHamiltonian(
        basis=original.basis,
        reduced_mass=original.reduced_mass,
        interaction=original.interaction,
        block_interaction=blocks,
    )
    result = hamiltonian.V_blocks(np.array([3.0]), ((0,),), workspace_bytes=1024)

    assert result[0].shape == (1, 1, 1)
    assert observed == [1024]
    assert kernel_budget_bytes() == 8 * 1024**2


def test_system_build_hamiltonian_solve_flow() -> None:
    rovib = RovibBasis(
        grids=np.array([1.5]),
        E_vj=np.zeros((1, 1)),
        WF_vj=np.ones((1, 1, 1)),
    )
    diatom = ticc.DiatomBasis(rovib=rovib, energy_zero=0.0)
    potential = ticc.PESWrapper(interaction=lambda R, coordinates: np.zeros(coordinates.shape[1]))
    system = ticc.build_ScattSystem(
        ticc.AtomSpec(),
        diatom,
        Jtot=0,
        system_parity=1,
        potential=potential,
        reduced_mass=2.0,
    )

    potential_grid = ticc.prepare_potential(
        system,
        (3.0, 3.2),
        (0.1,),
        n_theta=4,
    )
    result = ticc.solve(
        system,
        [0.1],
        potential_grid,
        ticc.Propagation(),
    )

    assert isinstance(result, ticc.ScatteringResult)
    assert isinstance(result.basis, ChannelBasis)
    assert result.basis.Jtot == system.Jtot
    np.testing.assert_allclose(np.abs(result.Smat[0]), 1.0, atol=1.0e-13)


def test_electric_hamiltonian_and_propagation() -> None:
    _check_build_hamiltonian_electric_assembles_threshold_centrifugal_and_interaction_terms()
    _check_hamiltonian_electric_accepts_radial_batches_and_selected_channel_order()
    _check_solve_electric_propagates_and_matches_in_the_same_basis()


def _check_build_hamiltonian_electric_assembles_threshold_centrifugal_and_interaction_terms() -> None:
    pes = ticc.PESWrapper(interaction=lambda R, coordinates: np.full(coordinates.shape[1], 0.05))

    hamiltonian = build_electric_hamiltonian(_electric_system(pes), n_theta=4)

    assert isinstance(hamiltonian, ticc.ScattHamiltonian)
    assert isinstance(hamiltonian.basis, ticc.FSElectricChannelBasis)
    assert hamiltonian.basis.two_M == 0
    assert [(channel.l, channel.m_l, channel.two_m_Y) for channel in hamiltonian.basis] == [(0, 0, 0), (1, 0, 0)]
    np.testing.assert_allclose(hamiltonian.E_int, [0.01, 0.01])
    np.testing.assert_allclose(hamiltonian.U, np.diag([0.0, 2.0]))
    np.testing.assert_allclose(hamiltonian.V(2.0), 0.05 * np.eye(2), atol=1.0e-13)
    np.testing.assert_allclose(hamiltonian.H(2.0), np.diag([0.06, 0.185]), atol=1.0e-13)
    np.testing.assert_allclose(hamiltonian.W(2.0, 0.04), np.diag([0.08, 0.58]), atol=1.0e-13)


def _check_hamiltonian_electric_accepts_radial_batches_and_selected_channel_order() -> None:
    pes = ticc.PESWrapper(interaction=lambda R, coordinates: np.full(coordinates.shape[1], R))
    hamiltonian = build_electric_hamiltonian(_electric_system(pes), n_theta=4)

    matrices = hamiltonian.V(np.array([0.25, 0.5]))
    selected = hamiltonian.H(2.0, (1, 0))

    assert matrices.shape == (2, 2, 2)
    np.testing.assert_allclose(matrices[0], 0.25 * np.eye(2), atol=1.0e-13)
    np.testing.assert_allclose(matrices[1], 0.5 * np.eye(2), atol=1.0e-13)
    np.testing.assert_allclose(selected, np.diag([2.135, 2.01]), atol=1.0e-13)


def _check_solve_electric_propagates_and_matches_in_the_same_basis() -> None:
    pes = ticc.PESWrapper(interaction=lambda R, coordinates: np.zeros(coordinates.shape[1]))
    system = _electric_system(pes)
    potential_grid = ticc.prepare_potential(
        system,
        (3.0, 3.2),
        (0.1,),
        n_theta=4,
    )

    result = ticc.solve(
        system,
        [0.1],
        potential_grid,
        ticc.Propagation(),
    )

    assert isinstance(result, ticc.ScatteringResult)
    assert isinstance(result.basis, ticc.FSElectricChannelBasis)
    np.testing.assert_allclose(result.asymptotic_transform, np.eye(2))
    np.testing.assert_allclose(result.L, [0.0, 1.0])
    np.testing.assert_allclose(result.Y_asymptotic, result.Y_propagated)
    np.testing.assert_allclose(result.Smat[0].conj().T @ result.Smat[0], np.eye(2), atol=1.0e-13)
