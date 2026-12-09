import numpy as np
from scipy.special import roots_legendre

import pyticc as ticc
import pyticc.matrix.interaction.atom_triatom as vmat
import pyticc.matrix.interaction.triatom_diatom as triatom_diatom_vmat
from pyticc.basis.angle import norm_reduced_wigner_d, norm_YjK
from pyticc.basis.channel import Channel, ChannelBasis, ChannelSpec, build_ChannelBasis
from pyticc.basis.monomer import AtomSpec
from pyticc.basis.podvr import VibPODVR
from pyticc.basis.rovib import RovibBasis
from pyticc.basis.triatom import TriatomBasis, TriatomBlock
from pyticc.matrix.interaction import contract
from pyticc.pes.adiabatic import PESWrapper, get_Vgrid_atom_triatom, get_Vgrid_triatom_diatom
from pyticc.scattering import atom_triatom, triatom_diatom
from pyticc.system import MolInnerState, ScattSystem


def make_triatom() -> TriatomBasis:
    """Build a minimal normalized j=0,1 triatomic basis for interaction tests."""
    radial_1 = VibPODVR(grids=np.array([2.0]), energies=np.array([0.0]), wavefunctions=np.ones((1, 1)))
    radial_2 = VibPODVR(grids=np.array([2.2]), energies=np.array([0.0]), wavefunctions=np.ones((1, 1)))
    cos_theta, theta_weights = roots_legendre(6)
    qn = np.array([[0, 0, 0, 0]], dtype=np.int64)
    coefficients = np.ones((1, 1))
    t_indices = np.array([0], dtype=np.int64)
    return TriatomBasis(
        Eint=np.array([[0.0], [0.01]]),
        jmax=1,
        tmax=0,
        K0_blocks={
            (0, 1): TriatomBlock(j=0, K=0, qn=qn, coefficients=coefficients, t_indices=t_indices),
            (1, 1): TriatomBlock(j=1, K=0, qn=qn, coefficients=coefficients, t_indices=t_indices),
        },
        positive_K_blocks={1: TriatomBlock(j=1, K=1, qn=qn, coefficients=coefficients, t_indices=t_indices)},
        radial_1=radial_1,
        radial_2=radial_2,
        cos_theta=cos_theta,
        theta_weights=theta_weights,
    )


def _check_prepared_triatom_retains_both_K0_parities_with_shared_state_labels() -> None:
    def potential(coordinates: np.ndarray) -> np.ndarray:
        r_1, r_2, theta = coordinates
        return 0.02 * (r_1 - 2.0) ** 2 + 0.03 * (r_2 - 2.2) ** 2 + 0.01 * (theta - 1.8) ** 2

    triatom = ticc.prepare_Triatom(
        potential,
        r=((1.2, 2.8), (1.4, 3.0)),
        n_dvr=(12, 12),
        n_podvr=(2, 2),
        vmax=(0, 0),
        masses=(1000.0, 16000.0, 1200.0),
        equilibrium=(2.0, 2.2, 1.8),
        n_theta=10,
        j1max=2,
        j2max=1,
        tmax=3,
    )

    assert set(triatom.K0_blocks) == {(0, 1), (1, -1), (1, 1)}
    assert triatom.K0_available is not None
    assert triatom.positive_K_available is not None
    assert triatom.K0_available.shape == (2, 2, 4)
    assert not np.any(triatom.K0_available[0, 1] & triatom.K0_available[1, 1])
    np.testing.assert_array_equal(
        triatom.K0_available[0, 1] | triatom.K0_available[1, 1],
        triatom.positive_K_available[1],
    )
    assert np.all(np.isfinite(triatom.Eint[1]))

    negative = build_ChannelBasis(ScattSystem(AtomSpec(), triatom, Jtot=1, system_parity=1), ChannelSpec(K_cut=0))
    positive = build_ChannelBasis(ScattSystem(AtomSpec(), triatom, Jtot=1, system_parity=-1), ChannelSpec(K_cut=0))
    negative_t = {channel.mis_Y.t for channel in negative if channel.mis_Y.j == 1}
    positive_t = {channel.mis_Y.t for channel in positive if channel.mis_Y.j == 1}
    assert negative_t == set(np.flatnonzero(triatom.K0_available[0, 1]))
    assert positive_t == set(np.flatnonzero(triatom.K0_available[1, 1]))

    diatom = ticc.DiatomBasis(
        rovib=RovibBasis(
            grids=np.array([1.4]),
            E_vj=np.array([[np.inf, 0.0]]),
            WF_vj=np.ones((1, 1, 2)),
        ),
        energy_zero=0.0,
    )
    system = ticc.build_ScattSystem(triatom, diatom, Jtot=1, system_parity=1)
    assert system.scattering_type is ticc.ScatteringType.TRIATOM_DIATOM
    assert isinstance(system.basis, ChannelBasis)
    basis = system.basis

    K0_t_by_j_couple = {
        j_couple: {channel.mis_X.t for channel in basis if channel.mis_X.j == 1 and channel.j_couple == j_couple and channel.K == 0}
        for j_couple in (0, 1, 2)
    }
    assert K0_t_by_j_couple[0] == set(np.flatnonzero(triatom.K0_available[0, 1]))
    assert K0_t_by_j_couple[1] == set(np.flatnonzero(triatom.K0_available[1, 1]))
    assert K0_t_by_j_couple[2] == set(np.flatnonzero(triatom.K0_available[0, 1]))

    target_t = int(np.flatnonzero(triatom.K0_available[1, 1])[0])
    ladder = tuple(
        index
        for index, channel in enumerate(basis)
        if channel.mis_X.j == 1 and channel.mis_X.t == target_t and channel.mis_Y.j == 1 and channel.j_couple == 1
    )
    hamiltonian = ticc.ScattHamiltonian(
        basis=basis,
        reduced_mass=1000.0,
        interaction=lambda R: np.zeros((basis.n_channel, basis.n_channel)),
    )
    centrifugal = hamiltonian.centrifugal(ladder)
    np.testing.assert_allclose(centrifugal, np.array([[4.0, -2.0 * np.sqrt(2.0)], [-2.0 * np.sqrt(2.0), 2.0]]), atol=1.0e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(centrifugal), [0.0, 6.0], atol=1.0e-14)


def _check_reduced_wigner_d_matches_reference_normalization_and_phase() -> None:
    cos_theta, weights = roots_legendre(8)
    theta = np.arccos(cos_theta)
    d_0 = np.asarray(norm_reduced_wigner_d(0, 0, 0, theta))
    d_1 = np.asarray(norm_reduced_wigner_d(1, 0, 0, theta))

    np.testing.assert_allclose(np.sum(weights * d_0**2), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(np.sum(weights * d_1**2), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(np.sum(weights * d_0 * d_1), 0.0, atol=1.0e-14)
    np.testing.assert_allclose(norm_reduced_wigner_d(1, 1, 0, np.pi / 2.0), -np.sqrt(3.0) / 2.0)


def _check_constant_potential_is_identity_for_atom_triatom_basis() -> None:
    triatom = make_triatom()
    system = ScattSystem(AtomSpec(), triatom, Jtot=1, system_parity=-1)
    basis = build_ChannelBasis(system, ChannelSpec())
    cos_theta_2, theta_weights_2 = roots_legendre(6)
    phi_grid, phi_weights = roots_legendre(8)
    phi = 0.5 * np.pi * (phi_grid + 1.0)
    phi_weights *= 0.5 * np.pi
    assert triatom.cos_theta is not None
    assert triatom.theta_weights is not None

    V_basis = vmat.prepare(
        basis,
        triatom,
        triatom.cos_theta,
        triatom.theta_weights,
        cos_theta_2,
        theta_weights_2,
        phi,
        phi_weights,
    )
    Vmat = contract(V_basis, np.full(V_basis.grid_shape, 1.75))

    assert V_basis.grid_shape == (1, 1, 6, 6, 8)
    np.testing.assert_allclose(Vmat, 1.75 * np.eye(basis.n_channel), atol=1.0e-13)


def _check_K0_grid_wavefunction_uses_fortran_adapted_positive_omega_basis() -> None:
    radial_1 = VibPODVR(grids=np.array([2.0]), energies=np.array([0.0]), wavefunctions=np.ones((1, 1)))
    radial_2 = VibPODVR(grids=np.array([2.2]), energies=np.array([0.0]), wavefunctions=np.ones((1, 1)))
    qn = np.array([[1, 1, 0, 0]], dtype=np.int64)
    block = TriatomBlock(j=1, K=0, qn=qn, coefficients=np.ones((1, 1)), t_indices=np.array([0], dtype=np.int64))
    triatom = TriatomBasis(
        Eint=np.array([[np.inf], [0.0]]),
        jmax=1,
        tmax=0,
        K0_available=np.array([[[False], [False]], [[False], [True]]]),
        positive_K_available=np.zeros((2, 1), dtype=bool),
        K0_blocks={(1, 1): block},
        radial_1=radial_1,
        radial_2=radial_2,
    )
    cos_theta_1, weight_theta_1 = roots_legendre(4)
    cos_theta_2, weight_theta_2 = roots_legendre(4)
    phi = np.array([0.3, 1.2])
    weight_phi = np.array([0.7, 0.9])

    real, imag = vmat._triatom_grid_wavefunction(
        triatom,
        1,
        0,
        0,
        cos_theta_1,
        weight_theta_1,
        cos_theta_2,
        weight_theta_2,
        phi,
        weight_phi,
        1,
    )

    internal = np.sqrt(weight_theta_1) * np.asarray(norm_YjK(1, 1, cos_theta_1))
    external = np.sqrt(weight_theta_2) * np.asarray(norm_reduced_wigner_d(1, 0, 1, np.arccos(cos_theta_2)))
    common = internal[:, None, None] * external[None, :, None] * np.sqrt(weight_phi)[None, None, :]
    np.testing.assert_allclose(real[0, 0], common * np.cos(phi)[None, None, :], atol=1.0e-15)
    np.testing.assert_allclose(imag[0, 0], common * np.sin(phi)[None, None, :], atol=1.0e-15)


def _check_atom_triatom_pes_grid_accepts_radial_batch() -> None:
    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        r_1, r_2, theta_1, theta_2, phi = coordinates
        return R + r_1 + 2.0 * r_2 + theta_1 + theta_2 + phi

    pes = PESWrapper(interaction=interaction)
    R = np.array([4.0, 5.0])
    grid = get_Vgrid_atom_triatom(
        pes,
        R,
        np.array([1.0, 2.0]),
        np.array([3.0]),
        np.array([0.1]),
        np.array([0.2, 0.3]),
        np.array([0.4]),
    )

    assert grid.shape == (2, 2, 1, 1, 2, 1)
    np.testing.assert_allclose(grid[1, 0, 0, 0, 1, 0], 5.0 + 1.0 + 6.0 + 0.1 + 0.3 + 0.4)


def _check_bast_to_cartesian_matches_reference_geometry() -> None:
    masses = np.array([1.0, 16.0, 2.0, 3.0, 5.0])
    coordinates = np.array(
        [
            [2.1, 2.3],
            [2.4, 2.2],
            [1.7, 1.2],
            [0.6, 1.1],
            [0.4, 2.0],
            [1.5, 1.8],
            [0.7, 1.3],
            [0.9, 0.2],
        ]
    )
    separation = 6.0
    cartesian = ticc.bast_to_cartesian(separation, coordinates, masses)

    assert cartesian.shape == (5, 3, 2)
    triatom_mf = ticc.radau_triatom_cartesian(coordinates[:3], masses[:3])
    for grid_index, (beta_X, gamma_X) in enumerate(zip(coordinates[3], coordinates[4], strict=True)):
        cos_beta, sin_beta = np.cos(beta_X), np.sin(beta_X)
        cos_gamma, sin_gamma = np.cos(gamma_X), np.sin(gamma_X)
        rotation = np.array(
            [
                [cos_beta * cos_gamma, -cos_beta * sin_gamma, sin_beta],
                [sin_gamma, cos_gamma, 0.0],
                [-sin_beta * cos_gamma, sin_beta * sin_gamma, cos_beta],
            ]
        )
        np.testing.assert_allclose(
            cartesian[:3, :, grid_index],
            triatom_mf[:, :, grid_index] @ rotation.T,
            atol=1.0e-14,
        )

    triatom_center = np.einsum("a,axg->xg", masses[:3], cartesian[:3]) / np.sum(masses[:3])
    diatom_center = np.einsum("a,axg->xg", masses[3:], cartesian[3:]) / np.sum(masses[3:])
    np.testing.assert_allclose(triatom_center, 0.0, atol=1.0e-15)
    np.testing.assert_allclose(diatom_center[:2], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(diatom_center[2], separation, atol=1.0e-15)

    diatom_vector = cartesian[4] - cartesian[3]
    expected_direction = np.stack(
        (
            np.cos(coordinates[6]) * np.sin(coordinates[7]),
            np.sin(coordinates[6]) * np.sin(coordinates[7]),
            np.cos(coordinates[7]),
        )
    )
    np.testing.assert_allclose(diatom_vector, coordinates[5] * expected_direction, atol=1.0e-15)

    callback_atom_order = (3, 4, 1, 0, 2)
    energy_scale = 0.25

    def cartesian_interaction(callback_coordinates: np.ndarray) -> np.ndarray:
        assert callback_coordinates.flags.f_contiguous
        return np.sum(callback_coordinates**2, axis=(0, 1))

    pes = ticc.as_triatom_diatom_cartesian_pes(
        cartesian_interaction,
        masses,
        atom_order=callback_atom_order,
        energy_scale=energy_scale,
    )
    expected = energy_scale * cartesian_interaction(np.asfortranarray(cartesian[np.asarray(callback_atom_order)]))
    np.testing.assert_allclose(pes.interaction(separation, coordinates), expected, atol=1.0e-15)
    radial_values = pes.interaction_many(np.array([separation, separation + 1.0]), coordinates)
    assert radial_values.shape == (2, coordinates.shape[1])
    np.testing.assert_allclose(radial_values[0], expected, atol=1.0e-15)


def _check_solve_atom_triatom_completes_minimal_exact_calculation() -> None:
    triatom = make_triatom()

    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        return np.zeros(coordinates.shape[1])

    system = ticc.build_ScattSystem(
        AtomSpec(),
        triatom,
        Jtot=0,
        system_parity=1,
        channel=ChannelSpec(E_Y_cut=0.005),
        potential=PESWrapper(interaction=interaction),
        reduced_mass=1000.0,
    )
    potential_grid = atom_triatom.prepare_potential(
        system,
        (4.0, 4.2),
        (0.05,),
        n_theta_2=4,
        n_phi=4,
    )
    result = ticc.solve(system, np.array([0.02]), potential_grid, ticc.Propagation())

    assert isinstance(result, ticc.ScatteringResult)
    assert result.basis.n_channel == 1
    assert result.Y_propagated.shape == (1, 1, 1)
    assert result.Smat[0].shape == (1, 1)
    assert np.all(np.isfinite(result.Smat))


def _check_triatom_diatom_projection_and_minimal_solve() -> None:
    triatom = make_triatom()
    diatom = ticc.DiatomBasis(
        rovib=RovibBasis(
            grids=np.array([1.4]),
            E_vj=np.array([[0.0]]),
            WF_vj=np.ones((1, 1, 1)),
        ),
        energy_zero=0.0,
    )

    def coordinate_potential(R: float, coordinates: np.ndarray) -> np.ndarray:
        r_1, r_2, theta, beta_X, gamma_X, r_3, alpha_Y, beta_Y = coordinates
        return R + r_1 + 2.0 * r_2 + theta + beta_X + gamma_X + r_3 + alpha_Y + beta_Y

    coordinate_grid = get_Vgrid_triatom_diatom(
        PESWrapper(interaction=coordinate_potential),
        np.array([4.0, 5.0]),
        np.array([1.0, 2.0]),
        np.array([3.0]),
        np.array([0.1]),
        np.array([0.2]),
        np.array([0.3, 0.4]),
        np.array([1.4]),
        np.array([0.5]),
        np.array([0.6]),
        workspace_memory_mb=0.01,
    )
    assert coordinate_grid.shape == (2, 2, 1, 1, 1, 2, 1, 1, 1)
    np.testing.assert_allclose(coordinate_grid[1, 0, 0, 0, 0, 1, 0, 0, 0], 5.0 + 1.0 + 6.0 + 0.1 + 0.2 + 0.4 + 1.4 + 0.5 + 0.6)

    channel = ChannelSpec(E_X_cut=0.005, E_Y_cut=0.005)
    constant_system = ticc.build_ScattSystem(
        triatom,
        diatom,
        Jtot=1,
        system_parity=-1,
        channel=ChannelSpec(E_X_cut=0.02, E_Y_cut=0.005),
        potential=PESWrapper(interaction=lambda R, coordinates: np.full(coordinates.shape[1], 1.75)),
        reduced_mass=1000.0,
    )
    hamiltonian = triatom_diatom.build_hamiltonian(
        constant_system,
        n_beta_X=3,
        n_gamma_X=4,
        n_alpha_Y=4,
        n_beta_Y=3,
        wavefunction_cutoff=0.0,
        contraction_memory_mb=0.1,
    )
    complete_matrix = hamiltonian.V(4.0)
    np.testing.assert_allclose(complete_matrix, 1.75 * np.eye(constant_system.n_channel), atol=1.0e-13)
    overlapping_blocks = ((0, 1), (1, 2))
    block_matrices = hamiltonian.V_blocks(np.array([4.0]), overlapping_blocks)
    for indices, block_matrix in zip(overlapping_blocks, block_matrices, strict=True):
        np.testing.assert_allclose(block_matrix[0], complete_matrix[np.ix_(indices, indices)], atol=1.0e-13)

    zero_system = ticc.build_ScattSystem(
        triatom,
        diatom,
        Jtot=0,
        system_parity=1,
        channel=channel,
        potential=PESWrapper(interaction=lambda R, coordinates: np.zeros(coordinates.shape[1])),
        reduced_mass=1000.0,
    )
    potential_grid = triatom_diatom.prepare_potential(
        zero_system,
        (4.0, 4.2),
        (0.05,),
        n_beta_X=3,
        n_gamma_X=4,
        n_alpha_Y=4,
        n_beta_Y=3,
        memory_mb=8.0,
    )
    result = ticc.solve(zero_system, np.array([0.02]), potential_grid, ticc.Propagation())
    assert isinstance(result, ticc.ScatteringResult)
    assert result.basis.n_channel == 1
    assert result.Y_propagated.shape == (1, 1, 1)
    assert np.all(np.isfinite(result.Smat))


def _check_triatom_diatom_rotation_matches_fortran_convention() -> None:
    radial = VibPODVR(grids=np.array([2.0]), energies=np.array([0.0]), wavefunctions=np.ones((1, 1)))
    cos_theta, theta_weights = roots_legendre(3)
    block = TriatomBlock(
        j=2,
        K=0,
        qn=np.array([[1, 1, 0, 0]], dtype=np.int64),
        coefficients=np.ones((1, 1)),
        t_indices=np.array([0], dtype=np.int64),
    )
    triatom = TriatomBasis(
        Eint=np.array([[np.inf], [np.inf], [0.0]]),
        jmax=2,
        tmax=0,
        K0_blocks={(2, 1): block},
        radial_1=radial,
        radial_2=radial,
        cos_theta=cos_theta,
        theta_weights=theta_weights,
    )
    diatom = ticc.DiatomBasis(
        rovib=RovibBasis(grids=np.array([1.4]), E_vj=np.array([[0.0]]), WF_vj=np.ones((1, 1, 1))),
        energy_zero=0.0,
    )
    state_X = MolInnerState(j=2, t=0, Eint=0.0)
    state_Y = MolInnerState(j=0, v=0, Eint=0.0)
    basis = ChannelBasis(
        channels=(Channel(state_X, state_Y, j_couple=2, K=0, E_int=0.0),),
        Jtot=0,
        system_parity=1,
    )
    cos_beta_X, beta_X_weights = roots_legendre(4)
    prepared = triatom_diatom_vmat.prepare(
        basis,
        triatom,
        diatom,
        cos_theta,
        theta_weights,
        cos_beta_X,
        beta_X_weights,
        np.array([0.2]),
        np.array([1.0]),
        np.array([0.3]),
        np.array([1.0]),
        np.array([0.4]),
        np.array([1.0]),
        wavefunction_cutoff=0.0,
    )
    beta_X = np.arccos(cos_beta_X)
    expected = np.sqrt(beta_X_weights) * norm_reduced_wigner_d(2, 0, 1, beta_X)
    np.testing.assert_allclose(prepared.rotation[(2, 0, 1)], expected, atol=1.0e-15)


def test_atom_triatom_basis_and_projection_formulas() -> None:
    _check_reduced_wigner_d_matches_reference_normalization_and_phase()
    _check_constant_potential_is_identity_for_atom_triatom_basis()
    _check_K0_grid_wavefunction_uses_fortran_adapted_positive_omega_basis()
    _check_atom_triatom_pes_grid_accepts_radial_batch()
    _check_bast_to_cartesian_matches_reference_geometry()


def test_atom_triatom_preparation_and_minimal_solve() -> None:
    _check_prepared_triatom_retains_both_K0_parities_with_shared_state_labels()
    _check_solve_atom_triatom_completes_minimal_exact_calculation()
    _check_triatom_diatom_projection_and_minimal_solve()
    _check_triatom_diatom_rotation_matches_fortran_convention()
