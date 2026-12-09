import numpy as np
from scipy import special

from pyticc.match import get_Smat, modified_bessel_IK_logD, modified_bessel_K_logD, riccati_bessel_jy, riccati_bessel_jy_scaled
from pyticc.propagation import propagate_logD


def _reference_matrices(
    energy: float,
    Rmatch: float,
    reduced_mass: float,
    E_int: np.ndarray,
    L: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    J = np.ones(E_int.size)
    N = np.ones(E_int.size)
    J_prime = np.empty(E_int.size)
    N_prime = np.empty(E_int.size)

    for index, threshold in enumerate(E_int):
        wave_number = np.sqrt(2.0 * reduced_mass * abs(energy - threshold))
        argument = wave_number * Rmatch
        if energy > threshold:
            j_value, n_value, j_derivative, n_derivative = riccati_bessel_jy(float(L[index]), argument)
            J[index] = j_value / np.sqrt(wave_number)
            N[index] = n_value / np.sqrt(wave_number)
            J_prime[index] = np.sqrt(wave_number) * j_derivative
            N_prime[index] = np.sqrt(wave_number) * n_derivative
        else:
            I_logD, K_logD = modified_bessel_IK_logD(float(L[index] + 0.5), argument)
            J_prime[index] = 0.5 / Rmatch + wave_number * I_logD
            N_prime[index] = 0.5 / Rmatch + wave_number * K_logD

    return np.diag(J), np.diag(N), np.diag(J_prime), np.diag(N_prime)


def _logD_from_reaction_matrix(J: np.ndarray, N: np.ndarray, J_prime: np.ndarray, N_prime: np.ndarray, Kmat: np.ndarray) -> np.ndarray:
    wavefunction = J + N @ Kmat
    derivative = J_prime + N_prime @ Kmat
    return derivative @ np.linalg.inv(wavefunction)


def test_get_Smat_free_single_channel_returns_identity() -> None:
    energy = 0.4
    Rmatch = 6.0
    reduced_mass = 2.0
    E_int = np.array([0.0])
    L = np.array([0.0])
    J, N, J_prime, N_prime = _reference_matrices(energy, Rmatch, reduced_mass, E_int, L)
    Ymat = _logD_from_reaction_matrix(J, N, J_prime, N_prime, np.zeros((1, 1)))

    (Smat,) = get_Smat(Ymat[None, :, :], Rmatch, [energy], reduced_mass, E_int, L)

    np.testing.assert_allclose(Smat, np.eye(1), rtol=1.0e-13, atol=1.0e-13)

    for ell, match_distance in [(150.0, 1.0), (200.3, 1.0), (1000.0, 100.0), (2000.0, 0.01)]:
        cj, _, dj, _, _, _ = riccati_bessel_jy_scaled(ell, match_distance)
        (Smat,) = get_Smat(np.array([[[dj / cj]]]), match_distance, [0.5], 1.0, [0.0], [ell])
        np.testing.assert_allclose(Smat, np.eye(1), atol=1e-14)

    # Pure irregular l=0 reference has Y=-tan(kR), infinite K, and S=-1.
    (Smat,) = get_Smat(np.array([[[-np.tan(1.0)]]]), 1.0, [0.5], 1.0, [0.0], [0.0])
    np.testing.assert_allclose(Smat, [[-1.0]], atol=2e-14)


def test_free_single_channel_propagation_and_matching_returns_identity() -> None:
    energy = 0.2
    reduced_mass = 2.0
    wave_number = np.sqrt(2.0 * reduced_mass * energy)
    R_start = 1.1
    Rmatch = 2.1
    half_steps = np.full(5, 0.1)
    W_base = np.zeros((5, 1, 1))
    Y_initial = np.array([[[wave_number / np.tan(wave_number * R_start)]]])

    Y_final = propagate_logD(
        Y_initial,
        np.array([energy]),
        reduced_mass,
        half_steps,
        W_base,
        W_base,
        W_base,
    )
    (Smat,) = get_Smat(Y_final, Rmatch, [energy], reduced_mass, [0.0], [0.0])

    np.testing.assert_allclose(Smat, np.eye(1), rtol=1.0e-12, atol=1.0e-12)


def test_get_Smat_real_open_channel_reaction_matrix_is_unitary() -> None:
    energy = 0.5
    Rmatch = 7.0
    reduced_mass = 2.0
    E_int = np.array([0.0, 0.1])
    L = np.array([0.0, 1.3])
    reaction_matrix = np.array([[0.2, 0.07], [0.07, -0.1]])
    J, N, J_prime, N_prime = _reference_matrices(energy, Rmatch, reduced_mass, E_int, L)
    Ymat = _logD_from_reaction_matrix(J, N, J_prime, N_prime, reaction_matrix)

    (Smat,) = get_Smat(Ymat[None, :, :], Rmatch, [energy], reduced_mass, E_int, L)
    identity = np.eye(2)
    expected = np.linalg.solve(identity + 1.0j * reaction_matrix, identity - 1.0j * reaction_matrix)

    np.testing.assert_allclose(Smat, expected, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(Smat.conj().T @ Smat, identity, rtol=1.0e-12, atol=1.0e-12)


def test_get_Smat_transforms_each_propagated_matrix_before_matching() -> None:
    energies = np.array([0.4, 0.6])
    Rmatch = 7.0
    reduced_mass = 2.0
    E_int = np.array([0.0, 0.1])
    L = np.array([0.0, 1.0])
    angle = 0.31
    transform = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    propagated = np.array([[[0.5, 0.03], [0.03, 0.8]], [[0.6, -0.04], [-0.04, 0.9]]])
    asymptotic = np.einsum("ia,eij,jb->eab", transform, propagated, transform)

    expected = get_Smat(asymptotic, Rmatch, energies, reduced_mass, E_int, L)
    actual = get_Smat(propagated, Rmatch, energies, reduced_mass, E_int, L, transform=transform)

    for actual_matrix, expected_matrix in zip(actual, expected, strict=True):
        np.testing.assert_allclose(actual_matrix, expected_matrix, rtol=1.0e-13, atol=1.0e-13)


def test_get_Smat_includes_closed_channels_before_extracting_open_block() -> None:
    energy = 0.2
    Rmatch = 8.0
    reduced_mass = 3.0
    E_int = np.array([0.0, 0.5])
    L = np.array([0.0, 1.2])
    reaction_matrix = np.array([[0.25, 0.08], [0.08, -0.3]])
    J, N, J_prime, N_prime = _reference_matrices(energy, Rmatch, reduced_mass, E_int, L)
    Ymat = _logD_from_reaction_matrix(J, N, J_prime, N_prime, reaction_matrix)

    (Smat,) = get_Smat(Ymat[None, :, :], Rmatch, [energy], reduced_mass, E_int, L)
    expected = (1.0 - 0.25j) / (1.0 + 0.25j)

    assert Smat.shape == (1, 1)
    np.testing.assert_allclose(Smat[0, 0], expected, rtol=1.0e-12, atol=1.0e-12)


def test_closed_channel_elimination_matches_full_reaction_matrix() -> None:
    energy = 0.3
    Rmatch = 9.0
    reduced_mass = 2.5
    E_int = np.array([0.0, 0.12, 0.55, 1.1])
    L = np.array([0.0, 1.0, 2.3, 4.2])
    Ymat = np.array(
        [
            [0.4, 0.03, 0.08, -0.02],
            [0.03, -0.2, 0.04, 0.06],
            [0.08, 0.04, -1.1, 0.05],
            [-0.02, 0.06, 0.05, -1.4],
        ]
    )
    J, N, J_prime, N_prime = _reference_matrices(energy, Rmatch, reduced_mass, E_int, L)
    reaction_full = -np.linalg.solve(Ymat @ N - N_prime, Ymat @ J - J_prime)
    reaction_open = reaction_full[:2, :2]
    identity = np.eye(2)
    expected = np.linalg.solve(identity + 1.0j * reaction_open, identity - 1.0j * reaction_open)

    (Smat,) = get_Smat(Ymat[None, :, :], Rmatch, [energy], reduced_mass, E_int, L)

    np.testing.assert_allclose(Smat, expected, rtol=2.0e-13, atol=2.0e-13)


def test_reference_functions_remain_accurate_at_large_argument_and_order() -> None:
    combined_K_logD = modified_bessel_IK_logD(48.5, 2500.0)[1]
    decay_K_logD = modified_bessel_K_logD(48.5, 2500.0)

    assert np.isfinite(decay_K_logD)
    np.testing.assert_allclose(decay_K_logD, combined_K_logD, rtol=1.0e-14, atol=1.0e-14)

    for ell in [0.0, 1.3, 20.0, 100.0]:
        for x in [0.1, 10.0, 100.0, 150.0]:
            cj, cy, dj, dy, sj, sy = riccati_bessel_jy_scaled(ell, x)
            nu = ell + 0.5
            scale = np.sqrt(np.pi * x / 2.0)
            expected = scale * np.array(
                [
                    special.jv(nu, x),
                    special.yv(nu, x),
                    special.jvp(nu, x) + special.jv(nu, x) / (2 * x),
                    special.yvp(nu, x) + special.yv(nu, x) / (2 * x),
                ]
            )
            actual = np.array([cj * np.exp(sj), cy * np.exp(sy), dj * np.exp(sj), dy * np.exp(sy)])
            np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=0.0)
            np.testing.assert_allclose(cj * cj + dj * dj, 1.0, atol=3e-16)
            np.testing.assert_allclose(cy * cy + dy * dy, 1.0, atol=3e-16)

    # Reference logarithms and ratios were evaluated independently with 80-digit arithmetic.
    references = [
        (200.3, 1.0, -1006.4336346651025, 1000.4381904977832, 201.29752228417047, -200.2974974817465, 200.80247768555835, -200.8025024867519),
        (1000.0, 100.0, -2001.5744114754408, 1998.5831994532331, 9.9599499502643275, -9.9498490420097343, 10.054801411940048, -10.054900323977454),
        (2000.0, 0.01, -23811.68567474452, 23798.786204949688, 200099.99999750187, -199999.99999749937, 200050.00000249812, -200050.00000250062),
    ]
    for ell, x, log_j, log_y, j_logD, y_logD, I_logD, K_logD in references:
        cj, cy, dj, dy, sj, sy = riccati_bessel_jy_scaled(ell, x)
        np.testing.assert_allclose([sj + np.log(abs(cj)), sy + np.log(abs(cy))], [log_j, log_y], rtol=0.0, atol=2e-10)
        np.testing.assert_allclose([dj / cj, dy / cy], [j_logD, y_logD], rtol=3e-14)
        np.testing.assert_allclose(np.log(cj * dy - dj * cy) + sj + sy, 0.0, atol=1e-11)
        np.testing.assert_allclose(modified_bessel_IK_logD(ell + 0.5, x), [I_logD, K_logD], rtol=3e-14)


def test_get_Smat_complex_capture_boundary_is_nonunitary() -> None:
    energy = 0.4
    Rmatch = 6.0
    reduced_mass = 2.0
    E_int = np.array([0.0])
    L = np.array([0.0])
    reaction_matrix = np.array([[-0.2j]])
    J, N, J_prime, N_prime = _reference_matrices(energy, Rmatch, reduced_mass, E_int, L)
    Ymat = _logD_from_reaction_matrix(J, N, J_prime, N_prime, reaction_matrix)

    (Smat,) = get_Smat(Ymat[None, :, :], Rmatch, [energy], reduced_mass, E_int, L)

    np.testing.assert_allclose(Smat[0, 0], 2.0 / 3.0, rtol=1.0e-12, atol=1.0e-12)
    assert abs(Smat[0, 0]) < 1.0

    for capture in [False, True]:
        for high_channel_closed in [False, True]:
            absorption = 1.0j if capture else 0.0
            Ymat = np.array([[0.4 - 0.2 * absorption, 0.7], [0.7, 201.0 - 0.3 * absorption]])
            ell = 1000.0 if high_channel_closed else 200.0
            gamma = -1000.0005002499997 if high_channel_closed else -199.99749371851355
            effective_Y = Ymat[0, 0] - Ymat[0, 1] ** 2 / (Ymat[1, 1] - gamma)
            K = -(effective_Y * np.sin(1.0) - np.cos(1.0)) / (-effective_Y * np.cos(1.0) - np.sin(1.0))
            expected = (1.0 - 1.0j * K) / (1.0 + 1.0j * K)
            thresholds = [0.0, 1.0 if high_channel_closed else 0.0]

            (Smat,) = get_Smat(Ymat[None, :, :], 1.0, [0.5], 1.0, thresholds, [0.0, ell])

            assert Smat.shape == ((1, 1) if high_channel_closed else (2, 2))
            np.testing.assert_allclose(Smat[0, 0], expected, atol=3e-14)
            np.testing.assert_allclose(Smat, Smat.T, atol=3e-14)
            if capture:
                assert 0.49 < 1.0 - np.sum(abs(Smat[:, 0]) ** 2) < 0.51
            else:
                np.testing.assert_allclose(Smat.conj().T @ Smat, np.eye(Smat.shape[0]), atol=3e-14)
