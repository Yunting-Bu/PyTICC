import numpy as np
import pytest

from pyticc.basis.delves import DelvesBasis, build_delves_qns
from pyticc.matrix.delves.overlap import get_sector_overlap_delves, get_sector_transform_delves
from pyticc.matrix.delves.surface import get_delves_reference_basis, get_surface_matrices_delves, solve_surface_delves
from pyticc.pes.total import TotalPES
from pyticc.scattering.reactive.delves import DelvesHamiltonian, DelvesSurface


def make_basis(Jtot: int, parity: int, exchange: int, K_cut: int) -> DelvesBasis:
    mass = (2.0, 2.0, 2.0) if exchange else (2.0, 3.0, 5.0)
    angular_qns = build_delves_qns(mass, Jtot, parity, exchange, 3, K_cut)
    qns = tuple((a, v, j, K) for a, j, K in angular_qns if j != 2 for v in range(1 + j % 2))
    return DelvesBasis(
        mass=mass,
        Jtot=Jtot,
        system_parity=parity,
        exchange_parity=exchange,
        jmax=3,
        K_cut=K_cut,
        E_max=2.0,
        rho_min=2.0,
        scaled_r_max=5.0,
        n_sine=4,
        n_vib_quad=35,
        n_gamma_quad=36,
        angular_qns=angular_qns,
        qns=qns,
        energies=np.zeros(len(qns)),
        s_coefficients=np.zeros((4, len(qns))),
    )


def potential() -> TotalPES:
    return TotalPES(lambda bonds: 0.01 * bonds[0] + 0.02 * bonds[1] + 0.03 * bonds[2])


@pytest.mark.parametrize(
    "Jtot,parity,exchange,K_cut",
    [(0, 1, 0, 0), (1, -1, 0, 1), (1, 1, 0, 1), (2, 1, 0, 0), (1, -1, 1, 1), (1, -1, -1, 1)],
)
@pytest.mark.parametrize("rho", [3.0, 7.0])
def test_direct_channel_HS_equal_primitive_projection(Jtot: int, parity: int, exchange: int, K_cut: int, rho: float) -> None:
    basis = make_basis(Jtot, parity, exchange, K_cut)
    pes = potential()
    B, energies = get_delves_reference_basis(basis, pes, rho, asymptotic=False)
    primitive_H, primitive_S = get_surface_matrices_delves(basis, pes, rho)

    H, S = get_surface_matrices_delves(basis, pes, rho, coefficients=B, reference_energies=energies)

    assert H.shape == S.shape == (basis.n_channel, basis.n_channel)
    np.testing.assert_allclose(H, B.T @ primitive_H @ B, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(S, B.T @ primitive_S @ B, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("exchange", [0, -1, 1])
@pytest.mark.parametrize("radii", [(7.0, 7.0), (6.5, 7.0), (7.0, 6.5)])
def test_direct_channel_and_surface_overlaps_equal_primitive_projection(exchange: int, radii: tuple[float, float]) -> None:
    basis = make_basis(1, -1, exchange, 1)
    pes = potential()
    rho_a, rho_b = radii
    B_a, _ = get_delves_reference_basis(basis, pes, rho_a, asymptotic=False)
    B_b, _ = get_delves_reference_basis(basis, pes, rho_b, asymptotic=True)
    primitive = get_sector_overlap_delves(basis, rho_a, rho_b)
    expected = B_a.T @ primitive @ B_b

    channel_overlap = get_sector_overlap_delves(basis, rho_a, rho_b, coefficients_a=B_a, coefficients_b=B_b)

    np.testing.assert_allclose(channel_overlap, expected, rtol=2e-13, atol=2e-13)
    rng = np.random.default_rng(31)
    D_a = rng.normal(size=(basis.n_channel, 5))
    D_b = rng.normal(size=(basis.n_channel, 3))
    actual = get_sector_transform_delves(
        basis,
        rho_a,
        B_a @ D_a,
        rho_b,
        B_b @ D_b,
        reference_a=B_a,
        reference_b=B_b,
    )
    np.testing.assert_allclose(actual, D_a.T @ expected @ D_b, rtol=3e-13, atol=3e-13)


def test_prepared_surface_and_transform_do_not_use_primitive_assembly(monkeypatch: pytest.MonkeyPatch) -> None:
    import pyticc.matrix.delves.overlap as overlap_module
    import pyticc.matrix.delves.surface as surface_module

    basis = make_basis(1, -1, 1, 1)
    hamiltonian = DelvesHamiltonian(basis, potential())

    def reject_primitive(*args, **kwargs):
        raise AssertionError("prepared surface attempted primitive Hamiltonian assembly")

    original_overlap = overlap_module.get_sector_overlap_delves

    def require_contracted_overlap(*args, **kwargs):
        assert kwargs.get("coefficients_a") is not None
        assert kwargs.get("coefficients_b") is not None
        return original_overlap(*args, **kwargs)

    monkeypatch.setattr(surface_module, "_get_Hmat_delves_grid", reject_primitive)
    monkeypatch.setattr(overlap_module, "get_sector_overlap_delves", require_contracted_overlap)
    surface_a = hamiltonian.surface(6.5)
    surface_b = hamiltonian.surface(7.0)
    transform = hamiltonian.transform(surface_a, surface_b)

    assert surface_a.reference_coefficients is not None
    assert transform.shape == (surface_a.energies.size, surface_b.energies.size)
    assert np.all(np.isfinite(transform))


def test_direct_surface_spectrum_and_metric_equal_dense_reference() -> None:
    basis = make_basis(1, -1, 1, 1)
    pes = potential()
    rho = 6.8
    B, _ = get_delves_reference_basis(basis, pes, rho, asymptotic=False)
    H, S = get_surface_matrices_delves(basis, pes, rho)
    expected, D, sigma = solve_surface_delves(B.T @ H @ B, B.T @ S @ B)
    old = DelvesSurface(rho, expected, B @ D, sigma)

    actual = DelvesHamiltonian(basis, pes).surface(rho)

    np.testing.assert_allclose(actual.energies, old.energies, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(actual.overlap_eigenvalues, old.overlap_eigenvalues, atol=2e-13)
    np.testing.assert_allclose(actual.coefficients.T @ S @ actual.coefficients, np.eye(expected.size), atol=2e-11)


def test_direct_surface_validates_reference_pair() -> None:
    basis = make_basis(0, 1, 0, 0)
    pes = potential()
    B, energies = get_delves_reference_basis(basis, pes, 7.0, asymptotic=False)
    with pytest.raises(ValueError, match="together"):
        get_surface_matrices_delves(basis, pes, 7.0, coefficients=B)
    with pytest.raises(ValueError, match="reference_energies"):
        get_surface_matrices_delves(basis, pes, 7.0, coefficients=B, reference_energies=energies[:-1])


@pytest.mark.parametrize("Jtot,parity,exchange,K_cut,jmax", [(0, 1, 0, 0, 3), (1, -1, 1, 1, 3), (1, 1, -1, 1, 3), (2, 1, 0, 0, 3), (0, 1, 0, 0, 120)])
def test_batched_integrals_equal_scalar_channel_pairs(
    monkeypatch: pytest.MonkeyPatch,
    Jtot: int,
    parity: int,
    exchange: int,
    K_cut: int,
    jmax: int,
) -> None:
    from dataclasses import replace

    import pyticc.matrix.delves.coupling as coupling_module
    import pyticc.matrix.delves.overlap as overlap_module

    basis = replace(make_basis(Jtot, parity, exchange, K_cut), n_vib_quad=71, n_gamma_quad=72)
    if jmax > 3:
        angular = build_delves_qns(basis.mass, Jtot, parity, exchange, jmax, K_cut)
        qns = tuple((a, v, j, K) for a, j, K in angular if j in (0, 60, 120) for v in range(2))
        basis = replace(
            basis,
            jmax=jmax,
            angular_qns=angular,
            qns=qns,
            energies=np.zeros(len(qns)),
            s_coefficients=np.zeros((basis.n_sine, len(qns))),
            n_gamma_quad=252,
        )
    pes = potential()
    B_a, energies = get_delves_reference_basis(basis, pes, 3.0, asymptotic=False)
    B_b, _ = get_delves_reference_basis(basis, pes, 7.0, asymptotic=True)
    H, S = get_surface_matrices_delves(basis, pes, 3.0, coefficients=B_a, reference_energies=energies)
    P = get_sector_overlap_delves(basis, 3.0, 7.0, coefficients_a=B_a, coefficients_b=B_b)

    monkeypatch.setattr(coupling_module, "_channel_groups", lambda blocks: None)
    monkeypatch.setattr(overlap_module, "_channel_groups", lambda blocks: None)
    expected_H, expected_S = get_surface_matrices_delves(basis, pes, 3.0, coefficients=B_a, reference_energies=energies)
    expected_P = get_sector_overlap_delves(basis, 3.0, 7.0, coefficients_a=B_a, coefficients_b=B_b)

    np.testing.assert_allclose(H, expected_H, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(S, expected_S, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(P, expected_P, rtol=2e-13, atol=2e-13)
