from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.basis.podvr import VibPODVR
from pyticc.fine_structure import FSConstants, build_fs_diatom_diatom_channels, build_fs_monomer_basis
from pyticc.match.asymptotic import get_Bmat_FS_DiatomDiatom_BF_to_SF
from pyticc.matrix.interaction import fs_diatom_diatom_spin as fs_potential
from pyticc.pes import get_spin_resolved_grid_diatom_diatom, load_pi_sigma_pes
from pyticc.pes.pi_sigma import _angular_term, _read_expansion
from tests.pi_sigma_reference import bf_term_matrix, sf_term_matrix


def _write_terms(path: Path, terms: tuple[tuple[int, int, int, bool], ...], coefficients: tuple[float, ...] | None = None) -> Path:
    lines = ["4", "4 5 6 8", str(len(terms))]
    values = (1.0,) * len(terms) if coefficients is None else coefficients
    for (lx, ly, ell, diagonal), value in zip(terms, values, strict=True):
        lines.extend([f"{lx} {ly} {ell} {'T' if diagonal else 'F'}", " ".join([str(value)] * 4)])
    path.write_text("\n".join(lines) + "\n")
    return path


def test_coupled_angular_functions_have_independent_elementary_limits() -> None:
    theta = np.array([0.2, 0.9, 1.8])
    for rank, expected in ((0, np.ones(3)), (1, np.cos(theta)), (2, (3 * np.cos(theta) ** 2 - 1) / 2)):
        np.testing.assert_allclose(_angular_term(rank, 0, rank, 0, theta, theta, theta), expected, atol=5e-16)
    np.testing.assert_allclose(_angular_term(2, 0, 2, 2, theta, theta, theta), np.sqrt(3 / 8) * np.sin(theta) ** 2, atol=5e-16)


@pytest.mark.parametrize("P", [-1, 1])
def test_B_F_terms_match_analytic_3j_integrals_and_even_sum_hibridon_sf_formula(tmp_path: Path, P: int) -> None:
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    no = build_fs_monomer_basis(vib, (1, 3), 2, 1, FSConstants(A=0.01, B=0.001))
    h2 = build_fs_monomer_basis(vib, (2,), 0, 0, FSConstants(B=0.002))
    basis = build_fs_diatom_diatom_channels(no, h2, 1, P)
    B, orders = get_Bmat_FS_DiatomDiatom_BF_to_SF(basis)
    x, wx = gauss_legendre_dvr(-1, 1, 10)
    phi, wp = gauss_legendre_dvr(0, np.pi, 28)
    theta = np.arccos(x)
    terms = (
        (0, 0, 0, True),
        (1, 0, 1, True),
        (0, 2, 2, True),
        (1, 2, 3, True),
        (2, 2, 0, True),
        (2, 0, 2, False),
        (2, 2, 0, False),
        (2, 2, 1, False),
        (2, 2, 2, False),
        (2, 2, 3, False),
        (2, 2, 4, False),
        (3, 2, 4, False),
    )
    prepared = fs_potential.prepare(
        basis, (1,), load_pi_sigma_pes(_write_terms(tmp_path / "metadata.dat", terms)).orbital_states, theta, wx, theta, wx, phi, wp
    )
    negative = replace(basis, channels=tuple(replace(channel, two_K=-channel.two_K) for channel in basis))
    negative_prepared = fs_potential.prepare(negative, (1,), prepared.orbital_states, theta, wx, theta, wx, phi, wp)
    phases = np.asarray(
        [
            P * no.blocks[channel.block_X].parity * h2.blocks[channel.block_Y].parity * (-1) ** ((channel.two_j12 - basis.two_J) // 2)
            for channel in basis
        ]
    )
    numerical, references = [], []
    for index, term in enumerate(terms):
        pes = load_pi_sigma_pes(_write_terms(tmp_path / f"term{index}.dat", (term,)), coefficient_unit="au")
        grid = get_spin_resolved_grid_diatom_diatom(pes, 5, vib.grids, vib.grids, theta, theta, phi)
        matrix_bf = fs_potential.contract(prepared, grid)
        np.testing.assert_allclose(fs_potential.contract(negative_prepared, grid), phases[:, None] * matrix_bf * phases[None], atol=4e-13)
        analytic = bf_term_matrix(basis, *term)
        np.testing.assert_allclose(matrix_bf, analytic, atol=4e-13, err_msg=f"analytic term={term}")
        if sum(term[:3]) % 2 == 0:
            matrix = B.T @ matrix_bf @ B
            reference = sf_term_matrix(basis, orders, *term)
            np.testing.assert_allclose(np.abs(matrix), np.abs(reference), atol=4e-13, err_msg=f"Hibridon term={term}")
            np.testing.assert_allclose(np.linalg.eigvalsh(matrix), np.linalg.eigvalsh(reference), atol=5e-13, err_msg=f"Hibridon term={term}")
            numerical.append(matrix)
            references.append(reference)
    weights = np.random.default_rng(20261019).normal(size=len(numerical))
    np.testing.assert_allclose(
        np.linalg.eigvalsh(np.einsum("t,tij->ij", weights, numerical)), np.linalg.eigvalsh(np.einsum("t,tij->ij", weights, references)), atol=1e-12
    )


def test_reader_rejects_truncated_invalid_or_duplicate_expansions(tmp_path: Path) -> None:
    path = tmp_path / "bad.dat"
    for text in ("4\n4 5 6", "4\n4 5 6 8\n0", "4\n4 5 6 8\n1\n0 0 0 X\n1 1 1 1"):
        path.write_text(text)
        with pytest.raises(ValueError):
            _read_expansion(path)
    _write_terms(path, ((0, 0, 0, True), (0, 0, 0, True)))
    with pytest.raises(ValueError, match="unique"):
        _read_expansion(path)


def test_loader_preserves_complex_off_diagonal_reflection_and_rejects_extrapolation(tmp_path: Path) -> None:
    pes = load_pi_sigma_pes(_write_terms(tmp_path / "test.dat", ((0, 0, 0, True), (2, 2, 1, False))), coefficient_unit="au")
    geometry = np.array([[2.175], [1.4], [0.7], [1.1], [0.6]])
    values = pes.interaction(5, geometry)
    assert abs(values[0, 0, 1, 0].imag) > 0.01
    np.testing.assert_array_equal(values, values.conj().swapaxes(-1, -2))
    reflected = geometry.copy()
    reflected[4] *= -1
    np.testing.assert_allclose(pes.interaction(5, reflected), values[..., ::-1, ::-1], atol=1e-15)
    batch = pes.interaction_many(np.array([4.5, 5.5]), geometry)
    np.testing.assert_allclose(batch, np.stack([values, values]), atol=5e-16)
    with pytest.raises(ValueError):
        pes.interaction(3, geometry)
