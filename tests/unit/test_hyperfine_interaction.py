from dataclasses import replace

import jax
import numpy as np
import pytest
from sympy import Rational
from sympy.physics.wigner import wigner_9j

from pyticc.basis.angle import clebsch_gordan_half, gauss_legendre_dvr, norm_reduced_wigner_d_half
from pyticc.basis.podvr import VibPODVR
from pyticc.fine_structure import FSConstants, build_fs_diatom_diatom_channels, build_fs_monomer_basis
from pyticc.hyperfine_structure import HFSConstants, NuclearSpinSpec, build_hfs_diatom_diatom_channels, build_hfs_monomer_basis
from pyticc.match import get_Bmat_HFS_DiatomDiatom_BF_to_SF
from pyticc.matrix.interaction import fs_diatom_diatom as fs_scalar
from pyticc.matrix.interaction import fs_diatom_diatom_spin as fs_electronic
from pyticc.matrix.interaction import hfs_diatom_diatom as hfs
from pyticc.matrix.interaction.hfs_angular import _angular_amplitudes
from pyticc.pes import orbital_product_states
from tests.hyperfine_models import h2_monomer, no_monomer


def _quadrature(n_theta: int = 6, n_phi: int = 16) -> tuple[np.ndarray, ...]:
    x, w = gauss_legendre_dvr(-1, 1, n_theta)
    phi, wp = gauss_legendre_dvr(0, np.pi, n_phi)
    return np.arccos(x), w, np.arccos(x), w, phi, wp


def _fs(two_j=(1, 3), two_S=1, two_lambda_abs=2):
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    return build_fs_monomer_basis(vib, two_j, two_lambda_abs, two_S, FSConstants(A=0.01, B=0.001))


@pytest.mark.parametrize(
    "quantum",
    [(1, 1, 2, 1, 2, 0, 2, 0, 1, 1), (3, 1, 2, 3, 2, 0, 2, 4, 5, 3), (2, 0, 1, 3, 1, 1, 1, 2, 3, 1), (0, 0, 2, 2, 0, 0, 2, 2, 0, 0)],
)
def test_9j_angular_recoupling_matches_independent_three_cg_construction(quantum: tuple[int, ...]) -> None:
    jx, ox, ix, fx, jy, oy, iy, fy, f12, K = quantum
    theta_X, wx, theta_Y, wy, phi, wp = quadrature = _quadrature(3, 5)
    actual = _angular_amplitudes(*quantum, quadrature, {})
    for mxI in range(-ix, ix + 1, 2):
        for myI in range(-iy, iy + 1, 2):
            expected = np.zeros((3, 3, 5), dtype=np.complex128)
            for mxj in range(-jx, jx + 1, 2):
                myj = K - mxI - myI - mxj
                if abs(myj) > jy or (jy - myj) % 2:
                    continue
                mx, my = mxj + mxI, myj + myI
                if abs(mx) > fx or abs(my) > fy:
                    continue
                coefficient = clebsch_gordan_half(jx, mxj, ix, mxI, fx) * clebsch_gordan_half(jy, myj, iy, myI, fy)
                coefficient *= clebsch_gordan_half(fx, mx, fy, my, f12)
                dx = np.sqrt(wx) * norm_reduced_wigner_d_half(jx, mxj, ox, theta_X)
                dy = np.sqrt(wy) * norm_reduced_wigner_d_half(jy, myj, oy, theta_Y)
                expected += coefficient * dx[:, None, None] * dy[None, :, None] * np.sqrt(wp)[None, None] * np.exp(0.5j * mxj * phi)[None, None]
            np.testing.assert_allclose(actual.get((mxI, myI), np.zeros_like(expected)), expected, atol=5e-16, rtol=1e-14)


@pytest.mark.parametrize("P", [-1, 1])
@pytest.mark.parametrize("electronic", [False, True])
def test_zero_nuclear_spin_reproduces_existing_full_fs_pes_matrix(P: int, electronic: bool) -> None:
    left, right = _fs(), _fs((0, 2), 0, 0)
    hx = build_hfs_monomer_basis(left, NuclearSpinSpec((0, 0)), HFSConstants())
    hy = build_hfs_monomer_basis(right, NuclearSpinSpec((0, 0)), HFSConstants())
    basis = build_hfs_diatom_diatom_channels(hx, hy, 3, P)
    old_basis = build_fs_diatom_diatom_channels(left, right, 3, P)
    quadrature = _quadrature()
    options = dict(two_total_spins=(1,), orbital_states=orbital_product_states(2, 0)) if electronic else {}
    prepared = hfs.prepare(basis, *quadrature, **options)
    shape = prepared.grid_shape
    tx, _, ty, _, phi, _ = quadrature
    values = np.broadcast_to((1 + 0.2 * np.cos(tx)[:, None, None] + 0.1 * np.cos(ty)[None, :, None] ** 2) * np.ones((1, 1, phi.size)), shape)
    if electronic:
        full = values[..., None, None, None] * np.eye(2)[None, :, :]
        full = full.astype(np.complex128)
        off = np.broadcast_to(0.05 * np.sin(tx)[:, None, None] ** 2 * (1 + 0.2j * np.sin(phi)[None, None, :]), shape)
        full[..., 0, 1, 0], full[..., 0, 0, 1] = off, off.conj()
        values = full
        old_prepared = fs_electronic.prepare(old_basis, (1,), orbital_product_states(2, 0), *quadrature)
        reference = fs_electronic.contract(old_prepared, values)
    else:
        reference = fs_scalar.contract(fs_scalar.prepare(old_basis, *quadrature), values)
    lookup = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_j12, c.two_K): i for i, c in enumerate(old_basis)}
    indices = [lookup[(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_f12, c.two_K)] for c in basis]
    actual = hfs.contract(prepared, values)
    np.testing.assert_allclose(actual, reference[np.ix_(indices, indices)], atol=2e-15, rtol=2e-14)
    selected = (len(basis) - 1, 0)
    batched = np.stack((values, 2 * values))
    np.testing.assert_allclose(
        hfs.contract(prepared, batched, selected), np.stack((actual[np.ix_(selected, selected)], 2 * actual[np.ix_(selected, selected)])), atol=3e-15
    )
    device = jax.devices("cpu")[0]
    on_device = hfs.contract_device(prepared, hfs.device_basis(prepared, device), batched, device, selected)
    np.testing.assert_allclose(np.asarray(on_device), hfs.contract(prepared, batched, selected), atol=3e-15)


@pytest.mark.parametrize("P", [-1, 1])
@pytest.mark.parametrize("electronic", [False, True])
def test_noh2_constant_potential_is_identity_with_both_h2_nuclear_sectors(P: int, electronic: bool) -> None:
    basis = build_hfs_diatom_diatom_channels(no_monomer(), h2_monomer(), 1, P, E_X_cut=4e-5, E_Y_cut=0.002)
    options = dict(two_total_spins=(1,), orbital_states=orbital_product_states(2, 0)) if electronic else {}
    prepared = hfs.prepare(basis, *_quadrature(6, 20), **options)
    values = np.broadcast_to(np.eye(2)[None], (*prepared.grid_shape, 1, 2, 2)) if electronic else np.ones(prepared.grid_shape)
    np.testing.assert_allclose(hfs.contract(prepared, values), np.eye(len(basis)), atol=3e-14, rtol=0)


def test_electronic_spin_surfaces_match_independent_9j_singlet_triplet_matrix() -> None:
    fs = _fs((1,), 1, 0)
    fs = replace(fs, blocks=tuple(block for block in fs.blocks if block.parity == 1))
    monomer = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 0)), HFSConstants())
    basis = build_hfs_diatom_diatom_channels(monomer, monomer, 0, 1)
    prepared = hfs.prepare(basis, *_quadrature(), two_total_spins=(0, 2), orbital_states=orbital_product_states(0, 0))
    values = np.empty((*prepared.grid_shape, 2, 1, 1))
    values[..., 0, 0, 0], values[..., 1, 0, 0] = 1, 3
    B, ell = get_Bmat_HFS_DiatomDiatom_BF_to_SF(basis)
    actual = B.T @ hfs.contract(prepared, values) @ B
    selected = [i for i, orbital in enumerate(ell) if orbital == 0]
    recoupling = np.zeros((len(selected), 2))
    for row, index in enumerate(selected):
        channel = basis[index]
        fx, fy = monomer.blocks[channel.block_X].two_f, monomer.blocks[channel.block_Y].two_f
        for spin in (0, 1):
            recoupling[row, spin] = (
                np.sqrt((fx + 1) * (fy + 1))
                * (2 * spin + 1)
                * float(wigner_9j(Rational(1, 2), Rational(1, 2), Rational(fx, 2), Rational(1, 2), Rational(1, 2), Rational(fy, 2), spin, spin, 0))
            )
    np.testing.assert_allclose(actual[np.ix_(selected, selected)], recoupling @ np.diag([1, 3]) @ recoupling.T, atol=3e-14)
    np.testing.assert_allclose(recoupling.T @ recoupling, np.eye(2), atol=2e-15)
    device = jax.devices("cpu")[0]
    on_device = hfs.contract_device(prepared, hfs.device_basis(prepared, device), values, device)
    np.testing.assert_allclose(np.asarray(on_device), hfs.contract(prepared, values), atol=3e-14)


def test_nuclear_I_mixed_monomer_eigenvectors_preserve_identity_without_projecting_I() -> None:
    fs = _fs((1,), 1, 0)
    fs = replace(fs, blocks=tuple(block for block in fs.blocks if block.parity == 1))
    left = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1)), HFSConstants(fermi=(1e-5, 3e-5)))
    block = next(b for b in left.blocks if b.two_f == 1)
    assert any(0.01 < value < 0.99 for value in block.coefficients.ravel() ** 2)
    right = build_hfs_monomer_basis(_fs((0,), 0, 0), NuclearSpinSpec((0, 0)), HFSConstants())
    basis = build_hfs_diatom_diatom_channels(left, right, 1, 1)
    prepared = hfs.prepare(basis, *_quadrature())
    np.testing.assert_allclose(hfs.contract(prepared, np.ones(prepared.grid_shape)), np.eye(len(basis)), atol=3e-14)


def test_triplet_sigma_plus_h2_uses_the_same_generic_hyperfine_interaction() -> None:
    vib = VibPODVR(np.array([2.28]), np.array([0.0]), np.ones((1, 1)))
    fs = build_fs_monomer_basis(vib, (0, 2, 4), 0, 2, FSConstants(B=0.001), reflection_parity=-1)
    monomer = build_hfs_monomer_basis(fs, NuclearSpinSpec((0, 0), exchange_parity=1), HFSConstants())
    basis = build_hfs_diatom_diatom_channels(monomer, h2_monomer(), 2, 1)
    prepared = hfs.prepare(basis, *_quadrature(), two_total_spins=(2,), orbital_states=orbital_product_states(0, 0))
    grid = np.ones((*prepared.grid_shape, 1, 1, 1))
    np.testing.assert_allclose(hfs.contract(prepared, grid), np.eye(len(basis)), atol=5e-14)


def test_scalar_streaming_preserves_nuclear_spectators_on_host_and_device(monkeypatch: pytest.MonkeyPatch) -> None:
    fs = _fs((1,), 1, 0)
    fs = replace(fs, blocks=tuple(block for block in fs.blocks if block.parity == 1))
    monomer = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 0)), HFSConstants())
    basis = build_hfs_diatom_diatom_channels(monomer, monomer, 0, 1)
    quadrature = _quadrature(4, 8)
    packed = hfs.prepare(basis, *quadrature)
    grid = np.random.default_rng(61).normal(size=(2, *packed.grid_shape))
    expected = hfs.contract(packed, grid)
    monkeypatch.setenv("PYTICC_KERNEL_BUDGET_MB", "0.002")
    streamed = hfs.prepare(basis, *quadrature)
    assert streamed.backend.kernel is None
    np.testing.assert_allclose(hfs.contract(streamed, grid), expected, atol=2e-15)
    device = jax.devices("cpu")[0]
    actual = hfs.contract_device(streamed, hfs.device_basis(streamed, device), grid, device)
    np.testing.assert_allclose(np.asarray(actual), expected, atol=2e-15)


@pytest.mark.parametrize("eta", [-1, 1])
@pytest.mark.parametrize("electronic", [False, True])
def test_exchange_adapted_potential_equals_explicit_labeled_projection(eta: int, electronic: bool) -> None:
    fs = _fs((0, 2), 0, 0)
    monomer = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 0)), HFSConstants())
    full = build_hfs_diatom_diatom_channels(monomer, monomer, 2, 1)
    adapted = build_hfs_diatom_diatom_channels(monomer, monomer, 2, 1, molecule_exchange=eta)
    options = dict(two_total_spins=(0,), orbital_states=orbital_product_states(0, 0)) if electronic else {}
    quadrature = _quadrature()
    prepared = hfs.prepare(full, *quadrature, **options)
    reduced = hfs.prepare(adapted, *quadrature, **options)
    tx, _, ty, _, phi, _ = quadrature
    values = np.broadcast_to(
        1
        + 0.2 * np.cos(tx)[:, None, None] * np.cos(ty)[None, :, None]
        + 0.1 * np.sin(tx)[:, None, None] * np.sin(ty)[None, :, None] * np.cos(phi)[None, None],
        prepared.grid_shape,
    )
    if electronic:
        values = values[..., None, None, None]
    T = np.zeros((len(full), len(adapted)))
    for column, (indices, coefficients) in enumerate(zip(adapted.exchange.source_indices, adapted.exchange.coefficients, strict=True)):
        for index, coefficient in zip(indices, coefficients, strict=True):
            T[index, column] += coefficient
    np.testing.assert_allclose(hfs.contract(reduced, values), T.T @ hfs.contract(prepared, values) @ T, atol=2e-14)


def test_interaction_rejects_incomplete_metadata_and_invalid_potential() -> None:
    left = build_hfs_monomer_basis(_fs((1,)), NuclearSpinSpec((2, 0)), HFSConstants())
    right = build_hfs_monomer_basis(_fs((0,), 0, 0), NuclearSpinSpec((0, 0)), HFSConstants())
    basis = build_hfs_diatom_diatom_channels(left, right, 1, 1)
    q = _quadrature(3, 4)
    for options in (
        {"two_total_spins": (1,)},
        {"two_total_spins": (0,), "orbital_states": orbital_product_states(2, 0)},
        {"two_total_spins": (1,), "orbital_states": orbital_product_states(2, 0)[:1]},
    ):
        with pytest.raises(ValueError):
            hfs.prepare(basis, *q, **options)
    scalar = hfs.prepare(basis, *q)
    with pytest.raises(ValueError, match="finite"):
        hfs.contract(scalar, np.full(scalar.grid_shape, np.nan))
    with pytest.raises(ValueError, match="real"):
        hfs.contract(scalar, np.full(scalar.grid_shape, 1j))
    prepared = hfs.prepare(basis, *q, two_total_spins=(1,), orbital_states=orbital_product_states(2, 0))
    values = np.broadcast_to(np.array([[[0, 1], [0, 0]]]), (*prepared.grid_shape, 1, 2, 2))
    with pytest.raises(ValueError, match="Hermitian"):
        hfs.contract(prepared, values)
