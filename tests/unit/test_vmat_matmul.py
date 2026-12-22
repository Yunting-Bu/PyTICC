"""Independent old-expression references for explicit GEMM contractions."""

import jax
import numpy as np

from pyticc.matrix.interaction import spin_kernels as spin
from pyticc.matrix.interaction.common import _contract_block_device
from pyticc.matrix.interaction.projection import (
    packed_projection,
    packed_projection_device,
    symmetric_weighted_gemm,
    symmetric_weighted_gemm_device,
    weighted_gemm,
    weighted_gemm_bounded_device,
)
from pyticc.pes.spin_resolved import OrbitalState
from pyticc.spin import build_spin_channels, prepare_structureless_atom


def test_block_triangle_preserves_signed_weights_and_partial_tile():
    rng = np.random.default_rng(48)
    basis = rng.normal(size=(397, 207)) / np.sqrt(207)
    weights = rng.normal(size=(3, 207))
    weights[1] = -np.abs(weights[1])
    weights[2] = 0
    expected = (weights[:, None, :] * basis[None, :, :]) @ basis.T
    device = jax.devices("cpu")[0]
    for budget in (64 * 1024, 1024**2):
        cpu = symmetric_weighted_gemm(basis, weights, budget)
        np.testing.assert_allclose(cpu, expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(cpu, cpu.swapaxes(-1, -2))
        actual = symmetric_weighted_gemm_device(jax.device_put(basis, device), jax.device_put(weights, device), budget)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(actual, actual.swapaxes(-1, -2))


def test_weighted_gemm_tiles_grid_and_radial_axes():
    rng = np.random.default_rng(36)
    left = rng.normal(size=(5, 17)) + 1j * rng.normal(size=(5, 17))
    right = rng.normal(size=(3, 17))
    weights = rng.normal(size=(4, 17))
    expected = np.einsum("ig,bg,jg->bij", left, weights, right)
    device = jax.devices("cpu")[0]
    arrays = tuple(jax.device_put(array, device) for array in (left, weights, right))
    for budget in (160, 1200, 10000):
        np.testing.assert_allclose(weighted_gemm(left, weights, right, budget), expected, rtol=1e-13, atol=1e-13)
        result = weighted_gemm_bounded_device(*arrays, budget)
        assert result.devices() == {device}
        np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-13)


def test_weighted_gemm_matches_original_contractions():
    rng = np.random.default_rng(24)
    left, right = rng.normal(size=(5, 17)), rng.normal(size=(3, 17))
    imag = rng.normal(size=left.shape)
    for batch in (1, 4):
        weights = rng.normal(size=(batch, 17))
        expected = np.einsum("ig,bg,jg->bij", left, weights, right, optimize=True)
        actual = weighted_gemm_bounded_device(*map(jax.device_put, (left, weights, right)), 1024**2)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        expected = np.einsum("ig,bg,jg->bij", left, weights, left) + np.einsum("ig,bg,jg->bij", imag, weights, imag)
        actual = _contract_block_device(*map(jax.device_put, (left, imag, weights)), 0.3)
        np.testing.assert_allclose(actual, 0.3 * expected, atol=1e-12, rtol=1e-12)


def test_packed_projection_preserves_complex_electronic_order():
    rng = np.random.default_rng(25)
    device = jax.devices("cpu")[0]
    for complex_values in (False, True):
        potential = rng.normal(size=(4, 13, 12))
        kernel = rng.normal(size=(13, 12, 10)) + 1j * rng.normal(size=(13, 12, 10))
        if complex_values:
            potential = potential + 1j * rng.normal(size=potential.shape)
        packed = np.einsum("bge,gep->bp", potential, kernel, optimize=True)
        rows, columns = np.tril_indices(4)
        packed[:, rows == columns] = packed[:, rows == columns].real
        expected = np.empty((4, 4, 4), dtype=packed.dtype)
        expected[:, rows, columns] = packed
        expected[:, columns, rows] = packed.conj()
        indices = (3, 1, 2)
        expected = expected[:, indices, :][:, :, indices]
        values, flat_kernel = potential.reshape(4, -1), kernel.reshape(-1, 10)
        actual = packed_projection(values, flat_kernel, 4, indices)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        actual_device = packed_projection_device(jax.device_put(values, device), jax.device_put(flat_kernel, device), 4, indices)
        np.testing.assert_allclose(actual_device, expected, atol=1e-12, rtol=1e-12)


def test_factorized_streaming_matches_independent_reference(monkeypatch):
    rng = np.random.default_rng(26)
    amplitudes = rng.normal(size=(3, 8)) + 1j * rng.normal(size=(3, 8))
    projectors = rng.normal(size=(3, 1, 1, 1, 1, 8)).astype(np.complex128)
    atom = prepare_structureless_atom()
    ch_basis = build_spin_channels(atom, atom, two_J=0, system_parity=1)
    # Build a synthetic 3-channel SpinVBasis
    from dataclasses import replace

    ch_basis = replace(ch_basis, channels=(ch_basis[0], ch_basis[0], ch_basis[0]))
    basis = spin.SpinVBasis(
        basis=ch_basis,
        grid_shape=(1, 1, 2, 2, 2),
        amplitudes=[{(0, 0, 0, 0, 0, 0, 0, 0): a} for a in amplitudes],
        two_K=np.zeros(3, dtype=np.int64),
        scalar=False,
        normalization=1.0 / (2.0 * np.pi),
        reflect_orbitals=True,
        two_total_spins=(0, 2, 4),
        orbital_states=(OrbitalState(0, 0),),
        orbital_index={(0, 0): 0},
        projectors=projectors,
        active_projectors=np.ones((3, 1, 1, 1, 1), dtype=bool),
    )
    device = jax.devices("cpu")[0]
    cached = spin.device_spin_vbasis(basis, device)
    for budget in (0.0002, 1):
        for indices in (None, (2, 0)):
            monkeypatch.setenv("PYTICC_KERNEL_BUDGET_MB", str(budget))
            for _ in range(2):
                values = rng.normal(size=(2, 8, 3))
                expected = spin.contract_spin_vbasis(basis, values, indices)
                reference = np.einsum("ig,sg,bgs,jg->bij", amplitudes.conj(), projectors[:, 0, 0, 0, 0, :].real, values, amplitudes).real / np.pi
                selected = np.arange(3) if indices is None else np.asarray(indices)
                reference = reference[:, selected[:, None], selected]
                np.testing.assert_allclose(expected, reference, atol=1e-12, rtol=1e-12)

                def forbid_host_contract(*args, **kwargs):
                    raise AssertionError("Device contraction must not fall back to host contract")

                with monkeypatch.context() as patch:
                    patch.setattr(spin, "contract_spin_vbasis", forbid_host_contract)
                    actual = spin.contract_spin_vbasis_device(basis, cached, values, device, indices)
                assert actual.devices() == {device}
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
