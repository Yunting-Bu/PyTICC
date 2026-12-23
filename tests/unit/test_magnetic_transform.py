"""Tests for magnetic mixed-representation two-step transforms and shared plans."""

from __future__ import annotations

import jax
import numpy as np

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.magnetic.constants import AtomZeemanConstants, DiatomZeemanConstants
from pyticc.pes.adiabatic import PESWrapper
from pyticc.spin.diatom import FSConstants, HFSConstants, build_diatom_fs_basis
from pyticc.spin.monomer import build_spin_monomer, prepare_atom
from pyticc.spin.nuclear import NuclearSpinSpec


def _oh_monomer(two_j_values: tuple[int, ...] = (1, 3), *, hfs: bool = True) -> ticc.SpinMonomerBasis:
    grid = 1.8
    mass = 1000.0
    vib = VibPODVR(np.array([grid]), np.array([0.0]), np.ones((1, 1)))
    b_rot = 1.0 / (2.0 * mass * grid**2)
    constants = FSConstants(
        A=-139.27 * ticc.CM2AU,
        B=b_rot,
        gamma=-0.12 * ticc.CM2AU,
        P=0.236 * ticc.CM2AU,
        Q=-0.039 * ticc.CM2AU,
    )
    fs = build_diatom_fs_basis(vib, two_j_values, 2, 1, constants)
    hfs_constants = HFSConstants(fermi=(0.001, 0.0), orbital=(0.002, 0.0)) if hfs else None
    return build_spin_monomer(fs, nuclear=NuclearSpinSpec((1, 0)), hfs_constants=hfs_constants)


def _open_atom() -> ticc.SpinMonomerBasis:
    return prepare_atom(
        two_L=2,
        two_S=2,
        atom_parity=1,
        two_j_levels=(0, 2),
        level_energies=[0.0, 0.01],
        unit="au",
        nuclear=NuclearSpinSpec((2,)),
        hfs_constants=ticc.AtomHFSConstants(orbital=2.0e-4, fermi=1.5e-4),
        energy_zero=0.0,
    )


def _dressed_pair(field: float = 1.0e-4):
    mon_x = _open_atom()
    mon_y = _oh_monomer((1,), hfs=True)
    zx = AtomZeemanConstants(g_L=1.0, g_S=2.00231930436256, g_I=0.5)
    zy = DiatomZeemanConstants(
        g_L=1.02,
        g_S=2.00231930436256,
        g_r=1.3e-3,
        g_l=0.22,
        g_l_prime=0.31,
        g_r_e_prime=0.44,
        g_I=(5.58569, 0.0),
    )
    bx = ticc.build_SpinMagneticMonomerBasis(mon_x, zx, magnetic_strength=field)
    by = ticc.build_SpinMagneticMonomerBasis(mon_y, zy, magnetic_strength=field)
    return mon_x, mon_y, zx, zy, bx, by


def _bbased_scalar_interaction(amplitude: float = 1.0):
    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        theta = coordinates[-1]
        x = np.cos(theta)
        envelope = np.exp(-(((R - 5.0) / 1.0) ** 2))
        return amplitude * envelope * (1.0 + 0.3 * x * x - 0.2 * x)

    return interaction


def _check_magnetic_transform_orthogonality_parity_and_pruning() -> None:
    mon_x, mon_y, zx, zy, bx, by = _dressed_pair(1.0e-4)
    fields = []
    for field in (0.0, 1.0e-4):
        dressed_x = ticc.build_SpinMagneticMonomerBasis(mon_x, zx, magnetic_strength=field)
        dressed_y = ticc.build_SpinMagneticMonomerBasis(mon_y, zy, magnetic_strength=field)
        channels = ticc.build_SpinMagneticChannels(dressed_x, dressed_y, two_M=0, system_parity=1, lmax=1)
        fields.append((field, dressed_x, dressed_y, channels))
    _, _, _, channels = fields[1]
    transform = ticc.build_magnetic_transform(mon_x, mon_y, channels)
    tt, u = transform.Tt, transform.U
    np.testing.assert_allclose(tt.T @ tt, np.eye(transform.n_coupled), atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(u.T @ u, np.eye(channels.n_channel), atol=1e-14, rtol=0.0)
    assert transform.n_coupled == channels.n_channel
    assert {block.parity for block in transform.jp_blocks} == {1}
    assert all(block.parity == 1 for block in transform.jp_blocks)

    # Energy cut yields a rectangular U with orthonormal columns.
    dressed_x, dressed_y = fields[1][1], fields[1][2]
    cut_x = float(np.sort(dressed_x.relative_energies(0, 1))[1])
    cut_y = float(np.sort(dressed_y.relative_energies(0, 1))[0])
    cut_channels = ticc.build_SpinMagneticChannels(dressed_x, dressed_y, two_M=0, system_parity=1, lmax=1, E_X_cut=cut_x, E_Y_cut=cut_y)
    cut_transform = ticc.build_magnetic_transform(mon_x, mon_y, cut_channels)
    assert 0 < cut_transform.n_channel < channels.n_channel
    np.testing.assert_allclose(cut_transform.U.T @ cut_transform.U, np.eye(cut_channels.n_channel), atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(cut_transform.B().T @ cut_transform.B(), np.eye(cut_channels.n_channel), atol=1e-14, rtol=0.0)
    assert {block.parity for block in cut_transform.jp_blocks} == {1}


def _check_magnetic_shared_coupled_plan_cpu_and_device_consistency() -> None:
    """Shared V^K/V_c plan matches per-field assembly on CPU and JAX device paths."""
    mon_x, mon_y, zx, zy, _, _ = _dressed_pair(0.0)
    transforms = []
    fields = (0.0, 5.0e-5, 1.0e-4)
    for field in fields:
        bx = ticc.build_SpinMagneticMonomerBasis(mon_x, zx, magnetic_strength=field)
        by = ticc.build_SpinMagneticMonomerBasis(mon_y, zy, magnetic_strength=field)
        channels = ticc.build_SpinMagneticChannels(bx, by, two_M=0, system_parity=1, lmax=1)
        transforms.append(ticc.build_magnetic_transform(mon_x, mon_y, channels))
    pes = PESWrapper(interaction=_bbased_scalar_interaction())
    bf_vbasis = ticc.prepare_field_bf_vbasis(transforms, pes, n_theta=8)
    plan = ticc.spin.electric_shared.build_shared_coupled_plan(transforms, bf_vbasis.a_labels)
    # Build a fake raw potential grid matching vbasis grid shape.
    raw = np.ones((2, *bf_vbasis.vbasis.grid_shape))
    raw[1] *= 1.5
    vk = ticc.contract_field_bf_vk(bf_vbasis, raw)
    vc_blocks = ticc.spin.electric_shared.assemble_shared_coupled_blocks(plan, vk)
    for idx, transform in enumerate(transforms):
        vd_shared = ticc.spin.electric_shared.assemble_dressed_from_coupled(plan.fields[idx], vc_blocks)
        vd_direct = ticc.assemble_dressed_potential(transform, vk)
        np.testing.assert_allclose(vd_shared, vd_direct, atol=1e-13, rtol=0.0)

    # Device path on JAX CPU.
    dev = jax.devices("cpu")[0]
    vk_dev = {two_k: jax.device_put(np.asarray(matrix), dev) for two_k, matrix in vk.matrices.items()}
    device_plan = ticc.spin.electric_shared.device_shared_coupled_plan(plan, bf_vbasis.a_indices_by_K, dev)
    vc_dev = ticc.spin.electric_shared.assemble_shared_coupled_blocks_device(device_plan, vk_dev)
    for idx in range(len(transforms)):
        vd_dev = ticc.spin.electric_shared.assemble_dressed_from_coupled_device(device_plan.fields[idx], vc_dev, dev)
        vd_cpu = np.asarray(vd_dev)
        vd_ref = ticc.assemble_dressed_potential(transforms[idx], vk)
        np.testing.assert_allclose(vd_cpu, vd_ref, atol=1e-13, rtol=0.0)
    # Also compare direct device transform kernel.
    handle = ticc.spin.electric_transform.device_electric_transform(transforms[-1], bf_vbasis.a_indices_by_K, dev)
    vd_handle = np.asarray(ticc.spin.electric_transform.assemble_dressed_potential_device(handle, vk_dev, dev))
    np.testing.assert_allclose(vd_handle, ticc.assemble_dressed_potential(transforms[-1], vk), atol=1e-13, rtol=0.0)


def check_magnetic_transform_suite() -> None:
    _check_magnetic_transform_orthogonality_parity_and_pruning()
    _check_magnetic_shared_coupled_plan_cpu_and_device_consistency()
