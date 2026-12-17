"""Shared field-independent coupled blocks and per-field projections."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.spin.electric_transform import (
    ALabel,
    BFVKMatrices,
    ElectricTransformBasis,
    KTerm,
    LBlock,
    SFCoupledChannel,
    _add_device,
    _add_dressed,
    _build_jp_k_terms,
    _coupled_block,
    _coupled_device,
    _device_k_terms,
    _device_l_blocks,
    _finish_device,
    _finish_dressed,
    _prepare_vk,
    _set_vd_slice_device,
)
from pyticc.spin.monomer import SpinMonomerBasis


@dataclass(frozen=True)
class SharedJPBlock:
    """Field-independent (two_J, parity) union block for V^K -> V_c contraction."""

    two_J: int
    parity: int
    n_coupled: int
    k_terms: tuple[KTerm, ...]


@dataclass(frozen=True)
class FieldJPEntry:
    """One field's L-blocks mapped onto a SharedJPBlock's contiguous row layout."""

    jp_index: int
    l_blocks: tuple[LBlock, ...]


@dataclass(frozen=True)
class FieldDressedProjection:
    """One field's U-contraction plan consuming shared V_c blocks."""

    n_channel: int
    jp_entries: tuple[FieldJPEntry, ...]
    diag_slices: tuple[tuple[int, int], ...]
    inv_perm: NDArray[np.intp]


@dataclass(frozen=True)
class SharedCoupledPlan:
    """Cross-field shared V^K -> V_c plan and per-field V_c -> V_d projections."""

    monomer_X: SpinMonomerBasis
    monomer_Y: SpinMonomerBasis
    a_labels: tuple[ALabel, ...]
    jp_blocks: tuple[SharedJPBlock, ...]
    fields: tuple[FieldDressedProjection, ...]

    @property
    def vc_elements_per_point(self) -> int:
        return sum(block.n_coupled**2 for block in self.jp_blocks)


def build_shared_coupled_plan(
    transforms: Sequence[ElectricTransformBasis],
    a_labels: tuple[ALabel, ...],
) -> SharedCoupledPlan:
    """Build one union (two_J, parity) V_c plan shared across multiple field strengths."""
    if not transforms:
        raise ValueError("At least one electric transform is required")
    monomer_X = transforms[0].monomer_X
    monomer_Y = transforms[0].monomer_Y
    for item in transforms[1:]:
        if item.monomer_X is not monomer_X or item.monomer_Y is not monomer_Y:
            raise ValueError("All transforms in a shared coupled plan must use the same field-free monomers")

    a_map = {label: i for i, label in enumerate(a_labels)}

    # Collect union coupled states per (two_J, parity) across all fields.
    union_states_by_jp: dict[tuple[int, int], set[SFCoupledChannel]] = {}
    for transform in transforms:
        for block in transform.jp_blocks:
            block_states = transform.coupled[block.coupled_slice]
            key = (block.two_J, block.parity)
            bucket = union_states_by_jp.setdefault(key, set())
            for lb in block.l_blocks:
                bucket.update(block_states[lb.row_slice])

    ordered_jps = sorted(union_states_by_jp)
    jp_index_map = {key: idx for idx, key in enumerate(ordered_jps)}
    shared_jp_blocks: list[SharedJPBlock] = []
    union_l_slices: list[dict[int, slice]] = []
    union_l_pos: list[dict[int, dict[SFCoupledChannel, int]]] = []
    union_l_states: list[dict[int, tuple[SFCoupledChannel, ...]]] = []

    for two_J, parity in ordered_jps:
        states = tuple(sorted(union_states_by_jp[(two_J, parity)], key=lambda s: (s.l, s.a)))
        k_terms = _build_jp_k_terms(monomer_X, monomer_Y, states, two_J, parity, a_map)
        shared_jp_blocks.append(SharedJPBlock(two_J=two_J, parity=parity, n_coupled=len(states), k_terms=k_terms))

        l_slices: dict[int, slice] = {}
        l_pos: dict[int, dict[SFCoupledChannel, int]] = {}
        l_states: dict[int, tuple[SFCoupledChannel, ...]] = {}
        start = 0
        n_states = len(states)
        while start < n_states:
            ell = states[start].l
            stop = start + 1
            while stop < n_states and states[stop].l == ell:
                stop += 1
            slice_states = states[start:stop]
            l_slices[ell] = slice(start, stop)
            l_pos[ell] = {state: idx for idx, state in enumerate(slice_states)}
            l_states[ell] = slice_states
            start = stop
        union_l_slices.append(l_slices)
        union_l_pos.append(l_pos)
        union_l_states.append(l_states)

    # Map each field's LBlocks onto the union (two_J, parity, l) contiguous slices.
    field_projections: list[FieldDressedProjection] = []
    for transform in transforms:
        entries: list[FieldJPEntry] = []
        diag_slices_set: set[tuple[int, int]] = set()
        for block in transform.jp_blocks:
            jp_idx = jp_index_map[(block.two_J, block.parity)]
            block_states = transform.coupled[block.coupled_slice]
            mapped_l_blocks: list[LBlock] = []
            for lb in block.l_blocks:
                ell = lb.l
                u_slice = union_l_slices[jp_idx][ell]
                u_states = union_l_states[jp_idx][ell]
                src_states = block_states[lb.row_slice]
                if src_states == u_states:
                    u_mat = lb.u_matrix
                else:
                    pos_map = union_l_pos[jp_idx][ell]
                    rows = np.fromiter((pos_map[state] for state in src_states), dtype=np.intp, count=len(src_states))
                    u_mat = np.zeros((len(u_states), lb.u_matrix.shape[1]), dtype=np.float64)
                    u_mat[rows, :] = lb.u_matrix
                    u_mat.setflags(write=False)
                mapped_l_blocks.append(
                    LBlock(
                        l=ell,
                        row_slice=u_slice,
                        col_slice=lb.col_slice,
                        channel_cols=lb.channel_cols,
                        u_matrix=u_mat,
                    )
                )
                diag_slices_set.add((lb.col_slice.start, lb.col_slice.stop))
            entries.append(FieldJPEntry(jp_index=jp_idx, l_blocks=tuple(mapped_l_blocks)))
        field_projections.append(
            FieldDressedProjection(
                n_channel=transform.n_channel,
                jp_entries=tuple(entries),
                diag_slices=tuple(sorted(diag_slices_set)),
                inv_perm=transform._channel_inv_perm,
            )
        )

    return SharedCoupledPlan(
        monomer_X=monomer_X,
        monomer_Y=monomer_Y,
        a_labels=a_labels,
        jp_blocks=tuple(shared_jp_blocks),
        fields=tuple(field_projections),
    )


def assemble_shared_coupled_blocks(
    plan: SharedCoupledPlan,
    vk: BFVKMatrices,
) -> tuple[NDArray[np.float64] | NDArray[np.complex128], ...]:
    """Contract BF V^K blocks into shared field-independent (two_J, parity) V_c blocks once."""
    if not plan.jp_blocks:
        return ()
    matrices, indices, size, dtype, _ = _prepare_vk(plan, vk)
    return tuple(_coupled_block(block, matrices, indices, size, dtype) for block in plan.jp_blocks)


def assemble_dressed_from_coupled(
    field_proj: FieldDressedProjection,
    vc_blocks: tuple[NDArray[np.float64] | NDArray[np.complex128], ...],
) -> NDArray[np.float64] | NDArray[np.complex128]:
    """Assemble one field's V_d = U^dagger V_c U from precomputed shared V_c blocks."""
    n_radial = vc_blocks[0].shape[0] if vc_blocks else 0
    dtype = vc_blocks[0].dtype if vc_blocks else np.dtype(np.float64)
    n_ch = field_proj.n_channel
    vd_perm = np.zeros((n_radial, n_ch, n_ch), dtype=dtype)

    for entry in field_proj.jp_entries:
        vc_b = vc_blocks[entry.jp_index]
        _add_dressed(vd_perm, vc_b, entry.l_blocks)
    return _finish_dressed(vd_perm, field_proj.diag_slices, field_proj.inv_perm)


@dataclass(frozen=True)
class FieldDressedProjectionDevice:
    """Device-resident per-field U contraction compiled against shared V_c blocks."""

    n_channel: int
    has_inv_perm: bool
    assemble_vd_chunk: Callable[[tuple[jax.Array, ...]], jax.Array] = field(repr=False)


@dataclass(frozen=True)
class SharedCoupledPlanDevice:
    """Device-resident shared V^K -> V_c and per-field V_c -> V_d compiled kernels."""

    k_order: tuple[int, ...]
    vc_elements_per_point: int
    assemble_vc_chunk: Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]] = field(repr=False)
    fields: tuple[FieldDressedProjectionDevice, ...]


def device_shared_coupled_plan(
    plan: SharedCoupledPlan,
    a_indices_by_K: Mapping[int, NDArray[np.intp]],
    device: JaxDevice,
) -> SharedCoupledPlanDevice:
    """Place shared V_c and per-field U arrays on device and build fused XLA chunk kernels."""
    k_order, k_pos, dev_jp_tuple = _device_k_terms(plan, a_indices_by_K, device)

    @jax.jit
    def _assemble_vc_chunk(vk_tuple: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        return tuple(_coupled_device(vk_tuple, k_pos, n, terms) for n, terms in dev_jp_tuple)

    def _build_field_device(fp: FieldDressedProjection) -> FieldDressedProjectionDevice:
        dev_entries = tuple((entry.jp_index, _device_l_blocks(entry.l_blocks, device)) for entry in fp.jp_entries)
        inv_perm = None if np.array_equal(fp.inv_perm, np.arange(fp.n_channel)) else jax.device_put(fp.inv_perm.astype(np.int64), device)
        diag_slices = fp.diag_slices
        n_channel = fp.n_channel

        @jax.jit
        def _assemble_vd_chunk(vc_tuple: tuple[jax.Array, ...]) -> jax.Array:
            n_radial = vc_tuple[0].shape[0]
            dtype = vc_tuple[0].dtype
            vd_perm = jnp.zeros((n_radial, n_channel, n_channel), dtype=dtype)
            for jp_index, l_blocks in dev_entries:
                vc_b = vc_tuple[jp_index]
                vd_perm = _add_device(vd_perm, vc_b, l_blocks)
            return _finish_device(vd_perm, diag_slices, inv_perm)

        return FieldDressedProjectionDevice(
            n_channel=n_channel,
            has_inv_perm=inv_perm is not None,
            assemble_vd_chunk=_assemble_vd_chunk,
        )

    dev_fields = tuple(_build_field_device(fp) for fp in plan.fields)
    return SharedCoupledPlanDevice(
        k_order=k_order,
        vc_elements_per_point=plan.vc_elements_per_point,
        assemble_vc_chunk=_assemble_vc_chunk,
        fields=dev_fields,
    )


def assemble_shared_coupled_blocks_device(
    handle: SharedCoupledPlanDevice,
    vk_device: Mapping[int, jax.Array],
) -> tuple[jax.Array, ...]:
    """Assemble shared V_c blocks on a JAX device in VRAM-bounded fused XLA chunks."""
    if not handle.k_order:
        return ()
    vk_tuple = tuple(vk_device[two_K] for two_K in handle.k_order)
    n_radial = vk_tuple[0].shape[0]
    if n_radial == 0:
        return handle.assemble_vc_chunk(vk_tuple)
    dtype = jnp.result_type(*vk_tuple)
    itemsize = np.dtype(dtype).itemsize

    from pyticc.matrix.interaction.projection import kernel_budget_bytes

    budget = kernel_budget_bytes()
    bytes_per_r = max(1, 2 * handle.vc_elements_per_point * itemsize)
    radial_chunk = max(1, min(n_radial, budget // bytes_per_r))
    if radial_chunk >= n_radial:
        return handle.assemble_vc_chunk(vk_tuple)

    parts: list[tuple[jax.Array, ...]] = []
    for start in range(0, n_radial, radial_chunk):
        stop = min(start + radial_chunk, n_radial)
        chunk = handle.assemble_vc_chunk(tuple(arr[start:stop] for arr in vk_tuple))
        for arr in chunk:
            arr.block_until_ready()
        parts.append(chunk)
    return tuple(jnp.concatenate([p[idx] for p in parts], axis=0) for idx in range(len(parts[0])))


def assemble_dressed_from_coupled_device(
    field_handle: FieldDressedProjectionDevice,
    vc_device: tuple[jax.Array, ...],
    device: JaxDevice,
) -> jax.Array:
    """Assemble one field's V_d on a JAX device from shared V_c blocks within budget."""
    if not vc_device:
        return jnp.zeros((0, field_handle.n_channel, field_handle.n_channel), dtype=jnp.float64, device=device)
    n_radial = vc_device[0].shape[0]
    dtype = vc_device[0].dtype
    if n_radial == 0:
        return jnp.zeros((0, field_handle.n_channel, field_handle.n_channel), dtype=dtype, device=device)
    itemsize = np.dtype(dtype).itemsize

    from pyticc.matrix.interaction.projection import kernel_budget_bytes

    budget = kernel_budget_bytes()
    perm_factor = 2 if field_handle.has_inv_perm else 1
    bytes_per_r = max(1, perm_factor * field_handle.n_channel**2 * itemsize)
    radial_chunk = max(1, min(n_radial, budget // bytes_per_r))
    if radial_chunk >= n_radial:
        return field_handle.assemble_vd_chunk(vc_device)

    vd = jnp.empty((n_radial, field_handle.n_channel, field_handle.n_channel), dtype=dtype, device=device)
    for start in range(0, n_radial, radial_chunk):
        stop = min(start + radial_chunk, n_radial)
        chunk = field_handle.assemble_vd_chunk(tuple(arr[start:stop] for arr in vc_device))
        vd = _set_vd_slice_device(vd, start, chunk)
        vd.block_until_ready()
    return vd
