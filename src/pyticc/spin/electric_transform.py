"""BF/SF and field-dressed representation transformations for two fine-structure diatoms."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from math import sqrt

import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import clebsch_gordan_half
from pyticc.basis.monomer.diatom_electric_fs import FSElectricLevelRef
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.spin.monomer import SpinMonomerBasis


@dataclass(frozen=True, order=True)
class ALabel:
    """One BF/SF asymptotic channel label a=(beta_X,beta_Y,j_XY)."""

    beta_X: FSElectricLevelRef
    beta_Y: FSElectricLevelRef
    two_fXY: int


@dataclass(frozen=True, order=True)
class SFCoupledChannel:
    """One SF coupled channel |a L; J M>."""

    a: ALabel
    l: int  # noqa: E741
    two_J: int
    parity: int


@dataclass(frozen=True, order=True)
class BFChannel:
    """One parity-adapted BF channel |a K; J M P>."""

    a: ALabel
    two_K: int
    two_J: int
    parity: int


@dataclass(frozen=True)
class KTerm:
    """One fixed-two_K slice of T-tilde within a (two_J, parity) block."""

    two_K: int
    local_rows: NDArray[np.intp]
    a_indices: NDArray[np.intp]
    t_values: NDArray[np.float64]
    is_full_rows: bool = False


@dataclass(frozen=True)
class LBlock:
    """One fixed-l sub-block of U within a (two_J, parity) block."""

    l: int  # noqa: E741
    row_slice: slice
    col_slice: slice
    channel_cols: NDArray[np.intp]
    u_matrix: NDArray[np.float64]


@dataclass(frozen=True)
class JPBlockTransform:
    """Block-structured T-tilde and L-sparse U for one (two_J, parity) sector."""

    two_J: int
    parity: int
    coupled_slice: slice
    k_terms: tuple[KTerm, ...]
    l_blocks: tuple[LBlock, ...]

    @property
    def n_coupled(self) -> int:
        return self.coupled_slice.stop - self.coupled_slice.start


def _two_K_min(monomer_X: SpinMonomerBasis, monomer_Y: SpinMonomerBasis, a: ALabel, two_J: int, parity: int) -> int:
    if two_J % 2:
        return 1
    eps_X = monomer_X.blocks[a.beta_X.block].parity
    eps_Y = monomer_Y.blocks[a.beta_Y.block].parity
    pi = eps_X * eps_Y * (-1 if ((a.two_fXY - two_J) // 2) % 2 else 1)
    return 0 if parity * pi > 0 else 2


def _two_K_values(monomer_X: SpinMonomerBasis, monomer_Y: SpinMonomerBasis, a: ALabel, two_J: int, parity: int) -> range:
    two_K_min = _two_K_min(monomer_X, monomer_Y, a, two_J, parity)
    return range(two_K_min, min(two_J, a.two_fXY) + 1, 2)


def _build_jp_k_terms(
    monomer_X: SpinMonomerBasis,
    monomer_Y: SpinMonomerBasis,
    block_states: Sequence[SFCoupledChannel],
    two_J: int,
    parity: int,
    a_map: Mapping[ALabel, int],
    bf_set: set[BFChannel] | None = None,
) -> tuple[KTerm, ...]:
    """Build fixed-two_K T-tilde terms for one (two_J, parity) coupled block."""
    by_k: dict[int, tuple[list[int], list[int], list[float]]] = {}
    for local_row, state in enumerate(block_states):
        two_L = 2 * state.l
        a_idx = a_map[state.a]
        for two_K in _two_K_values(monomer_X, monomer_Y, state.a, two_J, parity):
            if bf_set is not None:
                bf_set.add(BFChannel(state.a, two_K, two_J, parity))
            delta_K0 = 1.0 if two_K == 0 else 0.0
            norm = sqrt(2.0 * (two_L + 1) / ((1.0 + delta_K0) * (two_J + 1)))
            t_val = norm * clebsch_gordan_half(state.a.two_fXY, two_K, two_L, 0, two_J)
            if t_val != 0.0:
                rows_list, a_list, t_list = by_k.setdefault(two_K, ([], [], []))
                rows_list.append(local_row)
                a_list.append(a_idx)
                t_list.append(t_val)

    n_block = len(block_states)
    return tuple(
        KTerm(
            two_K=two_K,
            local_rows=np.asarray(rows_list, dtype=np.intp),
            a_indices=np.asarray(a_list, dtype=np.intp),
            t_values=np.asarray(t_list, dtype=np.float64),
            is_full_rows=len(rows_list) == n_block and rows_list == list(range(n_block)),
        )
        for two_K, (rows_list, a_list, t_list) in sorted(by_k.items())
    )


@dataclass(frozen=True)
class ElectricTransformBasis:
    """Block-structured T-tilde and U transformations for one fixed-M channel basis."""

    monomer_X: SpinMonomerBasis
    monomer_Y: SpinMonomerBasis
    channels: FSElectricChannelBasis
    coupled: tuple[SFCoupledChannel, ...]
    bf: tuple[BFChannel, ...]
    a_labels: tuple[ALabel, ...]
    jp_blocks: tuple[JPBlockTransform, ...]
    _channel_inv_perm: NDArray[np.intp]

    @property
    def n_coupled(self) -> int:
        return len(self.coupled)

    @property
    def n_bf(self) -> int:
        return len(self.bf)

    @property
    def n_channel(self) -> int:
        return len(self.channels)

    @property
    def Tt(self) -> NDArray[np.float64]:
        """Materialize the dense BF-to-SF T-tilde matrix (n_bf, n_coupled) on demand."""
        matrix = np.zeros((self.n_bf, self.n_coupled), dtype=np.float64)
        bf_map = {state: i for i, state in enumerate(self.bf)}
        for block in self.jp_blocks:
            offset = block.coupled_slice.start
            for term in block.k_terms:
                for local_row, a_idx, t_val in zip(term.local_rows, term.a_indices, term.t_values, strict=True):
                    bf_row = bf_map[BFChannel(self.a_labels[int(a_idx)], term.two_K, block.two_J, block.parity)]
                    matrix[bf_row, offset + int(local_row)] = t_val
        return matrix

    @property
    def U(self) -> NDArray[np.float64]:
        """Materialize the dense SF-to-field-dressed U matrix (n_coupled, n_channel) on demand."""
        matrix = np.zeros((self.n_coupled, self.n_channel), dtype=np.float64)
        for block in self.jp_blocks:
            offset = block.coupled_slice.start
            for l_block in block.l_blocks:
                rows = slice(offset + l_block.row_slice.start, offset + l_block.row_slice.stop)
                matrix[rows, l_block.channel_cols] = l_block.u_matrix
        return matrix

    def B(self) -> NDArray[np.float64]:
        """Return the combined BF expansion B = T-tilde U of the field-dressed channels."""
        return self.Tt @ self.U


def _active_level_indices(monomer_basis, used_alphas_by_m: dict[int, set[int]]) -> dict[int, tuple[int, ...]]:
    """Return block-local level indices with at least one non-zero dressed coefficient."""
    active: dict[int, tuple[int, ...]] = {}
    for two_m, alphas in used_alphas_by_m.items():
        block = monomer_basis.block(two_m)
        alpha_arr = np.asarray(sorted(alphas), dtype=np.intp)
        mask = np.any(block.coefficients[:, alpha_arr] != 0.0, axis=1)
        active[two_m] = tuple(int(i) for i in np.flatnonzero(mask))
    return active


def build_electric_transform(
    monomer_X: SpinMonomerBasis,
    monomer_Y: SpinMonomerBasis,
    channels: FSElectricChannelBasis,
) -> ElectricTransformBasis:
    r"""
    Build the block-structured BF-to-SF T-tilde and SF-to-field-dressed U transformations.

    Formula:
        For one coupled SF state |aL;JM> with P=eps_X eps_Y (-1)^L and
        K_min(a,J,P) from the parity condition,

        T-tilde^{J j_XY}_{K L}
          = sqrt(2(2L+1)/[(1+delta_{K0})(2J+1)])
            <j_XY K, L 0 | J K>,

        and for one field-dressed channel gamma=(alpha_X m_X,alpha_Y m_Y,L m_L),

        U_{aL'J,gamma}
          = delta_{L'L} d^{(m_X)}_{beta_X alpha_X} d^{(m_Y)}_{beta_Y alpha_Y}
            <j_X m_X, j_Y m_Y | j_XY m_XY>
            <j_XY m_XY, L m_L | J M>.

        For exchange or reflection eigenchannels, replace U by U Q, where
        columns of Q expand each normalized eigenchannel in the unadapted channels.

        Coupled states are ordered contiguously by (two_J, parity, l, a) so that
        V_c is block-diagonal in (two_J, parity) and U is block-diagonal in l.

    Inputs:
        monomer_X, monomer_Y: SpinMonomerBasis - field-free fine-structure monomers
        channels: FSElectricChannelBasis - fixed-M field-dressed SF channels

    Returns:
        transform: ElectricTransformBasis - block-structured T-tilde/U and channel labels
    """
    if not isinstance(monomer_X, SpinMonomerBasis) or not isinstance(monomer_Y, SpinMonomerBasis):
        raise TypeError("Electric transform construction requires two SpinMonomerBasis monomers")
    if channels.monomer_X.monomer is not monomer_X or channels.monomer_Y.monomer is not monomer_Y:
        raise ValueError("Channel basis and transform monomers must use the same objects")
    if channels.n_channel == 0:
        raise ValueError("Electric transform construction requires at least one channel")
    adaptation = channels.adaptation_matrix()
    if adaptation is not None:
        transform = build_electric_transform(monomer_X, monomer_Y, channels.unadapted_source)
        return adapt_electric_transform(transform, channels, adaptation)

    # Group channels by (two_m_X, two_m_Y, l, m_l) and identify active monomer levels.
    groups: dict[tuple[int, int, int, int], list[tuple[int, int, int]]] = {}
    used_X: dict[int, set[int]] = {}
    used_Y: dict[int, set[int]] = {}
    for col, gamma in enumerate(channels):
        two_M = gamma.two_m_X + gamma.two_m_Y + 2 * gamma.m_l
        if two_M != channels.two_M:
            raise ValueError("Channel basis is inconsistent with its total two_M")
        groups.setdefault((gamma.two_m_X, gamma.two_m_Y, gamma.l, gamma.m_l), []).append((col, gamma.alpha_X, gamma.alpha_Y))
        used_X.setdefault(gamma.two_m_X, set()).add(gamma.alpha_X)
        used_Y.setdefault(gamma.two_m_Y, set()).add(gamma.alpha_Y)

    active_X = _active_level_indices(channels.monomer_X, used_X)
    active_Y = _active_level_indices(channels.monomer_Y, used_Y)

    # Accumulate coupled states and sparse (state -> (cols, values)) contributions in one pass.
    # Because each (two_m_X, two_m_Y, l, m_l) group owns a disjoint set of channel columns,
    # contributions for a given coupled state never overlap on columns.
    u_entries: dict[SFCoupledChannel, list[tuple[NDArray[np.intp], NDArray[np.float64]]]] = {}
    for (two_m_X, two_m_Y, ell, m_l), items in groups.items():
        cols = np.asarray([c for c, _, _ in items], dtype=np.intp)
        alpha_X_arr = np.asarray([ax for _, ax, _ in items], dtype=np.intp)
        alpha_Y_arr = np.asarray([ay for _, _, ay in items], dtype=np.intp)
        block_X = channels.monomer_X.block(two_m_X)
        block_Y = channels.monomer_Y.block(two_m_Y)
        two_L = 2 * ell
        two_mXY = two_m_X + two_m_Y
        two_mL = 2 * m_l
        l_parity = -1 if ell % 2 else 1

        for idx_X in active_X[two_m_X]:
            level_X = block_X.levels[idx_X]
            mblock_X = monomer_X.blocks[level_X.block]
            two_jX, eps_X = mblock_X.two_f, mblock_X.parity
            d_X = block_X.coefficients[idx_X, alpha_X_arr]
            if not np.any(d_X != 0.0):
                continue
            for idx_Y in active_Y[two_m_Y]:
                level_Y = block_Y.levels[idx_Y]
                mblock_Y = monomer_Y.blocks[level_Y.block]
                two_jY, eps_Y = mblock_Y.two_f, mblock_Y.parity
                d_prod = d_X * block_Y.coefficients[idx_Y, alpha_Y_arr]
                if not np.any(d_prod != 0.0):
                    continue
                parity = eps_X * eps_Y * l_parity
                for two_fXY in range(abs(two_jX - two_jY), two_jX + two_jY + 1, 2):
                    if abs(two_mXY) > two_fXY:
                        continue
                    cg_X = clebsch_gordan_half(two_jX, two_m_X, two_jY, two_m_Y, two_fXY)
                    if cg_X == 0.0:
                        continue
                    two_J_min = max(abs(channels.two_M), abs(two_fXY - two_L))
                    if (two_J_min - channels.two_M) % 2:
                        two_J_min += 1
                    a_label = ALabel(level_X, level_Y, two_fXY)
                    for two_J in range(two_J_min, two_fXY + two_L + 1, 2):
                        cg_L = clebsch_gordan_half(two_fXY, two_mXY, two_L, two_mL, two_J)
                        if cg_L == 0.0:
                            continue
                        state = SFCoupledChannel(a_label, ell, two_J, parity)
                        u_entries.setdefault(state, []).append((cols, (cg_X * cg_L) * d_prod))

    if not u_entries:
        raise ValueError("No coupled SF states were generated from the field-dressed channels")

    # Sort coupled states contiguously by (two_J, parity, l, a).
    coupled = tuple(sorted(u_entries, key=lambda s: (s.two_J, s.parity, s.l, s.a)))
    a_labels = tuple(sorted({state.a for state in coupled}))
    a_map = {label: i for i, label in enumerate(a_labels)}

    # Group channels contiguously by l so Stage-3 accumulation uses zero-copy slices.
    cols_by_l_raw: dict[int, list[int]] = {}
    for col, gamma in enumerate(channels):
        cols_by_l_raw.setdefault(gamma.l, []).append(col)
    cols_by_l: dict[int, NDArray[np.intp]] = {}
    col_slice_by_l: dict[int, slice] = {}
    col_pos_in_l: dict[int, dict[int, int]] = {}
    channel_inv_perm = np.empty(channels.n_channel, dtype=np.intp)
    c_offset = 0
    for ell in sorted(cols_by_l_raw):
        col_arr = np.asarray(cols_by_l_raw[ell], dtype=np.intp)
        cols_by_l[ell] = col_arr
        col_slice_by_l[ell] = slice(c_offset, c_offset + col_arr.size)
        col_pos_in_l[ell] = {int(c): pos for pos, c in enumerate(col_arr)}
        channel_inv_perm[col_arr] = np.arange(c_offset, c_offset + col_arr.size, dtype=np.intp)
        c_offset += col_arr.size
    channel_inv_perm.setflags(write=False)

    # Build (two_J, parity) blocks and BF channel list in one pass.
    bf_set: set[BFChannel] = set()
    jp_blocks: list[JPBlockTransform] = []
    start = 0
    n_total = len(coupled)
    while start < n_total:
        two_J = coupled[start].two_J
        parity = coupled[start].parity
        stop = start + 1
        while stop < n_total and coupled[stop].two_J == two_J and coupled[stop].parity == parity:
            stop += 1
        block_states = coupled[start:stop]

        # Build K-terms for T-tilde in this (two_J, parity) block.
        n_block = len(block_states)
        k_terms = _build_jp_k_terms(monomer_X, monomer_Y, block_states, two_J, parity, a_map, bf_set=bf_set)

        # Build contiguous L-blocks of U in this (two_J, parity) block.
        l_blocks: list[LBlock] = []
        l_start = 0
        while l_start < n_block:
            ell = block_states[l_start].l
            l_stop = l_start + 1
            while l_stop < n_block and block_states[l_stop].l == ell:
                l_stop += 1
            col_arr = cols_by_l[ell]
            pos_map = col_pos_in_l[ell]
            u_sub = np.zeros((l_stop - l_start, col_arr.size), dtype=np.float64)
            for r_offset, state in enumerate(block_states[l_start:l_stop]):
                for c_global, vals in u_entries[state]:
                    local_cols = np.fromiter((pos_map[int(c)] for c in c_global), dtype=np.intp, count=c_global.size)
                    u_sub[r_offset, local_cols] = vals
            u_sub.setflags(write=False)
            l_blocks.append(
                LBlock(
                    l=ell,
                    row_slice=slice(l_start, l_stop),
                    col_slice=col_slice_by_l[ell],
                    channel_cols=col_arr,
                    u_matrix=u_sub,
                )
            )
            l_start = l_stop

        jp_blocks.append(
            JPBlockTransform(
                two_J=two_J,
                parity=parity,
                coupled_slice=slice(start, stop),
                k_terms=k_terms,
                l_blocks=tuple(l_blocks),
            )
        )
        start = stop

    bf = tuple(sorted(bf_set))
    logger.debug(
        "Built electric transform: {} coupled ({} JP blocks), {} BF, {} field-dressed channels",
        len(coupled),
        len(jp_blocks),
        len(bf),
        channels.n_channel,
    )
    return ElectricTransformBasis(monomer_X, monomer_Y, channels, coupled, bf, a_labels, tuple(jp_blocks), channel_inv_perm)


@dataclass(frozen=True)
class BFVKMatrices:
    """
    J/M/P-independent BF potential blocks V^K on a pair of field-free monomer bases.

    Members:
        a_labels: tuple of ALabel - global order of the field-free pair levels
        two_K: tuple of int - doubled helicities covered by the potential
        matrices: mapping of int to array - V^K in Hartree, indexed by doubled
            helicity, with axes (a_bra, a_ket) or (R, a_bra, a_ket)
        a_indices_by_K: mapping of int to array or None - indices into a_labels
            in each compact block's order. Blocks without an entry use all a_labels.
        monomer_X, monomer_Y: SpinMonomerBasis - the original monomer basis objects
            that define the level labels, wavefunctions and their phases
    """

    a_labels: tuple[ALabel, ...]
    two_K: tuple[int, ...]
    matrices: Mapping[int, NDArray[np.float64] | NDArray[np.complex128]]
    a_indices_by_K: Mapping[int, NDArray[np.intp]] | None = None
    monomer_X: SpinMonomerBasis = field(kw_only=True, repr=False)
    monomer_Y: SpinMonomerBasis = field(kw_only=True, repr=False)

    def matrix(self, two_K: int) -> NDArray[np.float64] | NDArray[np.complex128] | None:
        """Return the potential block for the requested doubled helicity, if present."""
        return self.matrices.get(two_K)


def _assemble_blocks(
    transform: ElectricTransformBasis,
    vk: BFVKMatrices,
    *,
    build_coupled: bool,
) -> tuple[NDArray[np.float64] | NDArray[np.complex128] | None, NDArray[np.float64] | NDArray[np.complex128]]:
    if vk.monomer_X is not transform.monomer_X or vk.monomer_Y is not transform.monomer_Y:
        raise ValueError("BF V^K matrices and the transform must use the same field-free monomer basis objects")

    if vk.a_labels is transform.a_labels or vk.a_labels == transform.a_labels:
        t_to_vk_a = np.arange(len(transform.a_labels), dtype=np.intp)
    else:
        a_map = {label: i for i, label in enumerate(vk.a_labels)}
        missing = tuple(label for label in transform.a_labels if label not in a_map)
        if missing:
            raise ValueError(f"BF V^K matrices lack a labels {missing}")
        t_to_vk_a = np.asarray([a_map[label] for label in transform.a_labels], dtype=np.intp)

    required_by_K: dict[int, set[int]] = {}
    for block in transform.jp_blocks:
        for term in block.k_terms:
            required_by_K.setdefault(term.two_K, set()).update(term.a_indices)
    missing_K = sorted(required_by_K.keys() - vk.matrices.keys())
    if missing_K:
        raise ValueError(f"BF V^K matrices are missing required two_K blocks {missing_K}")

    matrices = {two_K: np.asarray(vk.matrices[two_K]) for two_K in required_by_K}
    sample = next(iter(matrices.values()))
    if sample.ndim not in (2, 3):
        raise ValueError("BF V^K matrices must have two channel axes and an optional leading R axis")
    batched = sample.ndim == 3
    n_radial = sample.shape[0] if batched else 1
    dtype = np.result_type(*[arr.dtype for arr in matrices.values()])

    # Check coverage and map the transform's a indices to each block's rows.
    vk_batched: dict[int, NDArray[np.float64] | NDArray[np.complex128]] = {}
    vk_index_map: dict[int, NDArray[np.intp]] = {}
    for two_K, arr in matrices.items():
        present = None if vk.a_indices_by_K is None else vk.a_indices_by_K.get(two_K)
        n_a = len(vk.a_labels)
        index_map = t_to_vk_a
        if present is not None:
            if present.ndim != 1 or not np.issubdtype(present.dtype, np.integer) or np.any((present < 0) | (present >= n_a)):
                raise ValueError(f"BF V^K matrix for two_K={two_K} has invalid compact a indices")
            lookup = np.full(n_a, -1, dtype=np.intp)
            lookup[present] = np.arange(present.size, dtype=np.intp)
            n_a = present.size
            index_map = lookup[t_to_vk_a]
        expected_shape = (*sample.shape[:-2], n_a, n_a)
        if arr.shape != expected_shape:
            raise ValueError(f"BF V^K matrix for two_K={two_K} has shape {arr.shape}, expected {expected_shape}")
        required = np.fromiter(required_by_K[two_K], dtype=np.intp)
        if np.any(index_map[required] < 0):
            raise ValueError(f"BF V^K matrix for two_K={two_K} is missing required a labels")
        vk_batched[two_K] = arr if batched else arr[None, :, :]
        vk_index_map[two_K] = index_map

    Vc = np.zeros((n_radial, transform.n_coupled, transform.n_coupled), dtype=dtype) if build_coupled else None
    Vd_perm = np.zeros((n_radial, transform.n_channel, transform.n_channel), dtype=dtype)
    diag_slices: set[tuple[int, int]] = set()

    for block in transform.jp_blocks:
        n_b = block.n_coupled
        Vc_b = np.zeros((n_radial, n_b, n_b), dtype=dtype)
        for term in block.k_terms:
            mat = vk_batched[term.two_K]
            mat_idx = vk_index_map[term.two_K][term.a_indices]
            sub = mat[:, mat_idx[:, None], mat_idx[None, :]]
            scaled = term.t_values[None, :, None] * sub * term.t_values[None, None, :]
            if term.is_full_rows:
                Vc_b += scaled
            else:
                Vc_b[:, term.local_rows[:, None], term.local_rows[None, :]] += scaled

        Vc_b = 0.5 * (Vc_b + Vc_b.conj().swapaxes(-1, -2))
        if Vc is not None:
            sl = block.coupled_slice
            Vc[:, sl, sl] = Vc_b

        # L-sparse stage-3 contraction into contiguous L-grouped Vd_perm slices.
        x_blocks = [Vc_b[:, :, lb.row_slice] @ lb.u_matrix for lb in block.l_blocks]
        for i_l, lb_left in enumerate(block.l_blocks):
            u_left_t = lb_left.u_matrix.T
            sl_l = lb_left.col_slice
            rows_l = lb_left.row_slice
            for j_l in range(i_l + 1):
                contrib = u_left_t @ x_blocks[j_l][:, rows_l, :]
                if i_l == j_l:
                    Vd_perm[:, sl_l, sl_l] += contrib
                    diag_slices.add((sl_l.start, sl_l.stop))
                else:
                    sl_r = block.l_blocks[j_l].col_slice
                    Vd_perm[:, sl_l, sl_r] += contrib
                    Vd_perm[:, sl_r, sl_l] += contrib.conj().swapaxes(-1, -2)

    # Off-diagonal L blocks were accumulated in Hermitian conjugate pairs; symmetrize only diagonal L blocks.
    is_complex = np.iscomplexobj(Vd_perm)
    for start_l, stop_l in diag_slices:
        sl = slice(start_l, stop_l)
        diag_block = Vd_perm[:, sl, sl]
        conj_t = diag_block.conj().swapaxes(-1, -2) if is_complex else diag_block.swapaxes(-1, -2)
        Vd_perm[:, sl, sl] = 0.5 * (diag_block + conj_t)

    inv_perm = transform._channel_inv_perm
    if np.array_equal(inv_perm, np.arange(transform.n_channel)):
        Vd = Vd_perm
    else:
        Vd = np.empty_like(Vd_perm)
        scratch = np.empty((transform.n_channel, transform.n_channel), dtype=dtype)
        for radial_idx in range(n_radial):
            np.take(Vd_perm[radial_idx], inv_perm, axis=0, out=scratch)
            np.take(scratch, inv_perm, axis=1, out=Vd[radial_idx])
    if not batched:
        return (None if Vc is None else Vc[0]), Vd[0]
    return Vc, Vd


def assemble_dressed_potential(
    transform: ElectricTransformBasis,
    vk: BFVKMatrices,
) -> NDArray[np.float64] | NDArray[np.complex128]:
    """Assemble only V_d = U^dagger T-tilde^dagger V^BF T-tilde U without allocating global V_c."""
    _, Vd = _assemble_blocks(transform, vk, build_coupled=False)
    return Vd


@dataclass(frozen=True)
class _DeviceKTerm:
    two_K: int
    mat_idx: jax.Array
    t_values: jax.Array
    local_rows: jax.Array
    is_full_rows: bool


@dataclass(frozen=True)
class _DeviceLBlock:
    row_slice: slice
    col_slice: slice
    u_matrix: jax.Array
    u_transpose: jax.Array


@dataclass(frozen=True)
class _DeviceJPBlock:
    n_coupled: int
    k_terms: tuple[_DeviceKTerm, ...]
    l_blocks: tuple[_DeviceLBlock, ...]


@partial(jax.jit, donate_argnums=(0,))
def _set_vd_slice_device(target: jax.Array, start: int, chunk: jax.Array) -> jax.Array:
    return jax.lax.dynamic_update_slice_in_dim(target, chunk, start, axis=0)


@dataclass(frozen=True)
class ElectricTransformDevice:
    """Device-resident static arrays and compiled XLA chunk kernel for V_d assembly."""

    n_channel: int
    k_order: tuple[int, ...]
    max_jp_coupled: int
    jp_blocks: tuple[_DeviceJPBlock, ...]
    diag_slices: tuple[tuple[int, int], ...]
    inv_perm: jax.Array | None
    assemble_chunk: Callable[[tuple[jax.Array, ...]], jax.Array] = field(repr=False)


def device_electric_transform(
    transform: ElectricTransformBasis,
    a_indices_by_K: Mapping[int, NDArray[np.intp]],
    device: JaxDevice,
) -> ElectricTransformDevice:
    """Place static transform blocks on device and build a fused JIT chunk kernel."""
    n_a_global = len(transform.a_labels)
    k_order = tuple(sorted(a_indices_by_K.keys()))
    k_pos = {two_K: i for i, two_K in enumerate(k_order)}
    index_maps: dict[int, NDArray[np.intp]] = {}
    for two_K, present in a_indices_by_K.items():
        lookup = np.full(n_a_global, -1, dtype=np.intp)
        lookup[present] = np.arange(present.size, dtype=np.intp)
        index_maps[two_K] = lookup

    dev_blocks: list[_DeviceJPBlock] = []
    diag_slices_set: set[tuple[int, int]] = set()
    for block in transform.jp_blocks:
        dev_k_terms = tuple(
            _DeviceKTerm(
                two_K=term.two_K,
                mat_idx=jax.device_put(index_maps[term.two_K][term.a_indices].astype(np.int64), device),
                t_values=jax.device_put(term.t_values, device),
                local_rows=jax.device_put(term.local_rows.astype(np.int64), device),
                is_full_rows=term.is_full_rows,
            )
            for term in block.k_terms
        )
        dev_l_blocks = tuple(
            _DeviceLBlock(
                row_slice=lb.row_slice,
                col_slice=lb.col_slice,
                u_matrix=jax.device_put(lb.u_matrix, device),
                u_transpose=jax.device_put(np.ascontiguousarray(lb.u_matrix.T), device),
            )
            for lb in block.l_blocks
        )
        for lb in block.l_blocks:
            diag_slices_set.add((lb.col_slice.start, lb.col_slice.stop))
        dev_blocks.append(_DeviceJPBlock(block.n_coupled, dev_k_terms, dev_l_blocks))

    dev_blocks_tuple = tuple(dev_blocks)
    diag_slices = tuple(sorted(diag_slices_set))
    inv_perm_np = transform._channel_inv_perm
    inv_perm = None if np.array_equal(inv_perm_np, np.arange(transform.n_channel)) else jax.device_put(inv_perm_np.astype(np.int64), device)
    n_channel = transform.n_channel
    max_jp_coupled = max((b.n_coupled for b in dev_blocks_tuple), default=0)

    @jax.jit
    def _assemble_chunk(vk_tuple: tuple[jax.Array, ...]) -> jax.Array:
        n_radial = vk_tuple[0].shape[0]
        dtype = jnp.result_type(*vk_tuple)
        is_complex = jnp.issubdtype(dtype, jnp.complexfloating)
        vd_perm = jnp.zeros((n_radial, n_channel, n_channel), dtype=dtype)

        for block in dev_blocks_tuple:
            vc_b = jnp.zeros((n_radial, block.n_coupled, block.n_coupled), dtype=dtype)
            for term in block.k_terms:
                mat = vk_tuple[k_pos[term.two_K]]
                sub = mat[:, term.mat_idx[:, None], term.mat_idx[None, :]]
                scaled = term.t_values[None, :, None] * sub * term.t_values[None, None, :]
                if term.is_full_rows:
                    vc_b = vc_b + scaled
                else:
                    vc_b = vc_b.at[:, term.local_rows[:, None], term.local_rows[None, :]].add(scaled)
            vc_b = 0.5 * (vc_b + (jnp.conj(vc_b) if is_complex else vc_b).swapaxes(-1, -2))

            x_blocks = [vc_b[:, :, lb.row_slice] @ lb.u_matrix for lb in block.l_blocks]
            for i_l, lb_left in enumerate(block.l_blocks):
                sl_l = lb_left.col_slice
                rows_l = lb_left.row_slice
                for j_l in range(i_l + 1):
                    contrib = lb_left.u_transpose @ x_blocks[j_l][:, rows_l, :]
                    if i_l == j_l:
                        vd_perm = vd_perm.at[:, sl_l, sl_l].add(contrib)
                    else:
                        sl_r = block.l_blocks[j_l].col_slice
                        vd_perm = vd_perm.at[:, sl_l, sl_r].add(contrib)
                        partner = jnp.conj(contrib) if is_complex else contrib
                        vd_perm = vd_perm.at[:, sl_r, sl_l].add(partner.swapaxes(-1, -2))

        for start_l, stop_l in diag_slices:
            sl = slice(start_l, stop_l)
            diag_block = vd_perm[:, sl, sl]
            conj_t = (jnp.conj(diag_block) if is_complex else diag_block).swapaxes(-1, -2)
            vd_perm = vd_perm.at[:, sl, sl].set(0.5 * (diag_block + conj_t))

        if inv_perm is None:
            return vd_perm
        return vd_perm[:, inv_perm[:, None], inv_perm[None, :]]

    return ElectricTransformDevice(
        n_channel=n_channel,
        k_order=k_order,
        max_jp_coupled=max_jp_coupled,
        jp_blocks=dev_blocks_tuple,
        diag_slices=diag_slices,
        inv_perm=inv_perm,
        assemble_chunk=_assemble_chunk,
    )


def assemble_dressed_potential_device(
    handle: ElectricTransformDevice,
    vk_device: Mapping[int, jax.Array],
    device: JaxDevice,
) -> jax.Array:
    """Assemble V_d on a JAX device in VRAM-bounded fused XLA radial chunks."""
    if not handle.k_order:
        return jnp.zeros((0, handle.n_channel, handle.n_channel), dtype=jnp.float64, device=device)
    sample = vk_device[handle.k_order[0]]
    batched = sample.ndim == 3
    n_radial = sample.shape[0] if batched else 1
    vk_tuple = tuple(vk_device[two_K] if batched else vk_device[two_K][None, :, :] for two_K in handle.k_order)
    dtype = jnp.result_type(*vk_tuple)
    itemsize = np.dtype(dtype).itemsize

    if n_radial == 0:
        empty = jnp.zeros((0, handle.n_channel, handle.n_channel), dtype=dtype, device=device)
        return empty

    from pyticc.matrix.interaction.projection import kernel_budget_bytes

    budget = kernel_budget_bytes()
    # Account for Vd_perm_chunk + Vd_chunk (if permuted) + Vc_b_chunk scratch.
    perm_factor = 1 if handle.inv_perm is None else 2
    bytes_per_r = max(1, (perm_factor * handle.n_channel**2 + 2 * handle.max_jp_coupled**2) * itemsize)
    radial_chunk = max(1, min(n_radial, budget // bytes_per_r))

    if radial_chunk >= n_radial:
        vd = handle.assemble_chunk(vk_tuple)
        return vd if batched else vd[0]

    vd = jnp.empty((n_radial, handle.n_channel, handle.n_channel), dtype=dtype, device=device)
    for start in range(0, n_radial, radial_chunk):
        stop = min(start + radial_chunk, n_radial)
        chunk = handle.assemble_chunk(tuple(arr[start:stop] for arr in vk_tuple))
        vd = _set_vd_slice_device(vd, start, chunk)
        vd.block_until_ready()
    return vd if batched else vd[0]


def assemble_potential(
    transform: ElectricTransformBasis,
    vk: BFVKMatrices,
) -> tuple[NDArray[np.float64] | NDArray[np.complex128], NDArray[np.float64] | NDArray[np.complex128]]:
    r"""
    Assemble V_c = T-tilde^dagger V^BF T-tilde and V_d = U^dagger V_c U.

    Inputs:
        transform: ElectricTransformBasis - block-structured T-tilde and U matrices
        vk: BFVKMatrices - BF V^K blocks on the transform's a labels

    Returns:
        V_c, V_d: arrays - coupled-basis and field-dressed-basis potentials,
            shape (n_R, n, n) or (n, n)
    """
    Vc, Vd = _assemble_blocks(transform, vk, build_coupled=True)
    assert Vc is not None
    return Vc, Vd


def adapt_electric_transform(
    transform: ElectricTransformBasis,
    adapted_basis: FSElectricChannelBasis,
    adaptation_matrix: NDArray[np.float64],
) -> ElectricTransformBasis:
    """Fold an L-conserving orthonormal channel projection Q into LBlock.u_matrix."""
    Q = np.asarray(adaptation_matrix, dtype=np.float64)
    if Q.shape != (transform.n_channel, adapted_basis.n_channel):
        raise ValueError(f"adaptation_matrix has shape {Q.shape}, expected {(transform.n_channel, adapted_basis.n_channel)}")

    adapt_cols_by_l: dict[int, NDArray[np.intp]] = {}
    for ch_idx, ch in enumerate(adapted_basis):
        adapt_cols_by_l.setdefault(ch.l, []).append(ch_idx)  # type: ignore[arg-type]
    ordered_ells = sorted(adapt_cols_by_l)
    adapt_col_arrays = {ell: np.asarray(adapt_cols_by_l[ell], dtype=np.intp) for ell in ordered_ells}

    adapt_col_slice_by_l: dict[int, slice] = {}
    channel_perm_parts: list[NDArray[np.intp]] = []
    offset = 0
    for ell in ordered_ells:
        cols = adapt_col_arrays[ell]
        adapt_col_slice_by_l[ell] = slice(offset, offset + cols.size)
        channel_perm_parts.append(cols)
        offset += cols.size
    channel_perm = np.concatenate(channel_perm_parts) if channel_perm_parts else np.empty(0, dtype=np.intp)
    channel_inv_perm = np.empty(adapted_basis.n_channel, dtype=np.intp)
    if channel_perm.size:
        channel_inv_perm[channel_perm] = np.arange(adapted_basis.n_channel, dtype=np.intp)
    channel_inv_perm.setflags(write=False)

    # Pre-slice Q per l using the exact source column ordering stored on transform's LBlocks.
    q_by_l: dict[int, NDArray[np.float64]] = {}
    src_cols_by_l: dict[int, NDArray[np.intp]] = {}
    for block in transform.jp_blocks:
        for lb in block.l_blocks:
            if lb.l not in src_cols_by_l:
                src_cols_by_l[lb.l] = lb.channel_cols
    for ell, adapt_cols in adapt_col_arrays.items():
        src_cols = src_cols_by_l.get(ell)
        if src_cols is None:
            raise ValueError(f"Transform has no source channels for orbital angular momentum l={ell}")
        q_by_l[ell] = np.ascontiguousarray(Q[np.ix_(src_cols, adapt_cols)], dtype=np.float64)

    new_jp_blocks: list[JPBlockTransform] = []
    active_jps: set[tuple[int, int]] = set()
    for block in transform.jp_blocks:
        new_l_blocks: list[LBlock] = []
        for lb in block.l_blocks:
            q_sub = q_by_l.get(lb.l)
            if q_sub is None or q_sub.shape[1] == 0:
                continue
            u_adapted = lb.u_matrix @ q_sub
            if u_adapted.size == 0 or float(np.max(np.abs(u_adapted))) < 1e-14:
                continue
            u_adapted.setflags(write=False)
            new_l_blocks.append(
                LBlock(
                    l=lb.l,
                    row_slice=lb.row_slice,
                    col_slice=adapt_col_slice_by_l[lb.l],
                    channel_cols=adapt_col_arrays[lb.l],
                    u_matrix=u_adapted,
                )
            )
        if new_l_blocks:
            active_jps.add((block.two_J, block.parity))
            new_jp_blocks.append(
                JPBlockTransform(
                    two_J=block.two_J,
                    parity=block.parity,
                    coupled_slice=block.coupled_slice,
                    k_terms=block.k_terms,
                    l_blocks=tuple(new_l_blocks),
                )
            )

    retained_bf = tuple(state for state in transform.bf if (state.two_J, state.parity) in active_jps)
    return ElectricTransformBasis(
        monomer_X=transform.monomer_X,
        monomer_Y=transform.monomer_Y,
        channels=adapted_basis,
        coupled=transform.coupled,
        bf=retained_bf,
        a_labels=transform.a_labels,
        jp_blocks=tuple(new_jp_blocks),
        _channel_inv_perm=channel_inv_perm,
    )


def reflection_matrix(
    transform: ElectricTransformBasis,
    transform_minus: ElectricTransformBasis | None = None,
) -> NDArray[np.float64]:
    r"""
    Return the field-dressed SF reflection matrix between fixed +M and -M blocks.

    Formula:
        In the SF coupled basis the reflection acts as

        M|aL;JM> = P (-1)^(J-M) |aL;J,-M>.

        With U the SF coupled-to-field-dressed transformation, the channel-basis
        reflection is

        R_minus,plus = U_minus^dagger diag[P (-1)^(J-M)] U_plus.

        For M=0, ``transform_minus`` may be omitted and R is square.

    Inputs:
        transform: ElectricTransformBasis - +M transform
        transform_minus: ElectricTransformBasis | None - -M transform; None
            requires the +M block to have two_M=0

    Returns:
        matrix: NDArray[np.float64] - reflection matrix with shape
            (n_channel_minus, n_channel_plus)
    """
    two_M = transform.channels.two_M
    if transform_minus is None:
        if two_M != 0:
            raise ValueError("A -M transform is required when two_M is nonzero")
        transform_minus = transform
    else:
        if transform_minus.monomer_X is not transform.monomer_X or transform_minus.monomer_Y is not transform.monomer_Y:
            raise ValueError("Reflection transforms must share the same field-free monomer basis objects")
        if transform_minus.channels.two_M != -two_M:
            raise ValueError(f"Reflection transforms must have opposite two_M, but got {two_M} and {transform_minus.channels.two_M}")
        if transform_minus.channels.molecule_exchange != transform.channels.molecule_exchange:
            raise ValueError("Reflection transforms must share the same molecule_exchange sector")

    minus_jp_map = {(b.two_J, b.parity): b for b in transform_minus.jp_blocks}
    matrix = np.zeros((transform_minus.n_channel, transform.n_channel), dtype=np.float64)

    for plus_block in transform.jp_blocks:
        minus_block = minus_jp_map.get((plus_block.two_J, plus_block.parity))
        if minus_block is None:
            continue
        sign = plus_block.parity * (-1.0 if ((plus_block.two_J - two_M) // 2) % 2 else 1.0)
        minus_l_map = {lb.l: lb for lb in minus_block.l_blocks}
        plus_states = transform.coupled[plus_block.coupled_slice]
        minus_states = transform_minus.coupled[minus_block.coupled_slice]
        for lb_plus in plus_block.l_blocks:
            lb_minus = minus_l_map.get(lb_plus.l)
            if lb_minus is None:
                continue
            p_rows = plus_states[lb_plus.row_slice]
            m_rows = minus_states[lb_minus.row_slice]
            if len(p_rows) == len(m_rows) and all(a.a == b.a for a, b in zip(p_rows, m_rows, strict=True)):
                contrib = sign * (lb_minus.u_matrix.T @ lb_plus.u_matrix)
            else:
                m_a_map = {state.a: idx for idx, state in enumerate(m_rows)}
                p_idx = []
                m_idx = []
                for pi, state in enumerate(p_rows):
                    mi = m_a_map.get(state.a)
                    if mi is not None:
                        p_idx.append(pi)
                        m_idx.append(mi)
                if not p_idx:
                    continue
                contrib = sign * (lb_minus.u_matrix[m_idx].T @ lb_plus.u_matrix[p_idx])
            matrix[np.ix_(lb_minus.channel_cols, lb_plus.channel_cols)] += contrib

    return 0.5 * (matrix + matrix.T) if two_M == 0 else matrix


def reflection_eigenbasis(matrix: NDArray[np.float64], *, atol: float = 1e-10) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return orthonormal +/-1 reflection eigenbases diagonalized per connected component.

    Diagonalizing each connected component separately preserves sharp channel
    quantum numbers (l, E_int) instead of mixing degenerate eigenvalues across sectors.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Reflection matrix must be square")
    n = matrix.shape[0]
    sym = 0.5 * (matrix + matrix.T)
    if n == 0:
        empty = np.empty((0, 0), dtype=np.float64)
        return empty, empty.copy()

    visited = np.zeros(n, dtype=bool)
    plus_list: list[NDArray[np.float64]] = []
    minus_list: list[NDArray[np.float64]] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        comp: list[int] = []
        visited[start] = True
        while stack:
            node = stack.pop()
            comp.append(node)
            for neighbor in np.flatnonzero(np.abs(sym[node]) > atol):
                idx = int(neighbor)
                if not visited[idx]:
                    visited[idx] = True
                    stack.append(idx)
        comp.sort()
        idx_arr = np.asarray(comp, dtype=np.intp)
        sub = sym[np.ix_(idx_arr, idx_arr)]
        eigenvalues, eigenvectors = np.linalg.eigh(sub)
        if np.max(np.abs(np.abs(eigenvalues) - 1.0)) > atol:
            raise ValueError("Reflection matrix does not have +/-1 eigenvalues")
        for col_idx, val in enumerate(eigenvalues):
            vec = np.zeros(n, dtype=np.float64)
            vec[idx_arr] = eigenvectors[:, col_idx]
            if val > 0.0:
                plus_list.append(vec)
            else:
                minus_list.append(vec)

    plus = np.column_stack(plus_list) if plus_list else np.empty((n, 0), dtype=np.float64)
    minus = np.column_stack(minus_list) if minus_list else np.empty((n, 0), dtype=np.float64)
    return plus, minus


# ----------------------------------------------------------------------------------------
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
    if vk.monomer_X is not plan.monomer_X or vk.monomer_Y is not plan.monomer_Y:
        raise ValueError("BF V^K matrices and the shared plan must use the same field-free monomers")
    if not plan.jp_blocks:
        return ()

    if vk.a_labels is plan.a_labels or vk.a_labels == plan.a_labels:
        p_to_vk_a = np.arange(len(plan.a_labels), dtype=np.intp)
    else:
        a_map = {label: i for i, label in enumerate(vk.a_labels)}
        p_to_vk_a = np.asarray([a_map[label] for label in plan.a_labels], dtype=np.intp)

    required_K = {term.two_K for block in plan.jp_blocks for term in block.k_terms}
    matrices = {two_K: np.asarray(vk.matrices[two_K]) for two_K in required_K}
    sample = next(iter(matrices.values()))
    batched = sample.ndim == 3
    n_radial = sample.shape[0] if batched else 1
    dtype = np.result_type(*[arr.dtype for arr in matrices.values()])
    is_complex = np.issubdtype(dtype, np.complexfloating)

    vk_batched: dict[int, NDArray[np.float64] | NDArray[np.complex128]] = {}
    vk_index_map: dict[int, NDArray[np.intp]] = {}
    for two_K, arr in matrices.items():
        present = None if vk.a_indices_by_K is None else vk.a_indices_by_K.get(two_K)
        if present is None:
            vk_index_map[two_K] = p_to_vk_a
        else:
            lookup = np.full(len(vk.a_labels), -1, dtype=np.intp)
            lookup[present] = np.arange(present.size, dtype=np.intp)
            vk_index_map[two_K] = lookup[p_to_vk_a]
        vk_batched[two_K] = arr if batched else arr[None, :, :]

    vc_blocks: list[NDArray[np.float64] | NDArray[np.complex128]] = []
    for block in plan.jp_blocks:
        n_b = block.n_coupled
        vc_b = np.zeros((n_radial, n_b, n_b), dtype=dtype)
        for term in block.k_terms:
            mat = vk_batched[term.two_K]
            mat_idx = vk_index_map[term.two_K][term.a_indices]
            sub = mat[:, mat_idx[:, None], mat_idx[None, :]]
            scaled = term.t_values[None, :, None] * sub * term.t_values[None, None, :]
            if term.is_full_rows:
                vc_b += scaled
            else:
                vc_b[:, term.local_rows[:, None], term.local_rows[None, :]] += scaled
        conj_t = vc_b.conj().swapaxes(-1, -2) if is_complex else vc_b.swapaxes(-1, -2)
        vc_b = 0.5 * (vc_b + conj_t)
        vc_blocks.append(vc_b)
    return tuple(vc_blocks)


def assemble_dressed_from_coupled(
    field_proj: FieldDressedProjection,
    vc_blocks: tuple[NDArray[np.float64] | NDArray[np.complex128], ...],
) -> NDArray[np.float64] | NDArray[np.complex128]:
    """Assemble one field's V_d = U^dagger V_c U from precomputed shared V_c blocks."""
    n_radial = vc_blocks[0].shape[0] if vc_blocks else 0
    dtype = vc_blocks[0].dtype if vc_blocks else np.dtype(np.float64)
    is_complex = np.issubdtype(dtype, np.complexfloating)
    n_ch = field_proj.n_channel
    vd_perm = np.zeros((n_radial, n_ch, n_ch), dtype=dtype)

    for entry in field_proj.jp_entries:
        vc_b = vc_blocks[entry.jp_index]
        x_blocks = [vc_b[:, :, lb.row_slice] @ lb.u_matrix for lb in entry.l_blocks]
        for i_l, lb_left in enumerate(entry.l_blocks):
            u_left_t = lb_left.u_matrix.T
            sl_l = lb_left.col_slice
            rows_l = lb_left.row_slice
            for j_l in range(i_l + 1):
                contrib = u_left_t @ x_blocks[j_l][:, rows_l, :]
                if i_l == j_l:
                    vd_perm[:, sl_l, sl_l] += contrib
                else:
                    sl_r = entry.l_blocks[j_l].col_slice
                    vd_perm[:, sl_l, sl_r] += contrib
                    partner = contrib.conj() if is_complex else contrib
                    vd_perm[:, sl_r, sl_l] += partner.swapaxes(-1, -2)

    for start_l, stop_l in field_proj.diag_slices:
        sl = slice(start_l, stop_l)
        diag_block = vd_perm[:, sl, sl]
        conj_t = diag_block.conj().swapaxes(-1, -2) if is_complex else diag_block.swapaxes(-1, -2)
        vd_perm[:, sl, sl] = 0.5 * (diag_block + conj_t)

    inv_perm = field_proj.inv_perm
    if np.array_equal(inv_perm, np.arange(n_ch)):
        return vd_perm
    vd = np.empty_like(vd_perm)
    scratch = np.empty((n_ch, n_ch), dtype=dtype)
    for radial_idx in range(n_radial):
        np.take(vd_perm[radial_idx], inv_perm, axis=0, out=scratch)
        np.take(scratch, inv_perm, axis=1, out=vd[radial_idx])
    return vd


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
    n_a_global = len(plan.a_labels)
    k_order = tuple(sorted(a_indices_by_K.keys()))
    k_pos = {two_K: i for i, two_K in enumerate(k_order)}
    index_maps: dict[int, NDArray[np.intp]] = {}
    for two_K, present in a_indices_by_K.items():
        lookup = np.full(n_a_global, -1, dtype=np.intp)
        lookup[present] = np.arange(present.size, dtype=np.intp)
        index_maps[two_K] = lookup

    dev_jp_specs: list[tuple[int, tuple[_DeviceKTerm, ...]]] = []
    for block in plan.jp_blocks:
        dev_k_terms = tuple(
            _DeviceKTerm(
                two_K=term.two_K,
                mat_idx=jax.device_put(index_maps[term.two_K][term.a_indices].astype(np.int64), device),
                t_values=jax.device_put(term.t_values, device),
                local_rows=jax.device_put(term.local_rows.astype(np.int64), device),
                is_full_rows=term.is_full_rows,
            )
            for term in block.k_terms
        )
        dev_jp_specs.append((block.n_coupled, dev_k_terms))
    dev_jp_tuple = tuple(dev_jp_specs)

    @jax.jit
    def _assemble_vc_chunk(vk_tuple: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        n_radial = vk_tuple[0].shape[0]
        dtype = jnp.result_type(*vk_tuple)
        is_complex = jnp.issubdtype(dtype, jnp.complexfloating)
        out: list[jax.Array] = []
        for n_coupled, k_terms in dev_jp_tuple:
            vc_b = jnp.zeros((n_radial, n_coupled, n_coupled), dtype=dtype)
            for term in k_terms:
                mat = vk_tuple[k_pos[term.two_K]]
                sub = mat[:, term.mat_idx[:, None], term.mat_idx[None, :]]
                scaled = term.t_values[None, :, None] * sub * term.t_values[None, None, :]
                if term.is_full_rows:
                    vc_b = vc_b + scaled
                else:
                    vc_b = vc_b.at[:, term.local_rows[:, None], term.local_rows[None, :]].add(scaled)
            conj_t = (jnp.conj(vc_b) if is_complex else vc_b).swapaxes(-1, -2)
            out.append(0.5 * (vc_b + conj_t))
        return tuple(out)

    def _build_field_device(fp: FieldDressedProjection) -> FieldDressedProjectionDevice:
        dev_entries = tuple(
            (
                entry.jp_index,
                tuple(
                    _DeviceLBlock(
                        row_slice=lb.row_slice,
                        col_slice=lb.col_slice,
                        u_matrix=jax.device_put(lb.u_matrix, device),
                        u_transpose=jax.device_put(np.ascontiguousarray(lb.u_matrix.T), device),
                    )
                    for lb in entry.l_blocks
                ),
            )
            for entry in fp.jp_entries
        )
        inv_perm = None if np.array_equal(fp.inv_perm, np.arange(fp.n_channel)) else jax.device_put(fp.inv_perm.astype(np.int64), device)
        diag_slices = fp.diag_slices
        n_channel = fp.n_channel

        @jax.jit
        def _assemble_vd_chunk(vc_tuple: tuple[jax.Array, ...]) -> jax.Array:
            n_radial = vc_tuple[0].shape[0]
            dtype = vc_tuple[0].dtype
            is_complex = jnp.issubdtype(dtype, jnp.complexfloating)
            vd_perm = jnp.zeros((n_radial, n_channel, n_channel), dtype=dtype)
            for jp_index, l_blocks in dev_entries:
                vc_b = vc_tuple[jp_index]
                x_blocks = [vc_b[:, :, lb.row_slice] @ lb.u_matrix for lb in l_blocks]
                for i_l, lb_left in enumerate(l_blocks):
                    sl_l = lb_left.col_slice
                    rows_l = lb_left.row_slice
                    for j_l in range(i_l + 1):
                        contrib = lb_left.u_transpose @ x_blocks[j_l][:, rows_l, :]
                        if i_l == j_l:
                            vd_perm = vd_perm.at[:, sl_l, sl_l].add(contrib)
                        else:
                            sl_r = l_blocks[j_l].col_slice
                            vd_perm = vd_perm.at[:, sl_l, sl_r].add(contrib)
                            partner = jnp.conj(contrib) if is_complex else contrib
                            vd_perm = vd_perm.at[:, sl_r, sl_l].add(partner.swapaxes(-1, -2))
            for start_l, stop_l in diag_slices:
                sl = slice(start_l, stop_l)
                diag_block = vd_perm[:, sl, sl]
                conj_t = (jnp.conj(diag_block) if is_complex else diag_block).swapaxes(-1, -2)
                vd_perm = vd_perm.at[:, sl, sl].set(0.5 * (diag_block + conj_t))
            if inv_perm is None:
                return vd_perm
            return vd_perm[:, inv_perm[:, None], inv_perm[None, :]]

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
