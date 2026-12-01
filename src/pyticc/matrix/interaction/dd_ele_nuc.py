"""Analytic body-fixed electron-nuclear magnetic dipole interaction for atoms and diatoms (Paper §5.4).

Uses K-block-diagonal construction, storage, and per-K-block evaluation to minimize
Host RAM and GPU VRAM for large (e.g. ~10,000-channel) hyperfine bases.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cache
from math import factorial, sqrt
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import clebsch_gordan_half
from pyticc.spin.atom import AtomFSBasis, atomic_reduced_element
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.diatom import DiatomFSBasis, rovibronic_reduced_element
from pyticc.spin.interactions import DD_ELE_NUC_COEFF, DDMonomer, EleNucDD
from pyticc.spin.monomer import SpinMonomerBasis
from pyticc.spin.nuclear import nuclear_reduced_element, w3, w6


def _validate_channel_indices(basis: SpinChannelBasis, channel_indices: Sequence[int] | None) -> tuple[int, ...]:
    if not isinstance(basis, SpinChannelBasis):
        raise TypeError("Expected a SpinChannelBasis")
    if channel_indices is None:
        return tuple(range(len(basis)))
    indices = tuple(channel_indices)
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in indices):
        raise ValueError("Channel indices must be integers")
    if any(i < 0 or i >= len(basis) for i in indices):
        raise IndexError("Channel index out of range")
    if len(set(indices)) != len(indices):
        raise ValueError("Channel indices must be unique")
    return tuple(int(i) for i in indices)


@dataclass(frozen=True)
class EleNucDDKBlock:
    """One conserved-K diagonal block of the analytic electron-nuclear DD operator."""

    two_K: int
    positions: NDArray[np.int64]  # global channel indices in basis, shape (n_k,)
    coefficients: NDArray[np.float64]  # shape (n_poly_k, n_k, n_k), Hartree * bohr^(n+3)


@dataclass(frozen=True)
class EleNucDDBasis:
    """Reusable K-block-diagonal analytic electron-nuclear DD matrix: V(R) = sum_n A[n] / R^(n+3)."""

    basis: SpinChannelBasis
    blocks: tuple[EleNucDDKBlock, ...]
    max_offset: float

    @property
    def n_bytes(self) -> int:
        """Return total coefficient storage across all K blocks, in bytes."""
        return sum(b.coefficients.nbytes for b in self.blocks)

    def evaluate(self, R: float | NDArray[np.float64], channel_indices: Sequence[int] | None = None) -> NDArray[np.float64]:
        indices = _validate_channel_indices(self.basis, channel_indices)
        radial = np.asarray(R, dtype=float)
        if radial.ndim > 1 or not np.all(np.isfinite(radial)) or np.any(radial <= self.max_offset):
            raise ValueError(f"dd_ele_nuc requires scalar/1D finite R > {self.max_offset} bohr")
        n_sel = len(indices)
        out_shape = (n_sel, n_sel) if radial.ndim == 0 else (radial.size, n_sel, n_sel)
        out = np.zeros(out_shape, dtype=np.float64)
        if not self.blocks or not n_sel:
            return out

        max_poly = max(b.coefficients.shape[0] for b in self.blocks)
        powers = radial[..., None] ** (-np.arange(3, 3 + max_poly, dtype=float))
        pos_map = {global_idx: out_idx for out_idx, global_idx in enumerate(indices)}

        for block in self.blocks:
            local_sel = []
            out_sel = []
            for loc, glob in enumerate(block.positions):
                mapped = pos_map.get(int(glob))
                if mapped is not None:
                    local_sel.append(loc)
                    out_sel.append(mapped)
            if not local_sel:
                continue
            loc_arr = np.asarray(local_sel, dtype=np.int64)
            out_arr = np.asarray(out_sel, dtype=np.int64)
            n_poly = block.coefficients.shape[0]
            sub = (
                block.coefficients
                if len(loc_arr) == block.positions.size and np.array_equal(loc_arr, np.arange(block.positions.size))
                else block.coefficients[:, loc_arr][:, :, loc_arr]
            )
            vals = np.einsum("...n,nij->...ij", powers[..., :n_poly], sub, optimize=True)
            out[..., out_arr[:, None], out_arr[None, :]] = vals
        return out

    def evaluate_device(self, R: NDArray[np.float64], device: JaxDevice, channel_indices: Sequence[int] | None = None) -> jax.Array:
        indices = _validate_channel_indices(self.basis, channel_indices)
        radial = np.asarray(R, dtype=float)
        if radial.ndim != 1 or not np.all(np.isfinite(radial)) or np.any(radial <= self.max_offset):
            raise ValueError(f"dd_ele_nuc device evaluation requires finite 1D R > {self.max_offset} bohr")
        n_sel = len(indices)
        out = jnp.zeros((radial.size, n_sel, n_sel), dtype=jnp.float64, device=device)
        if not self.blocks or not n_sel or not radial.size:
            return out

        max_poly = max(b.coefficients.shape[0] for b in self.blocks)
        rr = jax.device_put(radial, device)
        powers = rr[:, None] ** (-jnp.arange(3, 3 + max_poly, dtype=jnp.float64))
        pos_map = {global_idx: out_idx for out_idx, global_idx in enumerate(indices)}

        for block in self.blocks:
            local_sel = []
            out_sel = []
            for loc, glob in enumerate(block.positions):
                mapped = pos_map.get(int(glob))
                if mapped is not None:
                    local_sel.append(loc)
                    out_sel.append(mapped)
            if not local_sel:
                continue
            loc_arr = np.asarray(local_sel, dtype=np.int64)
            out_arr = jax.device_put(np.asarray(out_sel, dtype=np.int64), device)
            n_poly = block.coefficients.shape[0]
            sub_host = (
                block.coefficients
                if len(loc_arr) == block.positions.size and np.array_equal(loc_arr, np.arange(block.positions.size))
                else block.coefficients[:, loc_arr][:, :, loc_arr]
            )
            sub_dev = jax.device_put(sub_host, device)
            vals = jnp.einsum("rn,nij->rij", powers[:, :n_poly], sub_dev)
            out = out.at[:, out_arr[:, None], out_arr[None, :]].set(vals)
            out.block_until_ready()
        return out


def _source_has_moment(monomer: SpinMonomerBasis, model: DDMonomer) -> bool:
    if isinstance(monomer.fs, AtomFSBasis):
        return bool(model.ele_g_spin * monomer.fs.two_S != 0.0 or model.ele_g_orb * monomer.fs.two_L != 0.0)
    assert isinstance(monomer.fs, DiatomFSBasis)
    return bool(model.ele_g_spin * monomer.fs.two_S != 0.0 or model.ele_g_orb * monomer.fs.two_lambda_abs != 0.0)


def _target_has_nuclear_moment(monomer: SpinMonomerBasis, model: DDMonomer) -> bool:
    if monomer.nuclear is None:
        return False
    return any(g * s != 0.0 for g, s in zip(model.nuc_g, monomer.nuclear.two_spins, strict=True))


def prepare(basis: SpinChannelBasis, interaction: EleNucDD) -> EleNucDDBasis:
    """Prepare the complete analytic electron-nuclear DD operator stored block-by-K."""
    _validate_channel_indices(basis, None)
    if not isinstance(interaction, EleNucDD):
        raise TypeError("Expected EleNucDD")
    monomers = (basis.monomer_X, basis.monomer_Y)
    magnetic = (interaction.monomer_X, interaction.monomer_Y)
    for monomer, model in zip(monomers, magnetic, strict=True):
        expected_sites = 1 if monomer.is_atom else 2
        if model.n_sites != expected_sites:
            raise ValueError(f"{monomer.kind} monomer requires a {expected_sites}-site DDMonomer, got {model.n_sites}")
        if monomer.nuclear is not None and monomer.nuclear.exchange_parity is not None:
            if model.masses[0] != model.masses[1] or model.nuc_g[0] != model.nuc_g[1]:
                raise ValueError("Equivalent nuclei require identical site masses and nuclear g factors")
    if basis.exchange is not None and magnetic[0] != magnetic[1]:
        raise ValueError("Complete-monomer exchange requires identical DDMonomer inputs for X and Y")

    source_basis = basis if basis.exchange is None else replace(basis, channels=basis.exchange.source_channels, exchange=None)
    n_source = len(source_basis)
    max_offset = 0.0
    signed_K_list = [dict(source_basis.signed_K_components(idx)) for idx in range(n_source)]

    # Group source channel positions by conserved two_K
    source_by_K: dict[int, list[int]] = {}
    for idx, ch in enumerate(source_basis):
        source_by_K.setdefault(ch.two_K, []).append(idx)

    # Per-K coefficient accumulators: two_K -> list of (n_k, n_k) arrays (one per polynomial power n)
    k_positions_source: dict[int, NDArray[np.int64]] = {k: np.asarray(idxs, dtype=np.int64) for k, idxs in source_by_K.items()}
    k_local_lookup: dict[int, dict[int, int]] = {k: {glob: loc for loc, glob in enumerate(idxs)} for k, idxs in source_by_K.items()}
    k_matrices: dict[int, list[NDArray[np.float64]]] = {}

    for source_index, target_index, direction in ((0, 1, 1), (1, 0, -1)):
        source_mon, target_mon = monomers[source_index], monomers[target_index]
        source_model, target_model = magnetic[source_index], magnetic[target_index]
        if interaction.scale == 0.0 or not _source_has_moment(source_mon, source_model) or not _target_has_nuclear_moment(target_mon, target_model):
            continue
        if target_mon.is_diatom:
            target_grid = np.asarray(target_mon.vib.grids)
            if not np.all(np.isfinite(target_grid)) or np.any(target_grid <= 0):
                raise ValueError("dd_ele_nuc requires finite positive target bond-length nodes in bohr")
            offset = max(abs(f) * float(np.max(target_grid)) for f in target_model.site_fractions)
            max_offset = max(max_offset, offset)

        source = MonomerFactors(source_mon, source_model)
        target = MonomerFactors(target_mon, target_model, direction)

        by_K: dict[int, dict[tuple[tuple[int, int], tuple[int, int]], list[int]]] = {}
        source_levels: set[tuple[int, int]] = set()
        target_levels: set[tuple[int, int]] = set()
        for idx, ch in enumerate(source_basis):
            labels = ((ch.block_X, ch.tau_X), (ch.block_Y, ch.tau_Y))
            sp_lvl, tp_lvl = labels[source_index], labels[target_index]
            source_levels.add(sp_lvl)
            target_levels.add(tp_lvl)
            by_K.setdefault(ch.two_K, {}).setdefault((sp_lvl, tp_lvl), []).append(idx)

        source_tables: dict[tuple[tuple[int, int], tuple[int, int]], dict[int, dict[int, float]]] = {}
        for sp_lvl in source_levels:
            fsp = source_mon.blocks[sp_lvl[0]].two_f
            for sk_lvl in source_levels:
                if source.ele_reduced(*sp_lvl, *sk_lvl) == 0.0:
                    continue
                fsk = source_mon.blocks[sk_lvl[0]].two_f
                p_map: dict[int, dict[int, float]] = {}
                for p in (-1, 0, 1):
                    ms_map: dict[int, float] = {}
                    for ms in range(-fsk, fsk + 1, 2):
                        msp = ms + 2 * p
                        if abs(msp) > fsp:
                            continue
                        val = source.ele(*sp_lvl, msp, *sk_lvl, ms, p)
                        if val != 0.0:
                            ms_map[ms] = val
                    if ms_map:
                        p_map[p] = ms_map
                if p_map:
                    source_tables[(sp_lvl, sk_lvl)] = p_map

        target_tables: dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, dict[int, dict[int, NDArray[np.float64]]]]] = {}
        for tp_lvl in target_levels:
            ftp = target_mon.blocks[tp_lvl[0]].two_f
            for tk_lvl in target_levels:
                ftk = target_mon.blocks[tk_lvl[0]].two_f
                p_map_t: dict[int, dict[int, NDArray[np.float64]]] = {}
                max_len = 0
                for p in (-1, 0, 1):
                    mt_map: dict[int, NDArray[np.float64]] = {}
                    for mt in range(-ftk, ftk + 1, 2):
                        mtp = mt - 2 * p
                        if abs(mtp) > ftp:
                            continue
                        field = np.asarray(target.target(*tp_lvl, mtp, *tk_lvl, mt, p), dtype=float)
                        if field.size and np.any(field != 0.0):
                            mt_map[mt] = field
                            max_len = max(max_len, field.size)
                    if mt_map:
                        p_map_t[p] = mt_map
                if p_map_t:
                    target_tables[(tp_lvl, tk_lvl)] = (max_len, p_map_t)

        for two_K, groups in by_K.items():
            n_k = k_positions_source[two_K].size
            loc_map = k_local_lookup[two_K]
            k_mats = k_matrices.setdefault(two_K, [])
            K_values = (0,) if two_K == 0 else (two_K, -two_K)
            group_keys = sorted(groups.keys())
            cg_cache: dict[tuple[tuple[tuple[int, int], tuple[int, int]], int], tuple[list[int], dict[int, int], NDArray[np.float64]]] = {}
            for gkey in group_keys:
                sp_lvl, tp_lvl = gkey
                rows = groups[gkey]
                fsp = source_mon.blocks[sp_lvl[0]].two_f
                ftp = target_mon.blocks[tp_lvl[0]].two_f
                fx = fsp if source_index == 0 else ftp
                fy = ftp if source_index == 0 else fsp
                for K in K_values:
                    ms_vals = [ms for ms in range(-fsp, fsp + 1, 2) if abs(K - ms) <= ftp]
                    ms_idx = {ms: a for a, ms in enumerate(ms_vals)}
                    cg = np.zeros((len(rows), len(ms_vals)), dtype=float)
                    for i, row in enumerate(rows):
                        w = signed_K_list[row][K]
                        fXY = source_basis[row].two_fXY
                        for a, ms in enumerate(ms_vals):
                            mt = K - ms
                            mx, my = (ms, mt) if source_index == 0 else (mt, ms)
                            cg[i, a] = w * clebsch_gordan_half(fx, mx, fy, my, fXY)
                    cg_cache[(gkey, K)] = (ms_vals, ms_idx, cg)

            for gi, g_bra in enumerate(group_keys):
                sp_lvl, tp_lvl = g_bra
                rows_loc = np.asarray([loc_map[r] for r in groups[g_bra]], dtype=np.int64)
                for gj in range(gi + 1):
                    g_ket = group_keys[gj]
                    sk_lvl, tk_lvl = g_ket
                    s_table = source_tables.get((sp_lvl, sk_lvl))
                    if s_table is None:
                        continue
                    t_entry = target_tables.get((tp_lvl, tk_lvl))
                    if t_entry is None:
                        continue
                    max_len, t_table = t_entry
                    cols_loc = np.asarray([loc_map[c] for c in groups[g_ket]], dtype=np.int64)
                    block = np.zeros((max_len, len(rows_loc), len(cols_loc)), dtype=float)
                    has_nonzero = False
                    for K in K_values:
                        _, msp_idx, cg_bra = cg_cache[(g_bra, K)]
                        ms_ket_vals, _, cg_ket = cg_cache[(g_ket, K)]
                        if cg_bra.shape[1] == 0 or cg_ket.shape[1] == 0:
                            continue
                        mt_tensor = np.zeros((cg_bra.shape[1], cg_ket.shape[1], max_len), dtype=float)
                        k_nonzero = False
                        for p, s_ms_map in s_table.items():
                            t_mt_map = t_table.get(p)
                            if t_mt_map is None:
                                continue
                            for b, ms in enumerate(ms_ket_vals):
                                moment = s_ms_map.get(ms)
                                if moment is None:
                                    continue
                                a = msp_idx.get(ms + 2 * p)
                                if a is None:
                                    continue
                                field = t_mt_map.get(K - ms)
                                if field is None:
                                    continue
                                mt_tensor[a, b, : field.size] += moment * field
                                k_nonzero = True
                        if k_nonzero:
                            block += np.einsum("ia,abn,jb->nij", cg_bra, mt_tensor, cg_ket, optimize=True)
                            has_nonzero = True
                    if not has_nonzero:
                        continue
                    while len(k_mats) < max_len:
                        k_mats.append(np.zeros((n_k, n_k), dtype=float))
                    for n in range(max_len):
                        k_mats[n][np.ix_(rows_loc, cols_loc)] += block[n]
                        if gi != gj:
                            k_mats[n][np.ix_(cols_loc, rows_loc)] += block[n].T

    scale_factor = DD_ELE_NUC_COEFF * interaction.scale
    adapted_by_K: dict[int, list[int]] = {}
    for idx, ch in enumerate(basis):
        adapted_by_K.setdefault(ch.two_K, []).append(idx)

    final_blocks: list[EleNucDDKBlock] = []
    for two_K in sorted(k_matrices.keys()):
        raw_list = k_matrices[two_K]
        if not raw_list:
            continue
        coeffs = np.asarray(raw_list, dtype=np.float64) * scale_factor
        if basis.exchange is not None:
            exchange = basis.exchange
            src_pos = k_positions_source[two_K]
            loc_map = k_local_lookup[two_K]
            perm_loc = np.asarray([loc_map[int(exchange.permutation[g])] for g in src_pos], dtype=np.int64)
            phases_k = exchange.phases[src_pos]
            transformed = coeffs[:, perm_loc[:, None], perm_loc] * phases_k[:, None] * phases_k
            if not np.allclose(
                coeffs,
                transformed,
                atol=128 * np.finfo(float).eps * max(float(np.max(abs(coeffs), initial=0)), np.finfo(float).tiny),
                rtol=2e-12,
            ):
                raise ValueError("dd_ele_nuc violates complete-monomer exchange symmetry")
            out_pos_list = adapted_by_K.get(two_K, [])
            if not out_pos_list:
                continue
            T = np.zeros((src_pos.size, len(out_pos_list)), dtype=np.float64)
            for col, adapted_idx in enumerate(out_pos_list):
                for s_idx, w in zip(exchange.source_indices[adapted_idx], exchange.coefficients[adapted_idx], strict=True):
                    if w != 0.0:
                        T[loc_map[int(s_idx)], col] += float(w)
            coeffs = np.einsum("ai,nab,bj->nij", T, coeffs, T, optimize=True)
            out_pos = np.asarray(out_pos_list, dtype=np.int64)
        else:
            out_pos = k_positions_source[two_K]

        if not np.all(np.isfinite(coeffs)):
            raise ValueError("dd_ele_nuc preparation produced nonfinite coefficients")
        # Trim trailing all-zero polynomial orders
        nonzero_orders = [n for n in range(coeffs.shape[0]) if np.any(coeffs[n] != 0.0)]
        if not nonzero_orders:
            continue
        coeffs = np.ascontiguousarray(coeffs[: nonzero_orders[-1] + 1])
        coeffs.setflags(write=False)
        out_pos.setflags(write=False)
        final_blocks.append(EleNucDDKBlock(two_K, out_pos, coeffs))

    return EleNucDDBasis(basis, tuple(final_blocks), max_offset)


@dataclass(eq=False)
class MonomerFactors:
    """Per-preparation caches of analytic electronic and nuclear-site tensors (atom or diatom)."""

    monomer: SpinMonomerBasis
    magnetic: DDMonomer
    direction: int = 1

    def __post_init__(self) -> None:
        self.ele_reduced = cache(self._ele_reduced)
        self.target = cache(self._target)
        self._effective_nuc = cache(self._effective_nuc)
        self._radial = cache(self._radial)
        self._primitive = cache(self._primitive)

    def _ele_reduced(self, bp: int, tp: int, b: int, t: int) -> float:
        """Return <a' f'||m_ele / mu_B||a f> with nuclear spin as spectator (atom or diatom)."""
        left, right = self.monomer.blocks[bp], self.monomer.blocks[b]
        if left.v != right.v or abs(left.two_f - right.two_f) > 2:
            return 0.0
        result = 0.0
        if isinstance(self.monomer.fs, AtomFSBasis):
            fs = self.monomer.fs
            for up, cp in zip(left.coupled_states, left.coefficients[:, tp], strict=True):
                if cp == 0.0:
                    continue
                jp = fs.two_j_levels[up.fs_block]
                for u, c in zip(right.coupled_states, right.coefficients[:, t], strict=True):
                    if c == 0.0 or up.two_I != u.two_I:
                        continue
                    j = fs.two_j_levels[u.fs_block]
                    factor = (
                        (-1.0) ** ((jp + u.two_I + right.two_f) // 2 + 1)
                        * sqrt((left.two_f + 1) * (right.two_f + 1))
                        * w6(jp, left.two_f, u.two_I, right.two_f, j, 2)
                    )
                    if factor == 0.0:
                        continue
                    moment = -self.magnetic.ele_g_orb * atomic_reduced_element(fs.two_L, fs.two_S, jp, j, "orbital")
                    moment -= self.magnetic.ele_g_spin * atomic_reduced_element(fs.two_L, fs.two_S, jp, j, "spin")
                    result += float(cp * c) * factor * moment
            return result

        for up, cp in zip(left.primitive_states, left.primitive_coefficients[:, tp], strict=True):
            if cp == 0.0:
                continue
            for u, c in zip(right.primitive_states, right.primitive_coefficients[:, t], strict=True):
                if c == 0.0 or up.two_I != u.two_I:
                    continue
                jp, j = up.fs_state.two_j, u.fs_state.two_j
                factor = (
                    (-1.0) ** ((jp + u.two_I + right.two_f) // 2 + 1)
                    * sqrt((left.two_f + 1) * (right.two_f + 1))
                    * w6(jp, left.two_f, u.two_I, right.two_f, j, 2)
                )
                if factor == 0.0:
                    continue
                moment = -self.magnetic.ele_g_orb * rovibronic_reduced_element(up.fs_state, u.fs_state, "orbital")
                moment -= self.magnetic.ele_g_spin * rovibronic_reduced_element(up.fs_state, u.fs_state, "spin")
                result += float(cp * c) * factor * moment
        return result

    def ele(self, bp: int, tp: int, mp: int, b: int, t: int, m: int, p: int) -> float:
        if mp - m != 2 * p:
            return 0.0
        fp, f = self.monomer.blocks[bp].two_f, self.monomer.blocks[b].two_f
        return (-1.0) ** ((fp - mp) // 2) * w3(fp, 2, f, -mp, 2 * p, m) * self.ele_reduced(bp, tp, b, t)

    def _effective_nuc(self, two_Ip: int, two_I: int, n: int) -> float:
        assert self.monomer.nuclear is not None
        return sum(
            g * (self.direction * fraction) ** n * nuclear_reduced_element(self.monomer.nuclear, two_Ip, two_I, nucleus=site)
            for site, (g, fraction) in enumerate(zip(self.magnetic.nuc_g, self.magnetic.site_fractions, strict=True), 1)
        )

    def _radial(self, vp: int, v: int, n: int) -> float:
        vib = self.monomer.vib
        return float(np.dot(vib.wavefunctions[:, vp] * vib.grids**n, vib.wavefunctions[:, v]))

    def _primitive(self, jp: int, two_Ip: int, fp: int, mp: int, j: int, two_I: int, f: int, m: int, omega: int, p: int) -> tuple[float, ...]:
        result: list[float] = []
        for q in (-1, 0, 1):
            geom = -p - q
            tensor = -sqrt(6) * (-1.0) ** (p + q) * clebsch_gordan_half(2, 2 * p, 2, 2 * q, 4)
            if tensor == 0.0:
                continue
            for mi in range(-two_I, two_I + 1, 2):
                mip = mi + 2 * q
                mj = m - mi
                mjp = mp - mip
                if abs(mip) > two_Ip or abs(mj) > j or abs(mjp) > jp:
                    continue
                nuclear = (-1.0) ** ((two_Ip - mip) // 2) * w3(two_Ip, 2, two_I, -mip, 2 * q, mi)
                factor = tensor * nuclear * clebsch_gordan_half(jp, mjp, two_Ip, mip, fp) * clebsch_gordan_half(j, mj, two_I, mi, f)
                if factor == 0.0:
                    continue
                geometry = point_tensor_coefficients(jp, mjp, j, mj, omega, geom)
                if len(result) < len(geometry):
                    result.extend([0.0] * (len(geometry) - len(result)))
                for n, coefficient in enumerate(geometry):
                    if coefficient != 0.0:
                        result[n] += factor * coefficient * self._effective_nuc(two_Ip, two_I, n)
        return tuple(result) if result else (0.0,)

    def _target(self, bp: int, tp: int, mp: int, b: int, t: int, m: int, p: int) -> tuple[float, ...]:
        if mp - m != -2 * p or self.monomer.nuclear is None:
            return (0.0,)
        left, right = self.monomer.blocks[bp], self.monomer.blocks[b]
        if isinstance(self.monomer.fs, AtomFSBasis):
            fs = self.monomer.fs
            q = -p
            tensor = -sqrt(6) * clebsch_gordan_half(2, 2 * p, 2, 2 * q, 4)
            total = 0.0
            for up, cp in zip(left.coupled_states, left.coefficients[:, tp], strict=True):
                if cp == 0.0:
                    continue
                for u, c in zip(right.coupled_states, right.coefficients[:, t], strict=True):
                    if c == 0.0 or up.fs_block != u.fs_block:
                        continue
                    two_j = fs.two_j_levels[u.fs_block]
                    nuc_eff = self._effective_nuc(up.two_I, u.two_I, 0)
                    if nuc_eff == 0.0:
                        continue
                    elem = 0.0
                    for mi in range(-u.two_I, u.two_I + 1, 2):
                        mip = mi + 2 * q
                        mj = m - mi
                        if abs(mip) > up.two_I or abs(mj) > two_j or mj != mp - mip:
                            continue
                        nuc_3j = (-1.0) ** ((up.two_I - mip) // 2) * w3(up.two_I, 2, u.two_I, -mip, 2 * q, mi)
                        cg_p = clebsch_gordan_half(two_j, mj, up.two_I, mip, left.two_f)
                        cg_k = clebsch_gordan_half(two_j, mj, u.two_I, mi, right.two_f)
                        elem += tensor * nuc_3j * cg_p * cg_k * nuc_eff
                    total += float(cp * c) * elem
            return (total,)

        result: list[float] = []
        for up, cp in zip(left.primitive_states, left.primitive_coefficients[:, tp], strict=True):
            if cp == 0.0:
                continue
            sp_s = up.fs_state
            for u, c in zip(right.primitive_states, right.primitive_coefficients[:, t], strict=True):
                s = u.fs_state
                if c == 0.0 or (sp_s.two_lambda, sp_s.two_sigma, sp_s.two_S) != (s.two_lambda, s.two_sigma, s.two_S):
                    continue
                coeff = self._primitive(sp_s.two_j, up.two_I, left.two_f, mp, s.two_j, u.two_I, right.two_f, m, s.two_omega, p)
                if len(result) < len(coeff):
                    result.extend([0.0] * (len(coeff) - len(result)))
                for n, value in enumerate(coeff):
                    if value != 0.0:
                        result[n] += float(cp * c) * value * self._radial(sp_s.v, s.v, n)
        return tuple(result) if result else (0.0,)


_X, _Z = sp.symbols("x z", real=True)


@cache
def _rotor_polynomial(j: int, m: int, omega: int) -> tuple:
    if j < 0 or abs(m) > j or abs(omega) > j or (j - m) % 2 or (j - omega) % 2:
        raise ValueError("Invalid doubled Wigner-d indices")
    if m >= abs(omega):
        a, b, phase = m, omega, 1
    elif omega >= abs(m):
        a, b, phase = omega, m, 1 if ((m - omega) // 2) % 2 == 0 else -1
    elif -m >= abs(omega):
        a, b, phase = -m, -omega, 1 if ((m - omega) // 2) % 2 == 0 else -1
    else:
        a, b, phase = -omega, -m, 1
    alpha, beta, degree = (a - b) // 2, (a + b) // 2, (j - a) // 2
    norm = sp.sqrt(sp.Rational((j + 1) * factorial((j + a) // 2) * factorial((j - a) // 2), 2 * factorial((j + b) // 2) * factorial((j - b) // 2)))
    return alpha, beta, sp.jacobi(degree, alpha, beta, _X), phase * (-1) ** alpha * norm


@cache
def _moment(n: int):
    return sp.cancel(
        sum(
            sp.binomial(n, k) * (-1 - _Z**2) ** (n - k) * ((1 + _Z) ** (2 * k - 3) - (1 - _Z) ** (2 * k - 3)) / sp.Integer(2 * k - 3)
            for k in range(n + 1)
        )
        * 2
        / (2 * _Z) ** (n + 1)
    )


@cache
def point_tensor_coefficients(two_j_bra: int, two_m_bra: int, two_j_ket: int, two_m_ket: int, two_omega: int, q: int) -> tuple[float, ...]:
    """Integrate a displaced rank-two geometry tensor exactly over rotor angles."""
    if q not in range(-2, 3):
        raise ValueError("Geometry rank-two component must be -2..2")
    if two_m_bra - two_m_ket != 2 * q:
        return (0.0,)
    a, b, p, c = _rotor_polynomial(two_j_bra, two_m_bra, two_omega)
    aa, bb, pp, cc = _rotor_polynomial(two_j_ket, two_m_ket, two_omega)
    power_s, power_c = a + aa + abs(q), b + bb + abs(q)
    if power_s % 2 or power_c % 2:
        raise ValueError("Rotor/geometry azimuth selection produced noninteger half-angle powers")
    polynomial = sp.expand(p * pp * ((1 - _X) / 2) ** (power_s // 2) * ((1 + _X) / 2) ** (power_c // 2) * 2 ** abs(q))
    if q == 0:
        polynomial *= (2 - _Z**2 + 4 * _Z * _X + 3 * _Z**2 * _X**2) / 2
        factor = c * cc
    elif abs(q) == 1:
        polynomial *= _Z * (1 + _Z * _X)
        factor = -sp.sign(q) * sp.sqrt(sp.Rational(3, 2)) * c * cc
    else:
        polynomial *= _Z**2
        factor = sp.sqrt(sp.Rational(3, 8)) * c * cc
    polar = sp.Poly(sp.expand(polynomial), _X)
    integrated = sp.cancel(sum(coefficient * _moment(power[0]) for power, coefficient in polar.terms()))
    result = sp.Poly(integrated, _Z)
    coefficients = [0.0] * (int(result.degree()) + 1) if not result.is_zero else [0.0]
    for (power,), coefficient in result.terms():
        coefficients[power] = float(sp.N(coefficient * factor, 18))
    return tuple(coefficients)


def point_tensor_integral(
    R: float | NDArray[np.float64],
    d: float | NDArray[np.float64],
    two_j_bra: int,
    two_m_bra: int,
    two_j_ket: int,
    two_m_ket: int,
    two_omega: int,
    q: int,
) -> NDArray[np.float64]:
    """Evaluate the closed rotor matrix element of C_(2q)(R zhat + d n) / s^3."""
    radial, offset = np.broadcast_arrays(np.asarray(R, dtype=float), np.asarray(d, dtype=float))
    if not np.all(np.isfinite(radial)) or not np.all(np.isfinite(offset)) or np.any(radial <= abs(offset)):
        raise ValueError("Point DD angular formula requires finite R > |d| at every vibrational node")
    coeff = point_tensor_coefficients(two_j_bra, two_m_bra, two_j_ket, two_m_ket, two_omega, q)
    return np.polynomial.polynomial.polyval(offset / radial, coeff) / radial**3
