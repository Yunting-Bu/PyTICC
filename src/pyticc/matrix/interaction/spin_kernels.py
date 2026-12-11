"""Unified spin-rotated interaction kernels for V_PES (§5.1) and V_ele_ele (§5.2)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from math import prod, sqrt
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import clebsch_gordan_half, norm_reduced_wigner_d_half
from pyticc.matrix.interaction.projection import (
    channel_selection,
    interaction_workspace,
    kernel_budget_bytes,
    project_amplitudes,
    weighted_gemm,
    weighted_gemm_device,
)
from pyticc.matrix.interaction.spin_amplitudes import AmplitudeKey, AngularQuadrature, build_channel_amplitudes
from pyticc.pes.spin_resolved import OrbitalState, allowed_total_spins, orbital_product_states
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.monomer import MonomerKind

AmpArray = NDArray[np.float64] | NDArray[np.complex128]


def _raw_wigner_d(two_S: int, two_mu: int, two_sigma: int, theta: NDArray[np.float64]) -> NDArray[np.float64]:
    normalized = norm_reduced_wigner_d_half(two_S, two_mu, two_sigma, theta)
    return np.asarray(normalized, dtype=np.float64) / sqrt((two_S + 1.0) / 2.0)


def _spin_rotation_matrix(
    two_S: int,
    kind: MonomerKind,
    theta: NDArray[np.float64] | None,
    phi: NDArray[np.float64] | None,
) -> NDArray[np.complex128]:
    """Return D^i_{mu, sigma} (Paper §5.1)."""
    n_spin = two_S + 1
    if kind == "atom" or two_S == 0:
        if kind == "atom":
            return np.eye(n_spin, dtype=np.complex128)[None, :, :]
        assert theta is not None
        if phi is None:
            return np.ones((theta.size, 1, 1), dtype=np.complex128)
        return np.ones((theta.size, phi.size, 1, 1), dtype=np.complex128)
    assert theta is not None
    mus = tuple(range(-two_S, two_S + 1, 2))
    d_mat = np.empty((theta.size, n_spin, n_spin), dtype=np.float64)
    for i, mu in enumerate(mus):
        for j, sig in enumerate(mus):
            d_mat[:, i, j] = _raw_wigner_d(two_S, mu, sig, theta)
    if phi is None:
        return d_mat.astype(np.complex128)
    phase = np.exp(-0.5j * np.asarray(mus, dtype=np.float64)[None, :] * phi[:, None])
    return d_mat[:, None, :, :] * phase[None, :, :, None]


def _bf_spin_projector(two_S_X: int, two_S_Y: int, two_S: int) -> NDArray[np.float64]:
    """Return <mu'_X mu'_Y | P_S | mu_X mu_Y> with shape (nX, nY, nX, nY)."""
    mus_X = tuple(range(-two_S_X, two_S_X + 1, 2))
    mus_Y = tuple(range(-two_S_Y, two_S_Y + 1, 2))
    nX, nY = len(mus_X), len(mus_Y)
    P = np.zeros((nX, nY, nX, nY), dtype=np.float64)
    for ix1, mx1 in enumerate(mus_X):
        for iy1, my1 in enumerate(mus_Y):
            M = mx1 + my1
            c1 = clebsch_gordan_half(two_S_X, mx1, two_S_Y, my1, two_S)
            if c1 == 0.0:
                continue
            for ix2, mx2 in enumerate(mus_X):
                my2 = M - mx2
                if abs(my2) > two_S_Y or (two_S_Y - my2) % 2:
                    continue
                iy2 = (my2 + two_S_Y) // 2
                c2 = clebsch_gordan_half(two_S_X, mx2, two_S_Y, my2, two_S)
                if c2 != 0.0:
                    P[ix1, iy1, ix2, iy2] = c1 * c2
    return P


def _bf_ele_ele_operator(two_S_X: int, two_S_Y: int) -> NDArray[np.float64]:
    """Return <mu'_X mu'_Y | O_dd | mu_X mu_Y> (Paper §5.2) with shape (nX, nY, nX, nY)."""
    mus_X = tuple(range(-two_S_X, two_S_X + 1, 2))
    mus_Y = tuple(range(-two_S_Y, two_S_Y + 1, 2))
    nX, nY = len(mus_X), len(mus_Y)
    SX, SY = two_S_X / 2.0, two_S_Y / 2.0
    op = np.zeros((nX, nY, nX, nY), dtype=np.float64)
    for ix, mx in enumerate(mus_X):
        for iy, my in enumerate(mus_Y):
            op[ix, iy, ix, iy] = -2.0 * (mx / 2.0) * (my / 2.0)
            if ix + 1 < nX and iy - 1 >= 0:
                fp = sqrt(SX * (SX + 1.0) - (mx / 2.0) * (mx / 2.0 + 1.0))
                fm = sqrt(SY * (SY + 1.0) - (my / 2.0) * (my / 2.0 - 1.0))
                op[ix + 1, iy - 1, ix, iy] = 0.5 * fp * fm
            if ix - 1 >= 0 and iy + 1 < nY:
                fm = sqrt(SX * (SX + 1.0) - (mx / 2.0) * (mx / 2.0 - 1.0))
                fp = sqrt(SY * (SY + 1.0) - (my / 2.0) * (my / 2.0 + 1.0))
                op[ix - 1, iy + 1, ix, iy] = 0.5 * fm * fp
    return op


def rotate_spin_operator(
    O_bf: NDArray[np.float64],
    two_S_X: int,
    two_S_Y: int,
    kind_X: MonomerKind,
    kind_Y: MonomerKind,
    quadrature: AngularQuadrature,
) -> NDArray[np.complex128]:
    """Evaluate Q[O]_{sigma'_X, sigma'_Y, sigma_X, sigma_Y}(angles) (Paper §5.1).

    Returns shape (nX, nY, nX, nY, n_ang). When O_bf is a scalar multiple of the
    identity (e.g. single total spin when S_X=0 or S_Y=0), n_ang = 1 (angle-independent).
    """
    nX, nY = two_S_X + 1, two_S_Y + 1
    if (kind_X == "atom" and kind_Y == "atom") or (two_S_X == 0 and two_S_Y == 0):
        return O_bf.astype(np.complex128)[..., None]

    # Exact rotational invariance: if O_bf == c * I, then D^\dagger (c I) D == c I for all angles!
    eye = np.eye(nX * nY, dtype=np.float64).reshape(nX, nY, nX, nY)
    if np.allclose(O_bf, O_bf[0, 0, 0, 0] * eye, atol=1e-15, rtol=0.0):
        return O_bf.astype(np.complex128)[..., None]

    both_diatom = kind_X == "diatom" and kind_Y == "diatom"
    DX = _spin_rotation_matrix(two_S_X, kind_X, quadrature.theta_X, quadrature.phi if both_diatom else None)
    DY = _spin_rotation_matrix(two_S_Y, kind_Y, quadrature.theta_Y, None)

    if kind_X == "atom" and kind_Y == "diatom":
        return np.einsum("gby,abde,gez->aydzg", DY.conj(), O_bf, DY, optimize=True)
    if kind_X == "diatom" and kind_Y == "atom":
        return np.einsum("gax,abde,gdw->xbweg", DX.conj(), O_bf, DX, optimize=True)
    temp = np.einsum("ipax,abde,ipdw->ipxwbe", DX.conj(), O_bf, DX, optimize=True)
    Q = np.einsum("ipxwbe,jby,jez->xywzijp", temp, DY.conj(), DY, optimize=True)
    return Q.reshape(nX, nY, nX, nY, -1)


@dataclass(frozen=True)
class SpinVBasis:
    """Reusable unified V_PES contraction basis for any SpinChannelBasis (0D, 2D, or 5D)."""

    basis: SpinChannelBasis
    grid_shape: tuple[int, ...]
    amplitudes: list[dict[AmplitudeKey, AmpArray]]
    two_K: NDArray[np.int64]
    scalar: bool
    normalization: float
    reflect_orbitals: bool
    two_total_spins: tuple[int, ...] = ()
    orbital_states: tuple[OrbitalState, ...] = ()
    orbital_index: dict[tuple[int, int], int] | None = None
    projectors: NDArray[np.complex128] | None = None  # shape (n_spin, nX, nY, nX, nY, n_ang_or_1)
    active_projectors: NDArray[np.bool_] | None = None  # shape (n_spin, nX, nY, nX, nY)

    @property
    def n_channel(self) -> int:
        return self.basis.n_channel

    @property
    def electronic_shape(self) -> tuple[int, int, int]:
        n_orb = len(self.orbital_states)
        return len(self.two_total_spins), n_orb, n_orb


@dataclass(frozen=True)
class SpinVBasisDevice:
    """Device handle for unified SpinVBasis contractions."""

    scalar: bool


def prepare_spin_vbasis(
    basis: SpinChannelBasis,
    quadrature: AngularQuadrature,
    *,
    two_total_spins: Sequence[int] | None = None,
    orbital_states: Sequence[OrbitalState] | None = None,
    reflect_orbitals: bool | None = None,
) -> SpinVBasis:
    """Prepare the unified V_PES contraction kernel (scalar or total-spin-resolved)."""
    if (two_total_spins is None) != (orbital_states is None):
        raise ValueError("two_total_spins and orbital_states must be provided together")
    mon_X, mon_Y = basis.monomer_X, basis.monomer_Y
    both_diatom = mon_X.is_diatom and mon_Y.is_diatom
    reflect = both_diatom if reflect_orbitals is None else bool(reflect_orbitals)
    grid_shape, amplitudes = build_channel_amplitudes(basis, quadrature)
    two_K = np.asarray([c.two_K for c in basis], dtype=np.int64)

    if two_total_spins is None:
        return SpinVBasis(
            basis=basis,
            grid_shape=grid_shape,
            amplitudes=amplitudes,
            two_K=two_K,
            scalar=True,
            normalization=(1.0 / np.pi if reflect else 1.0 / (2.0 * np.pi)) if both_diatom else 1.0,
            reflect_orbitals=False,
        )

    assert orbital_states is not None
    spins = tuple(int(s) for s in two_total_spins)
    orbitals = tuple(orbital_states)
    expected_spins = allowed_total_spins(mon_X.two_S, mon_Y.two_S)
    expected_orbitals = orbital_product_states(mon_X, mon_Y)
    if len(spins) != len(expected_spins) or set(spins) != set(expected_spins):
        raise ValueError(f"PES requires all allowed total spins {expected_spins} exactly once")
    if len(orbitals) != len(expected_orbitals) or set(orbitals) != set(expected_orbitals):
        raise ValueError("PES requires the complete signed orbital product space exactly once")

    proj_list = [
        rotate_spin_operator(_bf_spin_projector(mon_X.two_S, mon_Y.two_S, s), mon_X.two_S, mon_Y.two_S, mon_X.kind, mon_Y.kind, quadrature)
        for s in spins
    ]
    max_ang = max(p.shape[-1] for p in proj_list)
    if any(p.shape[-1] != max_ang for p in proj_list):
        proj_list = [np.broadcast_to(p, (*p.shape[:-1], max_ang)).copy() if p.shape[-1] == 1 else p for p in proj_list]
    projectors = np.ascontiguousarray(np.stack(proj_list, axis=0))
    active = np.any(projectors != 0.0, axis=-1)
    orbital_index = {(o.two_a_X, o.two_a_Y): i for i, o in enumerate(orbitals)}
    return SpinVBasis(
        basis=basis,
        grid_shape=grid_shape,
        amplitudes=amplitudes,
        two_K=two_K,
        scalar=False,
        normalization=1.0 / (2.0 * np.pi) if both_diatom else 1.0,
        reflect_orbitals=reflect,
        two_total_spins=spins,
        orbital_states=orbitals,
        orbital_index=orbital_index,
        projectors=projectors,
        active_projectors=active,
    )


def _potential_batches(
    vbasis: SpinVBasis,
    potential: NDArray[np.float64] | NDArray[np.complex128] | jax.Array,
) -> tuple[NDArray[np.float64] | NDArray[np.complex128] | jax.Array, bool]:
    values = potential if isinstance(potential, jax.Array) else np.asarray(potential)
    n_grid = prod(vbasis.grid_shape) if vbasis.grid_shape else 1
    if vbasis.scalar:
        expected = vbasis.grid_shape
        if values.shape == expected:
            return values.reshape(1, n_grid), False
        if values.ndim == len(expected) + 1 and values.shape[1:] == expected:
            return values.reshape(values.shape[0], n_grid), True
        if values.ndim == 2 and values.shape[1] == n_grid:
            return values, True
        raise ValueError(f"Scalar spin PES grid has shape {values.shape}, expected {expected} with optional leading R axis")
    expected = (*vbasis.grid_shape, *vbasis.electronic_shape)
    n_elec = prod(vbasis.electronic_shape)
    if values.shape == expected:
        return values.reshape(1, n_grid, n_elec), False
    if values.ndim == len(expected) + 1 and values.shape[1:] == expected:
        return values.reshape(values.shape[0], n_grid, n_elec), True
    if values.ndim == 3 and values.shape[1:] == (n_grid, n_elec):
        return values, True
    raise ValueError(f"Spin-resolved PES grid has shape {values.shape}, expected {expected} with optional leading R axis")


def _as_contiguous_slice(positions: NDArray[np.int64]) -> slice | None:
    if positions.size == 0:
        return slice(0, 0)
    start = int(positions[0])
    if positions.size == 1 or (int(positions[-1]) == start + positions.size - 1 and bool(np.all(np.diff(positions) == 1))):
        return slice(start, start + positions.size)
    return None


def _scatter_add_block(
    block: NDArray[np.float64] | NDArray[np.complex128],
    bra_pos: NDArray[np.int64],
    ket_pos: NDArray[np.int64],
    bra_slice: slice | None,
    ket_slice: slice | None,
    projected: NDArray[np.float64] | NDArray[np.complex128],
    *,
    same_elec: bool,
) -> None:
    if bra_slice is not None and ket_slice is not None:
        block[:, bra_slice, ket_slice] += projected
        if not same_elec:
            block[:, ket_slice, bra_slice] += projected.conj().swapaxes(-1, -2)
        return
    block[:, bra_pos[:, None], ket_pos[None, :]] += projected
    if not same_elec:
        block[:, ket_pos[:, None], bra_pos[None, :]] += projected.conj().swapaxes(-1, -2)


@partial(jax.jit, donate_argnums=(0,), static_argnames=("same_elec", "real_reflection", "has_mirror"))
def _spin_elec_update_device(
    block: jax.Array,
    bra_pos: jax.Array,
    ket_pos: jax.Array,
    left: jax.Array,
    right: jax.Array,
    primary: jax.Array,
    mirror_w: jax.Array | None,
    same_elec: bool,
    real_reflection: bool,
    has_mirror: bool,
) -> jax.Array:
    projected = weighted_gemm_device(left, primary, right)
    if real_reflection:
        projected = 2.0 * projected.real
    elif has_mirror and mirror_w is not None:
        projected = projected + weighted_gemm_device(left, mirror_w, right).conj()
    block = block.at[:, bra_pos[:, None], ket_pos[None, :]].add(projected, unique_indices=True)
    if not same_elec:
        block = block.at[:, ket_pos[:, None], bra_pos[None, :]].add(projected.conj().swapaxes(-1, -2), unique_indices=True)
    return block


def _contract_electronic_fast(
    vbasis: SpinVBasis,
    batches: NDArray[np.float64] | NDArray[np.complex128] | jax.Array,
    indices: tuple[int, ...],
    device: JaxDevice | None = None,
) -> NDArray[np.float64] | NDArray[np.complex128] | jax.Array:
    """Memory-bounded, electronic-first, Hermiticity-exploiting contraction over nuclear spectators."""
    assert vbasis.orbital_index is not None and vbasis.projectors is not None and vbasis.active_projectors is not None
    n_radial, n_grid = batches.shape[:2]
    n_selected = len(indices)
    n_orb = len(vbasis.orbital_states)
    two_S_X, two_S_Y = vbasis.basis.monomer_X.two_S, vbasis.basis.monomer_Y.two_S

    is_real_amps = not any(np.iscomplexobj(a) for ch in vbasis.amplitudes for a in ch.values())
    is_real_pes = not np.issubdtype(batches.dtype, np.complexfloating)
    is_real_proj = bool(np.all(vbasis.projectors.imag == 0.0))
    use_real = is_real_amps and is_real_pes and is_real_proj
    dtype = np.float64 if use_real else np.complex128
    itemsize = np.dtype(dtype).itemsize

    matrix = (
        np.zeros((n_radial, n_selected, n_selected), dtype=dtype)
        if device is None
        else jnp.zeros((n_radial, n_selected, n_selected), dtype=dtype, device=device)
    )
    if not n_radial or not n_grid or not n_selected:
        return matrix

    budget = kernel_budget_bytes()
    helicities = vbasis.two_K[np.asarray(indices, dtype=np.int64)]
    q_size = vbasis.projectors.shape[-1]
    n_components = batches.shape[2]

    for helicity in np.unique(helicities):
        positions = np.flatnonzero(helicities == helicity)
        n_block = len(positions)
        raw_elec: dict[tuple[int, int, int, int], dict[tuple[int, int, int, int], list[tuple[int, AmpArray]]]] = {}
        for local, out_pos in enumerate(positions):
            for key, row in vbasis.amplitudes[indices[out_pos]].items():
                raw_elec.setdefault(key[:4], {}).setdefault(key[4:], []).append((local, row))
        if not raw_elec:
            continue

        by_elec: dict[tuple[int, int, int, int], dict[tuple[int, int, int, int], tuple[NDArray[np.int64], tuple[AmpArray, ...]]]] = {}
        max_rows = 1
        row_count = 0
        for ek, nuc_map in raw_elec.items():
            by_elec[ek] = {}
            for nk, items in nuc_map.items():
                locs, rows = zip(*items, strict=True)
                by_elec[ek][nk] = (np.asarray(locs, dtype=np.int64), rows)
                max_rows = max(max_rows, len(rows))
                row_count += len(rows)

        elec_keys = sorted(by_elec.keys())
        active_pairs = []
        for i1, ek1 in enumerate(elec_keys):
            ix1, iy1 = (ek1[1] + two_S_X) // 2, (ek1[3] + two_S_Y) // 2
            o1 = vbasis.orbital_index[(ek1[0], ek1[2])]
            m1 = vbasis.orbital_index[(-ek1[0], -ek1[2])] if vbasis.reflect_orbitals else None
            nuc_set1 = by_elec[ek1].keys()
            for i2 in range(i1, len(elec_keys)):
                ek2 = elec_keys[i2]
                shared_nuc = tuple(nk for nk in nuc_set1 if nk in by_elec[ek2])
                if not shared_nuc:
                    continue
                ix2, iy2 = (ek2[1] + two_S_X) // 2, (ek2[3] + two_S_Y) // 2
                active_spins = [s for s in range(len(vbasis.two_total_spins)) if vbasis.active_projectors[s, ix1, iy1, ix2, iy2]]
                if not active_spins:
                    continue
                o2 = vbasis.orbital_index[(ek2[0], ek2[2])]
                m2 = vbasis.orbital_index[(-ek2[0], -ek2[2])] if vbasis.reflect_orbitals else None
                comps = np.asarray([s * n_orb * n_orb + o1 * n_orb + o2 for s in active_spins], dtype=np.int64)
                mirrors = (
                    None if not vbasis.reflect_orbitals else np.asarray([s * n_orb * n_orb + m1 * n_orb + m2 for s in active_spins], dtype=np.int64)  # type: ignore[operator]
                )
                q_arr = vbasis.projectors[:, ix1, iy1, ix2, iy2, :]
                if use_real:
                    q_arr = q_arr.real
                is_unit_single = len(active_spins) == 1 and q_size == 1 and abs(q_arr[active_spins[0], 0] - 1.0) < 1e-15
                real_refl = (
                    mirrors is not None
                    and is_real_pes
                    and bool(np.array_equal(comps, mirrors))
                    and not any(np.any(q_arr[s].imag) for s in active_spins)
                )
                spin_indices = np.asarray(active_spins, dtype=np.intp)
                active_pairs.append((ek1, ek2, i1 == i2, shared_nuc, comps, mirrors, q_arr, spin_indices, is_unit_single, real_refl))

        if not active_pairs:
            continue

        block_bytes_per_r = max(1, n_block * n_block * itemsize)
        radial_chunk = max(1, min(n_radial, budget // max(block_bytes_per_r, 32 * (max_rows + n_components))))
        grid_chunk = max(1, min(n_grid, budget // max(1, 32 * (row_count + radial_chunk * (max_rows + n_components)))))

        pos_dev = None if device is None else jax.device_put(positions, device)
        idx_d = np.arange(n_block) if device is None else jnp.arange(n_block)

        for radial in range(0, n_radial, radial_chunk):
            stop = min(radial + radial_chunk, n_radial)
            shape = (stop - radial, n_block, n_block)
            block = np.zeros(shape, dtype=dtype) if device is None else jnp.zeros(shape, dtype=dtype, device=device)

            for first in range(0, n_grid, grid_chunk):
                last = min(first + grid_chunk, n_grid)
                values_slice = batches[radial:stop, first:last]
                angular_idx = np.arange(first, last) % q_size if q_size > 1 else None

                tile_rows: dict[tuple[tuple[int, int, int, int], tuple[int, int, int, int]], tuple[NDArray[np.int64], NDArray]] = {}
                for ek, nuc_map in by_elec.items():
                    for nk, (locs, rows) in nuc_map.items():
                        arr = np.stack([r[first:last] for r in rows])
                        if use_real and np.iscomplexobj(arr):
                            arr = arr.real
                        tile_rows[(ek, nk)] = (locs, arr)

                vals_dev = None if device is None else jax.device_put(values_slice, device)

                for ek1, ek2, same_elec, shared_nuc, comps, mirrors, projector, spin_indices, is_unit_single, real_refl in active_pairs:
                    q_arr = projector[spin_indices, 0] if angular_idx is None else projector[spin_indices[:, None], angular_idx]
                    if device is None:
                        vals_np = np.asarray(values_slice)
                        if is_unit_single:
                            primary = vals_np[:, :, comps[0]]
                        elif q_size == 1:
                            primary = np.einsum("rgt,t->rg", vals_np[:, :, comps], q_arr)
                        else:
                            primary = np.einsum("rgt,tg->rg", vals_np[:, :, comps], q_arr)
                        mirror_w = None
                        if mirrors is not None and not real_refl:
                            if is_unit_single:
                                mirror_w = vals_np[:, :, mirrors[0]].conj()
                            elif q_size == 1:
                                mirror_w = np.einsum("rgt,t->rg", vals_np[:, :, mirrors].conj(), q_arr)
                            else:
                                mirror_w = np.einsum("rgt,tg->rg", vals_np[:, :, mirrors].conj(), q_arr)
                        primary_is_real = not np.iscomplexobj(primary)
                        for nk in shared_nuc:
                            bra_pos, left_raw = tile_rows[(ek1, nk)]
                            ket_pos, right = tile_rows[(ek2, nk)]
                            if real_refl and primary_is_real and not use_real:
                                projected = 2.0 * (
                                    weighted_gemm(left_raw.real, primary, right.real, budget)
                                    + weighted_gemm(left_raw.imag, primary, right.imag, budget)
                                )
                            else:
                                left = left_raw if use_real else left_raw.conj()
                                projected = weighted_gemm(left, primary, right, budget)
                                if real_refl:
                                    projected = 2.0 * projected.real
                                elif mirror_w is not None:
                                    projected = projected + weighted_gemm(left, mirror_w, right, budget).conj()
                            _scatter_add_block(
                                block,
                                bra_pos,
                                ket_pos,
                                _as_contiguous_slice(bra_pos),
                                _as_contiguous_slice(ket_pos),
                                projected,
                                same_elec=same_elec,
                            )
                    else:
                        assert vals_dev is not None
                        if is_unit_single:
                            primary_d = vals_dev[:, :, int(comps[0])]
                        elif q_size == 1:
                            primary_d = jnp.einsum("rgt,t->rg", vals_dev[:, :, comps], jax.device_put(q_arr, device))
                        else:
                            primary_d = jnp.einsum("rgt,tg->rg", vals_dev[:, :, comps], jax.device_put(q_arr, device))
                        mirror_d = None
                        if mirrors is not None and not real_refl:
                            if is_unit_single:
                                mirror_d = vals_dev[:, :, int(mirrors[0])].conj()
                            elif q_size == 1:
                                mirror_d = jnp.einsum("rgt,t->rg", vals_dev[:, :, mirrors].conj(), jax.device_put(q_arr, device))
                            else:
                                mirror_d = jnp.einsum("rgt,tg->rg", vals_dev[:, :, mirrors].conj(), jax.device_put(q_arr, device))
                        for nk in shared_nuc:
                            bra_pos, left_raw = tile_rows[(ek1, nk)]
                            ket_pos, right = tile_rows[(ek2, nk)]
                            left_d = jax.device_put(left_raw if use_real else left_raw.conj(), device)
                            right_d = jax.device_put(right, device)
                            block = _spin_elec_update_device(
                                block,
                                jax.device_put(bra_pos, device),
                                jax.device_put(ket_pos, device),
                                left_d,
                                right_d,
                                primary_d,
                                mirror_d,
                                same_elec,
                                real_refl,
                                mirrors is not None,
                            )

                if device is not None and grid_chunk < n_grid:
                    block.block_until_ready()

            block = vbasis.normalization * block
            if device is None:
                if not use_real:
                    block[:, idx_d, idx_d] = block[:, idx_d, idx_d].real
                matrix[radial:stop, positions[:, None], positions[None, :]] = block
            else:
                if not use_real:
                    block = block.at[:, idx_d, idx_d].set(block[:, idx_d, idx_d].real)
                assert pos_dev is not None
                matrix = matrix.at[radial:stop, pos_dev[:, None], pos_dev[None, :]].set(block)
                matrix.block_until_ready()

    return matrix


def contract_spin_vbasis(
    vbasis: SpinVBasis,
    potential: NDArray[np.float64] | NDArray[np.complex128],
    channel_indices: Sequence[int] | None = None,
) -> NDArray[np.float64] | NDArray[np.complex128]:
    """Contract a scalar or spin-resolved PES into the SpinChannelBasis on CPU."""
    batches, batched = _potential_batches(vbasis, potential)
    indices = tuple(range(vbasis.n_channel)) if channel_indices is None else tuple(channel_indices)
    channel_selection(vbasis.n_channel, indices)
    if vbasis.scalar:
        matrix = project_amplitudes(vbasis.amplitudes, vbasis.two_K, indices, np.asarray(batches), vbasis.normalization, None)
    else:
        matrix = _contract_electronic_fast(vbasis, np.asarray(batches), indices, None)
    return cast(NDArray[np.float64] | NDArray[np.complex128], matrix if batched else matrix[0])


def _accumulate_electric_product(block: AmpArray, bra: AmpArray, weighted_ket: AmpArray, product_buf: AmpArray, *, reflect: bool = False) -> None:
    """Accumulate a projected product with bounded row scratch."""
    row_chunk = product_buf.shape[0]
    for start in range(0, block.shape[0], row_chunk):
        stop = min(start + row_chunk, block.shape[0])
        product = product_buf[: stop - start, : block.shape[1]]
        np.matmul(bra[start:stop], weighted_ket, out=product)
        if reflect:
            np.conjugate(product, out=product)
        block[start:stop] += product


def _contract_small_workspace(
    vbasis: SpinVBasis,
    batches: AmpArray,
    selected_indices: dict[int, tuple[int, ...]],
    blocks: dict[int, AmpArray],
    budget: int,
    itemsize: int,
) -> None:
    """Fill compact blocks by projecting one pair of channel tiles at a time."""
    tile_budget = max(1, budget // 4)
    channel_chunk = max(1, int(sqrt(tile_budget / itemsize)) // 2)
    with interaction_workspace(tile_budget):
        for two_K, indices in selected_indices.items():
            block = blocks[two_K]
            tiles = tuple(slice(start, min(start + channel_chunk, len(indices))) for start in range(0, len(indices), channel_chunk))
            for i, bra in enumerate(tiles):
                n_bra = bra.stop - bra.start
                for ket in tiles[: i + 1]:
                    diagonal = bra == ket
                    selected = indices[bra] if diagonal else indices[bra] + indices[ket]
                    radial_chunk = max(1, tile_budget // (len(selected) ** 2 * itemsize))
                    for start in range(0, batches.shape[0], radial_chunk):
                        radial = slice(start, start + radial_chunk)
                        tile = _contract_electronic_fast(vbasis, batches[radial], selected)
                        if diagonal:
                            block[radial, bra, bra] = tile
                        else:
                            block[radial, bra, ket] = tile[:, :n_bra, n_bra:]
                            block[radial, ket, bra] = tile[:, n_bra:, :n_bra]
                        del tile


def contract_spin_vbasis_by_K(
    vbasis: SpinVBasis,
    potential: NDArray[np.float64] | NDArray[np.complex128],
    k_slices: Mapping[int, slice],
) -> dict[int, NDArray[np.float64] | NDArray[np.complex128]]:
    """Contract a scalar or spin-resolved PES into compact per-two_K blocks on CPU.

    For spin-resolved matrix PESs, electronic spin projection is factorized and shared
    across all helicities before contracting each K block via cache-resident BLAS GEMMs.
    """
    batches, batched = _potential_batches(vbasis, potential)
    if not k_slices:
        return {}
    if vbasis.scalar:
        batches_np = np.asarray(batches)
        out: dict[int, NDArray[np.float64] | NDArray[np.complex128]] = {}
        for two_K, channel_slice in k_slices.items():
            indices = tuple(range(channel_slice.start, channel_slice.stop))
            channel_selection(vbasis.n_channel, indices)
            mat = project_amplitudes(vbasis.amplitudes, vbasis.two_K, indices, batches_np, vbasis.normalization, None)
            out[two_K] = cast(NDArray[np.float64] | NDArray[np.complex128], mat if batched else mat[0])
        return out

    assert vbasis.orbital_index is not None and vbasis.projectors is not None and vbasis.active_projectors is not None
    batches_np = np.asarray(batches)
    n_radial, n_grid = batches_np.shape[:2]
    n_orb = len(vbasis.orbital_states)
    two_S_X, two_S_Y = vbasis.basis.monomer_X.two_S, vbasis.basis.monomer_Y.two_S
    q_size = vbasis.projectors.shape[-1]

    selected_indices: dict[int, tuple[int, ...]] = {}
    all_eks_set: set[tuple[int, int, int, int]] = set()
    for two_K, channel_slice in k_slices.items():
        indices = tuple(range(channel_slice.start, channel_slice.stop))
        channel_selection(vbasis.n_channel, indices)
        selected_indices[two_K] = indices
        for idx in indices:
            for key in vbasis.amplitudes[idx]:
                all_eks_set.add(key[:4])

    is_real_amps = not any(np.iscomplexobj(a) for ch in vbasis.amplitudes for a in ch.values())
    is_real_pes = not np.issubdtype(batches_np.dtype, np.complexfloating)
    is_real_proj = bool(np.all(vbasis.projectors.imag == 0.0))
    use_real = is_real_amps and is_real_pes and is_real_proj
    dtype = np.float64 if use_real else np.complex128
    itemsize = np.dtype(dtype).itemsize

    blocks: dict[int, NDArray[np.float64] | NDArray[np.complex128]] = {
        two_K: np.zeros((n_radial, len(indices), len(indices)), dtype=dtype) for two_K, indices in selected_indices.items()
    }
    if not n_radial or not n_grid or not all_eks_set:
        return {two_K: (mat if batched else mat[0]) for two_K, mat in blocks.items()}

    all_eks = sorted(all_eks_set)
    n_ek = len(all_eks)
    ek_to_idx = {ek: i for i, ek in enumerate(all_eks)}

    # Precompute active electronic pairs once across all K blocks.
    pair_specs = []
    for i1, ek1 in enumerate(all_eks):
        ix1, iy1 = (ek1[1] + two_S_X) // 2, (ek1[3] + two_S_Y) // 2
        o1 = vbasis.orbital_index[(ek1[0], ek1[2])]
        m1 = vbasis.orbital_index[(-ek1[0], -ek1[2])] if vbasis.reflect_orbitals else None
        for i2 in range(i1, n_ek):
            ek2 = all_eks[i2]
            ix2, iy2 = (ek2[1] + two_S_X) // 2, (ek2[3] + two_S_Y) // 2
            active_spins = [s for s in range(len(vbasis.two_total_spins)) if vbasis.active_projectors[s, ix1, iy1, ix2, iy2]]
            if not active_spins:
                continue
            o2 = vbasis.orbital_index[(ek2[0], ek2[2])]
            comps = np.asarray([s * n_orb * n_orb + o1 * n_orb + o2 for s in active_spins], dtype=np.int64)
            mirrors = None
            if vbasis.reflect_orbitals:
                m2 = vbasis.orbital_index[(-ek2[0], -ek2[2])]
                mirrors = np.asarray([s * n_orb * n_orb + m1 * n_orb + m2 for s in active_spins], dtype=np.int64)  # type: ignore[operator]
            projector = vbasis.projectors[:, ix1, iy1, ix2, iy2, :]
            if use_real:
                projector = projector.real
            is_unit_single = len(active_spins) == 1 and q_size == 1 and abs(projector[active_spins[0], 0] - 1.0) < 1e-15
            pair_specs.append((i1, i2, comps, mirrors, projector, np.asarray(active_spins, dtype=np.intp), is_unit_single))

    if not pair_specs:
        return {two_K: (mat if batched else mat[0]) for two_K, mat in blocks.items()}

    # Pre-group channel amplitudes by (two_K, nuclear_spectator_key).
    by_k_nk: dict[int, dict[tuple[int, int, int, int], list[tuple[int, int, AmpArray]]]] = {}
    max_blk = 1
    for two_K, indices in selected_indices.items():
        max_blk = max(max_blk, len(indices))
        nk_map: dict[tuple[int, int, int, int], list[tuple[int, int, AmpArray]]] = {}
        for local, idx in enumerate(indices):
            for key, row in vbasis.amplitudes[idx].items():
                nk_map.setdefault(key[4:], []).append((ek_to_idx[key[:4]], local, row))
        by_k_nk[two_K] = nk_map

    budget = kernel_budget_bytes()
    n_w_copies = 2 if vbasis.reflect_orbitals else 1
    amp_columns = sum(len(selected_indices[k]) * len(nk_map) for k, nk_map in by_k_nk.items())
    max_spins = max(comps.size for _, _, comps, _, _, _, _ in pair_specs)
    # Account for both copies of every amplitude, the multiply buffer, and a projector slice.
    a_bytes_per_grid = n_ek * (2 * amp_columns + max_blk) * itemsize + max_spins * itemsize + np.dtype(np.intp).itemsize
    # Reserve space for the PES gather and its conjugate, and the primary/mirror pair weights.
    w_bytes_per_r_grid = (n_w_copies * n_ek**2 + 4) * itemsize + 2 * max_spins * batches_np.dtype.itemsize
    bytes_per_product_row = max_blk * itemsize
    minimum_grid_bytes = a_bytes_per_grid + w_bytes_per_r_grid
    product_budget = min(budget - minimum_grid_bytes, budget // 4)
    product_rows = min(max_blk, max(1, product_budget // bytes_per_product_row))
    available = budget - product_rows * bytes_per_product_row
    grid_chunk = min(n_grid, available // (a_bytes_per_grid + w_bytes_per_r_grid))
    if grid_chunk < 1:
        _contract_small_workspace(vbasis, batches_np, selected_indices, blocks, budget, itemsize)
        return {two_K: (block if batched else block[0]) for two_K, block in blocks.items()}
    w_budget = available - a_bytes_per_grid * grid_chunk
    radial_chunk = max(1, min(n_radial, w_budget // max(1, w_bytes_per_r_grid * grid_chunk)))

    tile_amps = {}
    for two_K, nk_map in by_k_nk.items():
        n_blk = len(selected_indices[two_K])
        tile_amps[two_K] = [
            (items, np.zeros((grid_chunk, n_ek, n_blk), dtype=dtype), np.empty((n_blk, grid_chunk * n_ek), dtype=dtype)) for items in nk_map.values()
        ]
    X_buf = np.empty((grid_chunk, n_ek, max_blk), dtype=dtype)
    product_buf = np.empty((product_rows, max_blk), dtype=dtype)
    weight_shape = (radial_chunk, grid_chunk, n_ek, n_ek)
    W_primary_buf = np.zeros(weight_shape, dtype=dtype)
    W_mirror_buf = np.zeros(weight_shape, dtype=dtype) if vbasis.reflect_orbitals else None

    for first in range(0, n_grid, grid_chunk):
        last = min(first + grid_chunk, n_grid)
        g_len = last - first
        angular_idx = np.arange(first, last) % q_size if q_size > 1 else None

        # Materialize A[g, e, ch] once per grid tile for each (two_K, nk).
        for two_K, entries in tile_amps.items():
            n_blk = len(selected_indices[two_K])
            for items, A, A_flat_H in entries:
                for ei, local, row in items:
                    part = row[first:last]
                    A[:g_len, ei, local] = part.real if use_real else part
                A_flat = A[:g_len].reshape(g_len * n_ek, n_blk).T
                np.conjugate(A_flat, out=A_flat_H[:, : g_len * n_ek])

        for radial in range(0, n_radial, radial_chunk):
            stop = min(radial + radial_chunk, n_radial)
            r_len = stop - radial
            vals = batches_np[radial:stop, first:last]

            W_prim = W_primary_buf[:r_len, :g_len]
            W_mir = None if W_mirror_buf is None else W_mirror_buf[:r_len, :g_len]

            for i1, i2, comps, mirrors, projector, spin_indices, is_unit_single in pair_specs:
                if is_unit_single:
                    p = vals[:, :, comps[0]]
                elif q_size == 1:
                    q_arr = projector[spin_indices, 0]
                    p = np.einsum("rgt,t->rg", vals[:, :, comps], q_arr)
                else:
                    assert angular_idx is not None
                    q_arr = projector[spin_indices[:, None], angular_idx]
                    p = np.einsum("rgt,tg->rg", vals[:, :, comps], q_arr)
                W_prim[:, :, i1, i2] = p
                if i1 != i2:
                    W_prim[:, :, i2, i1] = p if use_real else p.conj()
                if W_mir is not None:
                    assert mirrors is not None
                    if is_unit_single:
                        m = vals[:, :, mirrors[0]] if use_real else vals[:, :, mirrors[0]].conj()
                    elif q_size == 1:
                        m = np.einsum("rgt,t->rg", vals[:, :, mirrors].conj(), q_arr)
                    else:
                        m = np.einsum("rgt,tg->rg", vals[:, :, mirrors].conj(), q_arr)
                    W_mir[:, :, i1, i2] = m
                    if i1 != i2:
                        W_mir[:, :, i2, i1] = m if use_real else m.conj()

            for two_K, entries in tile_amps.items():
                n_blk = len(selected_indices[two_K])
                x_view = X_buf[:g_len, :, :n_blk]
                x_2d = x_view.reshape(g_len * n_ek, n_blk)
                block = blocks[two_K]
                for _, A, A_flat_H in entries:
                    bra = A_flat_H[:, : g_len * n_ek]
                    for local_r in range(r_len):
                        np.matmul(W_prim[local_r], A[:g_len], out=x_view)
                        target = block[radial + local_r]
                        _accumulate_electric_product(target, bra, x_2d, product_buf)
                        if W_mir is not None:
                            np.matmul(W_mir[local_r], A[:g_len], out=x_view)
                            _accumulate_electric_product(target, bra, x_2d, product_buf, reflect=True)

    result: dict[int, NDArray[np.float64] | NDArray[np.complex128]] = {}
    for two_K, block in blocks.items():
        block *= vbasis.normalization
        if not use_real:
            idx_d = np.arange(block.shape[-1])
            block[:, idx_d, idx_d] = block[:, idx_d, idx_d].real
        result[two_K] = cast(NDArray[np.float64] | NDArray[np.complex128], block if batched else block[0])
    return result


def device_spin_vbasis(vbasis: SpinVBasis, device: JaxDevice) -> SpinVBasisDevice:
    """Return a lightweight device handle for unified SpinVBasis contractions."""
    return SpinVBasisDevice(scalar=vbasis.scalar)


@partial(jax.jit, donate_argnums=(0,), static_argnames=("is_full",))
def _scalar_k_update_device(
    block: jax.Array,
    positions: jax.Array,
    rows_real: jax.Array,
    rows_imag: jax.Array,
    weights: jax.Array,
    is_full: bool,
) -> jax.Array:
    projected = weighted_gemm_device(rows_real, weights, rows_real) + weighted_gemm_device(rows_imag, weights, rows_imag)
    if is_full:
        return block + projected
    return block.at[:, positions[:, None], positions[None, :]].add(projected, unique_indices=True)


@partial(jax.jit, donate_argnums=(0,))
def _set_radial_slice_device(target: jax.Array, start: int, chunk: jax.Array) -> jax.Array:
    return jax.lax.dynamic_update_slice_in_dim(target, chunk, start, axis=0)


@partial(jax.jit, static_argnames=("q_is_scalar", "reflect", "use_real", "subset_active"))
def _build_electronic_weights_device(
    vals_5d: jax.Array,
    q_tile: jax.Array,
    mir_orb_map: jax.Array | None,
    active_flat_idx: jax.Array | None,
    *,
    q_is_scalar: bool,
    reflect: bool,
    use_real: bool,
    subset_active: bool,
) -> tuple[jax.Array, jax.Array | None]:
    r_len, g_len = vals_5d.shape[:2]
    n_full = vals_5d.shape[3] * q_tile.shape[1]
    subscripts = "rgsou,spv->rgopuv" if q_is_scalar else "rgsou,spvg->rgopuv"
    w_prim = jnp.einsum(subscripts, vals_5d, q_tile).reshape(r_len, g_len, n_full, n_full)
    if subset_active:
        assert active_flat_idx is not None
        w_prim = w_prim[:, :, active_flat_idx[:, None], active_flat_idx[None, :]]
    if not reflect:
        return w_prim, None
    assert mir_orb_map is not None
    vals_mir = vals_5d[:, :, :, mir_orb_map[:, None], mir_orb_map[None, :]]
    if not use_real:
        vals_mir = jnp.conj(vals_mir)
    w_mir = jnp.einsum(subscripts, vals_mir, q_tile).reshape(r_len, g_len, n_full, n_full)
    if subset_active:
        assert active_flat_idx is not None
        w_mir = w_mir[:, :, active_flat_idx[:, None], active_flat_idx[None, :]]
    return w_prim, w_mir


@partial(jax.jit, donate_argnums=(0,), static_argnames=("reflect", "use_real"))
def _contract_electronic_k_device(
    block: jax.Array,
    w_prim: jax.Array,
    w_mir: jax.Array | None,
    amps: jax.Array,
    *,
    reflect: bool,
    use_real: bool,
) -> jax.Array:
    r_len = w_prim.shape[0]
    n_blk = amps.shape[-1]
    a_conj = (amps if use_real else jnp.conj(amps)).reshape(-1, n_blk).T
    x_prim = jnp.matmul(w_prim, amps[None, :, :, :])
    v_prim = (a_conj @ x_prim.transpose(1, 2, 0, 3).reshape(-1, r_len * n_blk)).reshape(n_blk, r_len, n_blk).transpose(1, 0, 2)
    block = block + v_prim
    if reflect:
        assert w_mir is not None
        x_mir = jnp.matmul(w_mir, amps[None, :, :, :])
        v_mir = (a_conj @ x_mir.transpose(1, 2, 0, 3).reshape(-1, r_len * n_blk)).reshape(n_blk, r_len, n_blk).transpose(1, 0, 2)
        block = block + (v_mir if use_real else jnp.conj(v_mir))
    return block


@partial(jax.jit, donate_argnums=(0,), static_argnames=("use_real",))
def _finalize_k_block_device(block: jax.Array, normalization: float, *, use_real: bool) -> jax.Array:
    block = normalization * block
    if not use_real:
        idx = jnp.arange(block.shape[-1])
        block = block.at[:, idx, idx].set(block[:, idx, idx].real)
    else:
        block = 0.5 * (block + block.swapaxes(-1, -2))
    return block


@dataclass(frozen=True)
class _ScalarKGroupDevice:
    positions: jax.Array
    is_full: bool
    rows_real: jax.Array | NDArray[np.float64]
    rows_imag: jax.Array | NDArray[np.float64]


@dataclass(frozen=True)
class SpinVBasisByKDevice:
    """Device-resident or memory-bounded multi-K contraction handle for GPU/JAX."""

    scalar: bool
    k_order: tuple[int, ...]
    k_sizes: dict[int, int]
    resident: bool
    # Scalar path fields
    scalar_groups: dict[int, tuple[_ScalarKGroupDevice, ...]] = ()  # type: ignore[assignment]
    # Electronic path fields
    n_orb: int = 0
    n_sp: int = 0
    n_ek: int = 0
    q_size: int = 1
    is_real_amps: bool = False
    is_real_proj: bool = False
    q_spin_dev: jax.Array | None = None
    mir_orb_map_dev: jax.Array | None = None
    active_flat_idx_dev: jax.Array | None = None
    subset_active: bool = False
    elec_amps: dict[int, tuple[jax.Array | NDArray[np.float64] | NDArray[np.complex128], ...]] = ()  # type: ignore[assignment]


def device_spin_vbasis_by_K(
    vbasis: SpinVBasis,
    k_slices: Mapping[int, slice],
    device: JaxDevice,
) -> SpinVBasisByKDevice:
    """Pre-pack and optionally stage multi-K BF amplitudes and spin projectors on device."""
    k_order = tuple(k_slices.keys())
    selected_indices: dict[int, tuple[int, ...]] = {}
    k_sizes: dict[int, int] = {}
    for two_K in k_order:
        sl = k_slices[two_K]
        indices = tuple(range(sl.start, sl.stop))
        channel_selection(vbasis.n_channel, indices)
        selected_indices[two_K] = indices
        k_sizes[two_K] = len(indices)

    budget = kernel_budget_bytes()
    resident_cap = max(16 * 1024**2, budget // 2)

    if vbasis.scalar:
        raw_groups: dict[int, list[tuple[NDArray[np.int64], bool, NDArray[np.float64], NDArray[np.float64]]]] = {}
        total_bytes = 0
        for two_K in k_order:
            indices = selected_indices[two_K]
            n_blk = len(indices)
            grouped: dict[AmplitudeKey, list[tuple[int, AmpArray]]] = {}
            for local, idx in enumerate(indices):
                for key, row in vbasis.amplitudes[idx].items():
                    grouped.setdefault(key, []).append((local, row))
            entries = []
            for items in grouped.values():
                locs, rows = zip(*items, strict=True)
                pos = np.asarray(locs, dtype=np.int64)
                is_full = len(locs) == n_blk and locs == tuple(range(n_blk))
                stacked = np.stack(rows)
                rows_r = np.ascontiguousarray(stacked.real, dtype=np.float64)
                rows_i = np.ascontiguousarray(stacked.imag, dtype=np.float64) if np.iscomplexobj(stacked) else np.zeros_like(rows_r)
                total_bytes += rows_r.nbytes + rows_i.nbytes
                entries.append((pos, is_full, rows_r, rows_i))
            raw_groups[two_K] = entries

        resident = total_bytes <= resident_cap
        scalar_groups: dict[int, tuple[_ScalarKGroupDevice, ...]] = {}
        for two_K, entries in raw_groups.items():
            scalar_groups[two_K] = tuple(
                _ScalarKGroupDevice(
                    positions=jax.device_put(pos, device),
                    is_full=is_full,
                    rows_real=jax.device_put(rows_r, device) if resident else rows_r,
                    rows_imag=jax.device_put(rows_i, device) if resident else rows_i,
                )
                for pos, is_full, rows_r, rows_i in entries
            )
        return SpinVBasisByKDevice(
            scalar=True,
            k_order=k_order,
            k_sizes=k_sizes,
            resident=resident,
            scalar_groups=scalar_groups,
        )

    assert vbasis.orbital_index is not None and vbasis.projectors is not None and vbasis.active_projectors is not None
    n_grid = prod(vbasis.grid_shape) if vbasis.grid_shape else 1
    n_orb = len(vbasis.orbital_states)
    two_S_X, two_S_Y = vbasis.basis.monomer_X.two_S, vbasis.basis.monomer_Y.two_S
    n_sX, n_sY = two_S_X + 1, two_S_Y + 1
    n_sp = n_sX * n_sY
    n_spin = len(vbasis.two_total_spins)
    q_size = vbasis.projectors.shape[-1]

    all_eks_set: set[tuple[int, int, int, int]] = set()
    for indices in selected_indices.values():
        for idx in indices:
            for key in vbasis.amplitudes[idx]:
                all_eks_set.add(key[:4])
    all_eks = sorted(all_eks_set)
    n_ek = len(all_eks)
    ek_to_idx = {ek: i for i, ek in enumerate(all_eks)}

    is_real_amps = not any(
        np.iscomplexobj(a) for indices in selected_indices.values() for idx in indices for a in vbasis.amplitudes[idx].values()
    )
    is_real_proj = bool(np.all(vbasis.projectors.imag == 0.0))
    amp_dtype = np.float64 if is_real_amps else np.complex128
    q_dtype = np.float64 if is_real_proj else np.complex128

    # Build compact (n_spin, n_sp, n_sp, q_size) projector tensor without orbital duplication.
    q_spin = np.zeros((n_spin, n_sp, n_sp, q_size), dtype=q_dtype)
    for s in range(n_spin):
        for ix1 in range(n_sX):
            for iy1 in range(n_sY):
                p1 = ix1 * n_sY + iy1
                for ix2 in range(n_sX):
                    for iy2 in range(n_sY):
                        if vbasis.active_projectors[s, ix1, iy1, ix2, iy2]:
                            p2 = ix2 * n_sY + iy2
                            val = vbasis.projectors[s, ix1, iy1, ix2, iy2, :]
                            q_spin[s, p1, p2, :] = val.real if is_real_proj else val
    q_spin_dev = jax.device_put(q_spin[:, :, :, 0] if q_size == 1 else q_spin, device)

    mir_orb_map_dev = None
    if vbasis.reflect_orbitals:
        mir_map = np.asarray(
            [vbasis.orbital_index[(-state.two_a_X, -state.two_a_Y)] for state in vbasis.orbital_states],
            dtype=np.int64,
        )
        mir_orb_map_dev = jax.device_put(mir_map, device)

    flat_indices = np.asarray(
        [
            vbasis.orbital_index[(ek[0], ek[2])] * n_sp + ((ek[1] + two_S_X) // 2) * n_sY + ((ek[3] + two_S_Y) // 2)
            for ek in all_eks
        ],
        dtype=np.int64,
    )
    n_full = n_orb * n_sp
    subset_active = not (n_ek == n_full and np.array_equal(flat_indices, np.arange(n_full, dtype=np.int64)))
    active_flat_idx_dev = jax.device_put(flat_indices, device) if subset_active else None

    raw_elec_amps: dict[int, list[NDArray[np.float64] | NDArray[np.complex128]]] = {}
    total_bytes = 0
    for two_K in k_order:
        indices = selected_indices[two_K]
        n_blk = len(indices)
        nk_map: dict[tuple[int, int, int, int], list[tuple[int, int, AmpArray]]] = {}
        for local, idx in enumerate(indices):
            for key, row in vbasis.amplitudes[idx].items():
                nk_map.setdefault(key[4:], []).append((ek_to_idx[key[:4]], local, row))
        entries = []
        for items in nk_map.values():
            arr = np.zeros((n_grid, n_ek, n_blk), dtype=amp_dtype)
            for ei, local, row in items:
                arr[:, ei, local] = row.real if (is_real_amps and np.iscomplexobj(row)) else row
            total_bytes += arr.nbytes
            entries.append(arr)
        raw_elec_amps[two_K] = entries

    resident = total_bytes <= resident_cap
    elec_amps: dict[int, tuple[jax.Array | NDArray[np.float64] | NDArray[np.complex128], ...]] = {
        two_K: tuple(jax.device_put(arr, device) if resident else arr for arr in entries)
        for two_K, entries in raw_elec_amps.items()
    }
    return SpinVBasisByKDevice(
        scalar=False,
        k_order=k_order,
        k_sizes=k_sizes,
        resident=resident,
        n_orb=n_orb,
        n_sp=n_sp,
        n_ek=n_ek,
        q_size=q_size,
        is_real_amps=is_real_amps,
        is_real_proj=is_real_proj,
        q_spin_dev=q_spin_dev,
        mir_orb_map_dev=mir_orb_map_dev,
        active_flat_idx_dev=active_flat_idx_dev,
        subset_active=subset_active,
        elec_amps=elec_amps,
    )


def contract_spin_vbasis_by_K_device(
    vbasis: SpinVBasis,
    handle: SpinVBasisByKDevice,
    potential: NDArray[np.float64] | NDArray[np.complex128] | jax.Array,
    device: JaxDevice,
) -> dict[int, jax.Array]:
    """Contract a scalar or spin-resolved PES into compact per-two_K blocks on a JAX device."""
    if handle.scalar != vbasis.scalar:
        raise TypeError("SpinVBasisByKDevice handle does not match SpinVBasis scalar/electronic mode")
    batches, batched = _potential_batches(vbasis, potential)
    if not handle.k_order:
        return {}

    n_radial, n_grid = batches.shape[:2]
    budget = kernel_budget_bytes()
    batches_dev = batches if isinstance(batches, jax.Array) else jax.device_put(np.asarray(batches), device)

    if handle.scalar:
        blocks = {
            two_K: jnp.zeros((n_radial, handle.k_sizes[two_K], handle.k_sizes[two_K]), dtype=jnp.float64, device=device)
            for two_K in handle.k_order
        }
        if not n_radial or not n_grid:
            return {two_K: (mat if batched else mat[0]) for two_K, mat in blocks.items()}
        max_blk = max(handle.k_sizes.values(), default=1)
        grid_chunk = n_grid if handle.resident else max(1, min(n_grid, budget // max(1, 32 * max_blk)))
        radial_chunk = max(1, min(n_radial, budget // max(1, 16 * max_blk * grid_chunk)))
        for radial in range(0, n_radial, radial_chunk):
            stop = min(radial + radial_chunk, n_radial)
            r_len = stop - radial
            for two_K in handle.k_order:
                n_blk = handle.k_sizes[two_K]
                chunk_block = jnp.zeros((r_len, n_blk, n_blk), dtype=jnp.float64, device=device)
                for first in range(0, n_grid, grid_chunk):
                    last = min(first + grid_chunk, n_grid)
                    weights = batches_dev[radial:stop, first:last]
                    for group in handle.scalar_groups[two_K]:
                        r_real = (
                            group.rows_real[:, first:last]
                            if isinstance(group.rows_real, jax.Array)
                            else jax.device_put(group.rows_real[:, first:last], device)
                        )
                        r_imag = (
                            group.rows_imag[:, first:last]
                            if isinstance(group.rows_imag, jax.Array)
                            else jax.device_put(group.rows_imag[:, first:last], device)
                        )
                        chunk_block = _scalar_k_update_device(chunk_block, group.positions, r_real, r_imag, weights, group.is_full)
                chunk_block = _finalize_k_block_device(chunk_block, vbasis.normalization, use_real=True)
                if radial_chunk >= n_radial:
                    blocks[two_K] = chunk_block
                else:
                    blocks[two_K] = _set_radial_slice_device(blocks[two_K], radial, chunk_block)
                    blocks[two_K].block_until_ready()
        return {two_K: (mat if batched else mat[0]) for two_K, mat in blocks.items()}

    assert handle.q_spin_dev is not None
    is_real_pes = not jnp.issubdtype(batches_dev.dtype, jnp.complexfloating)
    use_real = handle.is_real_amps and is_real_pes and handle.is_real_proj
    dtype = jnp.float64 if use_real else jnp.complex128
    itemsize = np.dtype(np.float64 if use_real else np.complex128).itemsize

    blocks = {two_K: jnp.zeros((n_radial, handle.k_sizes[two_K], handle.k_sizes[two_K]), dtype=dtype, device=device) for two_K in handle.k_order}
    if not n_radial or not n_grid or handle.n_ek == 0:
        return {two_K: (mat if batched else mat[0]) for two_K, mat in blocks.items()}

    n_spin = len(vbasis.two_total_spins)
    n_orb = handle.n_orb
    max_blk = max(handle.k_sizes.values(), default=1)
    n_w_copies = 2 if vbasis.reflect_orbitals else 1
    # Bound scratch VRAM: W_prim + W_mir + X_p + tiled A within kernel_budget_bytes().
    bytes_per_r_grid = itemsize * (n_w_copies * handle.n_ek**2 + handle.n_ek * max_blk + n_spin * n_orb**2)
    grid_chunk = n_grid if handle.resident else max(1, min(n_grid, budget // max(1, bytes_per_r_grid + 2 * handle.n_ek * max_blk * itemsize)))
    radial_chunk = max(1, min(n_radial, budget // max(1, bytes_per_r_grid * grid_chunk)))
    if radial_chunk == 1 and bytes_per_r_grid * grid_chunk > budget:
        grid_chunk = max(1, budget // max(1, bytes_per_r_grid))

    q_is_scalar = handle.q_size == 1
    for radial in range(0, n_radial, radial_chunk):
        stop = min(radial + radial_chunk, n_radial)
        r_len = stop - radial
        chunk_blocks = {
            two_K: jnp.zeros((r_len, handle.k_sizes[two_K], handle.k_sizes[two_K]), dtype=dtype, device=device) for two_K in handle.k_order
        }
        for first in range(0, n_grid, grid_chunk):
            last = min(first + grid_chunk, n_grid)
            vals_5d = batches_dev[radial:stop, first:last].reshape(r_len, last - first, n_spin, n_orb, n_orb)
            if not use_real and not jnp.issubdtype(vals_5d.dtype, jnp.complexfloating):
                vals_5d = vals_5d.astype(jnp.complex128)
            if q_is_scalar:
                q_tile = handle.q_spin_dev
            else:
                ang_idx = jax.device_put(np.arange(first, last, dtype=np.int64) % handle.q_size, device)
                q_tile = handle.q_spin_dev[:, :, :, ang_idx]
            if not use_real and not jnp.issubdtype(q_tile.dtype, jnp.complexfloating):
                q_tile = q_tile.astype(jnp.complex128)
            w_prim, w_mir = _build_electronic_weights_device(
                vals_5d,
                q_tile,
                handle.mir_orb_map_dev,
                handle.active_flat_idx_dev,
                q_is_scalar=q_is_scalar,
                reflect=vbasis.reflect_orbitals,
                use_real=use_real,
                subset_active=handle.subset_active,
            )
            for two_K in handle.k_order:
                blk = chunk_blocks[two_K]
                for amp_arr in handle.elec_amps[two_K]:
                    amp_tile = (
                        amp_arr[first:last]
                        if isinstance(amp_arr, jax.Array)
                        else jax.device_put(amp_arr[first:last], device)
                    )
                    if not use_real and not jnp.issubdtype(amp_tile.dtype, jnp.complexfloating):
                        amp_tile = amp_tile.astype(jnp.complex128)
                    blk = _contract_electronic_k_device(
                        blk,
                        w_prim,
                        w_mir,
                        amp_tile,
                        reflect=vbasis.reflect_orbitals,
                        use_real=use_real,
                    )
                chunk_blocks[two_K] = blk
            del w_prim, w_mir, vals_5d
            if grid_chunk < n_grid:
                for blk in chunk_blocks.values():
                    blk.block_until_ready()

        for two_K in handle.k_order:
            done_blk = _finalize_k_block_device(chunk_blocks[two_K], vbasis.normalization, use_real=use_real)
            if radial_chunk >= n_radial:
                blocks[two_K] = done_blk
            else:
                blocks[two_K] = _set_radial_slice_device(blocks[two_K], radial, done_blk)
                blocks[two_K].block_until_ready()
    return {two_K: (mat if batched else mat[0]) for two_K, mat in blocks.items()}


def contract_spin_vbasis_device(
    vbasis: SpinVBasis,
    handle: SpinVBasisDevice,
    potential: NDArray[np.float64] | NDArray[np.complex128] | jax.Array,
    device: JaxDevice,
    channel_indices: Sequence[int] | None = None,
) -> jax.Array:
    """Contract a scalar or spin-resolved PES into the SpinChannelBasis on a JAX device."""
    if handle.scalar != vbasis.scalar:
        raise TypeError("SpinVBasisDevice handle does not match SpinVBasis scalar/electronic mode")
    batches, batched = _potential_batches(vbasis, potential)
    indices = tuple(range(vbasis.n_channel)) if channel_indices is None else tuple(channel_indices)
    channel_selection(vbasis.n_channel, indices)
    if vbasis.scalar:
        matrix = project_amplitudes(vbasis.amplitudes, vbasis.two_K, indices, batches, vbasis.normalization, None, device)
    else:
        matrix = _contract_electronic_fast(vbasis, batches, indices, device)
    return cast(jax.Array, matrix if batched else matrix[0])


def dd_ele_ele_matrix(
    basis: SpinChannelBasis,
    quadrature: AngularQuadrature,
    *,
    vbasis: SpinVBasis | None = None,
) -> NDArray[np.float64]:
    r"""Build the dimensionless electron-electron magnetic dipole matrix M_dd (Paper §5.2).

    Uses BLAS GEMM grouped by (two_K, orbital, nuclear spectator) and spin pairs.
    """
    mon_X, mon_Y = basis.monomer_X, basis.monomer_Y
    if mon_X.two_S == 0 or mon_Y.two_S == 0 or basis.n_channel == 0:
        return np.zeros((basis.n_channel, basis.n_channel), dtype=np.float64)

    if vbasis is not None and vbasis.basis is basis:
        grid_shape, amplitudes = vbasis.grid_shape, vbasis.amplitudes
    else:
        grid_shape, amplitudes = build_channel_amplitudes(basis, quadrature)

    O_dd = _bf_ele_ele_operator(mon_X.two_S, mon_Y.two_S)
    Q_dd = rotate_spin_operator(O_dd, mon_X.two_S, mon_Y.two_S, mon_X.kind, mon_Y.kind, quadrature)
    both_diatom = mon_X.is_diatom and mon_Y.is_diatom
    norm = 1.0 / np.pi if both_diatom else 1.0

    n_grid = prod(grid_shape) if grid_shape else 1
    n_ang = Q_dd.shape[-1]
    n_rad = n_grid // n_ang
    two_S_X, two_S_Y = mon_X.two_S, mon_Y.two_S

    # Group channel rows by conserved key (two_K, a_X, a_Y, n_X, n_Y), then spin (sigma_X, sigma_Y)
    groups: dict[tuple[int, int, int, int, int, int, int], dict[tuple[int, int], list[tuple[int, AmpArray]]]] = {}
    for ch_idx, ch in enumerate(basis):
        for key, amp in amplitudes[ch_idx].items():
            conserved = (ch.two_K, key[0], key[2], key[4], key[5], key[6], key[7])
            spin_pair = (key[1], key[3])
            groups.setdefault(conserved, {}).setdefault(spin_pair, []).append((ch_idx, amp))

    matrix = np.zeros((basis.n_channel, basis.n_channel), dtype=np.float64)
    q_cache: dict[tuple[int, int, int, int], NDArray[np.complex128]] = {}

    for spin_map in groups.values():
        spin_keys = sorted(spin_map.keys())
        stacked = {sk: (np.asarray([i for i, _ in items], dtype=np.int64), np.stack([a for _, a in items])) for sk, items in spin_map.items()}
        for i1, s1 in enumerate(spin_keys):
            pos1, A1 = stacked[s1]
            ix1, iy1 = (s1[0] + two_S_X) // 2, (s1[1] + two_S_Y) // 2
            A1_conj = A1.conj() if np.iscomplexobj(A1) else A1
            for i2 in range(i1, len(spin_keys)):
                s2 = spin_keys[i2]
                ix2, iy2 = (s2[0] + two_S_X) // 2, (s2[1] + two_S_Y) // 2
                q_key = (ix1, iy1, ix2, iy2)
                if q_key not in q_cache:
                    q_ang = Q_dd[ix1, iy1, ix2, iy2]
                    q_cache[q_key] = np.tile(q_ang, n_rad) if n_rad > 1 else q_ang
                q_flat = q_cache[q_key]
                if not np.any(q_flat):
                    continue
                pos2, A2 = stacked[s2]
                contrib = ((A1_conj * q_flat[None, :]) @ A2.T).real
                matrix[np.ix_(pos1, pos2)] += contrib
                if i1 != i2:
                    matrix[np.ix_(pos2, pos1)] += contrib.T

    matrix *= norm
    return 0.5 * (matrix + matrix.T)
