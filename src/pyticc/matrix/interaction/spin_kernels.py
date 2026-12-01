"""Unified spin-rotated interaction kernels for V_PES (§5.1) and V_ele_ele (§5.2)."""

from collections.abc import Sequence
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
) -> SpinVBasis:
    """Prepare the unified V_PES contraction kernel (scalar or total-spin-resolved)."""
    if (two_total_spins is None) != (orbital_states is None):
        raise ValueError("two_total_spins and orbital_states must be provided together")
    mon_X, mon_Y = basis.monomer_X, basis.monomer_Y
    both_diatom = mon_X.is_diatom and mon_Y.is_diatom
    grid_shape, amplitudes = build_channel_amplitudes(basis, quadrature)
    two_K = np.asarray([c.two_K for c in basis], dtype=np.int64)

    if two_total_spins is None:
        return SpinVBasis(
            basis=basis,
            grid_shape=grid_shape,
            amplitudes=amplitudes,
            two_K=two_K,
            scalar=True,
            normalization=1.0 / np.pi if both_diatom else 1.0,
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
        reflect_orbitals=both_diatom,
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
                q_arr = vbasis.projectors[active_spins, ix1, iy1, ix2, iy2, :]
                if use_real:
                    q_arr = q_arr.real
                is_unit_single = len(active_spins) == 1 and q_size == 1 and abs(q_arr[0, 0] - 1.0) < 1e-15
                real_refl = (
                    mirrors is not None
                    and is_real_pes
                    and bool(np.array_equal(comps, mirrors))
                    and bool(np.all(q_arr.imag == 0.0) if np.iscomplexobj(q_arr) else True)
                )
                active_pairs.append((ek1, ek2, i1 == i2, shared_nuc, comps, mirrors, q_arr, is_unit_single, real_refl))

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

                for ek1, ek2, same_elec, shared_nuc, comps, mirrors, q_arr, is_unit_single, real_refl in active_pairs:
                    if device is None:
                        vals_np = np.asarray(values_slice)
                        if is_unit_single:
                            primary = vals_np[:, :, comps[0]]
                        elif q_size == 1:
                            primary = np.einsum("rgt,t->rg", vals_np[:, :, comps], q_arr[:, 0])
                        else:
                            assert angular_idx is not None
                            primary = np.einsum("rgt,tg->rg", vals_np[:, :, comps], q_arr[:, angular_idx])
                        mirror_w = None
                        if mirrors is not None and not real_refl:
                            if is_unit_single:
                                mirror_w = vals_np[:, :, mirrors[0]].conj()
                            elif q_size == 1:
                                mirror_w = np.einsum("rgt,t->rg", vals_np[:, :, mirrors].conj(), q_arr[:, 0])
                            else:
                                assert angular_idx is not None
                                mirror_w = np.einsum("rgt,tg->rg", vals_np[:, :, mirrors].conj(), q_arr[:, angular_idx])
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
                            block[:, bra_pos[:, None], ket_pos[None, :]] += projected
                            if not same_elec:
                                block[:, ket_pos[:, None], bra_pos[None, :]] += projected.conj().swapaxes(-1, -2)
                    else:
                        assert vals_dev is not None
                        if is_unit_single:
                            primary_d = vals_dev[:, :, int(comps[0])]
                        elif q_size == 1:
                            primary_d = jnp.einsum("rgt,t->rg", vals_dev[:, :, comps], jax.device_put(q_arr[:, 0], device))
                        else:
                            assert angular_idx is not None
                            primary_d = jnp.einsum("rgt,tg->rg", vals_dev[:, :, comps], jax.device_put(q_arr[:, angular_idx], device))
                        mirror_d = None
                        if mirrors is not None and not real_refl:
                            if is_unit_single:
                                mirror_d = vals_dev[:, :, int(mirrors[0])].conj()
                            elif q_size == 1:
                                mirror_d = jnp.einsum("rgt,t->rg", vals_dev[:, :, mirrors].conj(), jax.device_put(q_arr[:, 0], device))
                            else:
                                assert angular_idx is not None
                                mirror_d = jnp.einsum("rgt,tg->rg", vals_dev[:, :, mirrors].conj(), jax.device_put(q_arr[:, angular_idx], device))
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


def device_spin_vbasis(vbasis: SpinVBasis, device: JaxDevice) -> SpinVBasisDevice:
    """Return a lightweight device handle for unified SpinVBasis contractions."""
    return SpinVBasisDevice(scalar=vbasis.scalar)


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
