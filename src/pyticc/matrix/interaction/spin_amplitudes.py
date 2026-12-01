"""Unified factorized monomer and two-body BF channel amplitudes (Paper §4.1)."""

from dataclasses import dataclass
from math import prod

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.angle import clebsch_gordan_half, norm_reduced_wigner_d_half
from pyticc.spin.atom import AtomFSBasis
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.diatom import DiatomFSBasis
from pyticc.spin.monomer import SpinMonomerBasis

AmplitudeKey = tuple[int, int, int, int, int, int, int, int]
MonomerAmpKey = tuple[int, int, int, int]  # (two_a, two_sigma, two_I, two_kappa_I)


@dataclass(frozen=True)
class AngularQuadrature:
    """Validated angular quadrature nodes (radians) and positive weights for X + Y."""

    theta_X: NDArray[np.float64] | None = None
    theta_weights_X: NDArray[np.float64] | None = None
    theta_Y: NDArray[np.float64] | None = None
    theta_weights_Y: NDArray[np.float64] | None = None
    phi: NDArray[np.float64] | None = None
    phi_weights: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        for name, nodes, weights in (
            ("theta_X", self.theta_X, self.theta_weights_X),
            ("theta_Y", self.theta_Y, self.theta_weights_Y),
            ("phi", self.phi, self.phi_weights),
        ):
            if (nodes is None) != (weights is None):
                raise ValueError(f"{name} nodes and weights must be provided together")
            if nodes is None:
                continue
            n_arr = np.asarray(nodes, dtype=np.float64)
            w_arr = np.asarray(weights, dtype=np.float64)
            if n_arr.ndim != 1 or w_arr.shape != n_arr.shape or n_arr.size == 0:
                raise ValueError(f"{name} nodes and weights must be nonempty 1D arrays of equal length")
            if not np.all(np.isfinite(n_arr)) or not np.all(np.isfinite(w_arr)) or np.any(w_arr <= 0):
                raise ValueError(f"{name} quadrature must be finite with strictly positive weights")
            upper = 2.0 * np.pi if name == "phi" else np.pi
            if np.any(n_arr < 0) or np.any(n_arr > upper):
                raise ValueError(f"{name} nodes must lie on [0, {'2pi' if name == 'phi' else 'pi'}]")
            object.__setattr__(self, name, n_arr)
            object.__setattr__(self, f"{name}_weights" if name == "phi" else f"theta_weights_{name[-1]}", w_arr)

    def validate_for(self, monomer_X: SpinMonomerBasis, monomer_Y: SpinMonomerBasis) -> None:
        """Ensure provided angular grids match the monomer kinds."""
        if monomer_X.is_diatom and self.theta_X is None:
            raise ValueError("Diatomic monomer X requires theta_X quadrature")
        if monomer_X.is_atom and self.theta_X is not None:
            raise ValueError("Atomic monomer X does not use theta_X quadrature")
        if monomer_Y.is_diatom and self.theta_Y is None:
            raise ValueError("Diatomic monomer Y requires theta_Y quadrature")
        if monomer_Y.is_atom and self.theta_Y is not None:
            raise ValueError("Atomic monomer Y does not use theta_Y quadrature")
        both_diatom = monomer_X.is_diatom and monomer_Y.is_diatom
        if both_diatom and self.phi is None:
            raise ValueError("Diatom-diatom scattering requires phi quadrature on [0, pi]")
        if not both_diatom and self.phi is not None:
            raise ValueError("phi quadrature is only used when both monomers are diatoms")


def _atom_monomer_amplitude(
    monomer: SpinMonomerBasis,
    block_idx: int,
    tau: int,
    two_kappa_f: int,
) -> dict[MonomerAmpKey, float]:
    """Return A^i_{zeta f kappa_f; (lambda, mu), (I, kappa_I)} for an atomic monomer."""
    fs = monomer.fs
    assert isinstance(fs, AtomFSBasis)
    block = monomer.blocks[block_idx]
    coeffs = block.coefficients[:, tau]
    result: dict[MonomerAmpKey, float] = {}
    for state, u_coeff in zip(block.coupled_states, coeffs, strict=True):
        if u_coeff == 0.0:
            continue
        two_j = fs.two_j_levels[state.fs_block]
        two_I = state.two_I
        for two_kappa_I in range(-two_I, two_I + 1, 2):
            two_kappa_j = two_kappa_f - two_kappa_I
            if abs(two_kappa_j) > two_j or (two_j - two_kappa_j) % 2:
                continue
            cg_hfs = clebsch_gordan_half(two_j, two_kappa_j, two_I, two_kappa_I, block.two_f)
            if cg_hfs == 0.0:
                continue
            for two_lambda in range(-fs.two_L, fs.two_L + 1, 2):
                two_mu = two_kappa_j - two_lambda
                if abs(two_mu) > fs.two_S or (fs.two_S - two_mu) % 2:
                    continue
                cg_fs = clebsch_gordan_half(fs.two_L, two_lambda, fs.two_S, two_mu, two_j)
                if cg_fs == 0.0:
                    continue
                val = float(u_coeff) * cg_hfs * cg_fs
                if val == 0.0:
                    continue
                key: MonomerAmpKey = (two_lambda, two_mu, two_I, two_kappa_I)
                result[key] = result.get(key, 0.0) + val
    return result


def _diatom_monomer_amplitude(
    monomer: SpinMonomerBasis,
    block_idx: int,
    tau: int,
    two_kappa_f: int,
    theta: NDArray[np.float64],
    sqrt_w_theta: NDArray[np.float64],
    phi: NDArray[np.float64] | None,
    sqrt_w_phi: NDArray[np.float64] | None,
    d_cache: dict[tuple[int, int, int], NDArray[np.float64]],
    phi_cache: dict[int, NDArray[np.complex128]],
) -> dict[MonomerAmpKey, NDArray[np.complex128] | NDArray[np.float64]]:
    """Return weighted A^i_{zeta f kappa_f; (Lambda, Sigma), (I, kappa_I)}(r, theta[, phi])."""
    fs = monomer.fs
    assert isinstance(fs, DiatomFSBasis)
    vib = fs.vib
    block = monomer.blocks[block_idx]
    prim_coeffs = block.primitive_coefficients[:, tau]
    result: dict[MonomerAmpKey, NDArray[np.complex128] | NDArray[np.float64]] = {}
    for prim, coeff in zip(block.primitive_states, prim_coeffs, strict=True):
        if coeff == 0.0:
            continue
        s = prim.fs_state
        two_I = prim.two_I
        radial = vib.wavefunctions[:, s.v]
        for two_kappa_I in range(-two_I, two_I + 1, 2):
            two_kappa_j = two_kappa_f - two_kappa_I
            if abs(two_kappa_j) > s.two_j or (s.two_j - two_kappa_j) % 2:
                continue
            cg_hfs = clebsch_gordan_half(s.two_j, two_kappa_j, two_I, two_kappa_I, block.two_f)
            if cg_hfs == 0.0:
                continue
            d_key = (s.two_j, two_kappa_j, s.two_omega)
            if d_key not in d_cache:
                d_cache[d_key] = sqrt_w_theta * np.asarray(norm_reduced_wigner_d_half(*d_key, theta), dtype=np.float64)
            ang = d_cache[d_key]
            if phi is not None and sqrt_w_phi is not None:
                if two_kappa_j not in phi_cache:
                    phi_cache[two_kappa_j] = sqrt_w_phi * np.exp(0.5j * two_kappa_j * phi)
                # Shape: (n_r, n_theta, n_phi)
                amp = (float(coeff) * cg_hfs) * radial[:, None, None] * ang[None, :, None] * phi_cache[two_kappa_j][None, None, :]
            else:
                # Shape: (n_r, n_theta)
                amp = (float(coeff) * cg_hfs) * np.multiply.outer(radial, ang)
            key: MonomerAmpKey = (s.two_lambda, s.two_sigma, two_I, two_kappa_I)
            result[key] = result[key] + amp if key in result else amp
    return result


def build_channel_amplitudes(
    basis: SpinChannelBasis,
    quadrature: AngularQuadrature,
) -> tuple[tuple[int, ...], list[dict[AmplitudeKey, NDArray[np.complex128]]]]:
    r"""Build weighted two-body BF channel amplitudes A^{beta K}_{e_X n_X, e_Y n_Y}(q).

    Formula (Paper §4.1):
        A^{beta K}_{e_X n_X, e_Y n_Y}(q) = sum_{kappa_{f_X} + kappa_{f_Y} = K}
            <f_X kappa_{f_X}, f_Y kappa_{f_Y} | f_XY K>
            A^X_{zeta_X f_X kappa_{f_X}; e_X n_X}(q_X)
            A^Y_{zeta_Y f_Y kappa_{f_Y}; e_Y n_Y}(q_Y).

    Grid axis order:
        atom + atom     : ()
        atom + diatom   : (r_Y, theta_Y)
        diatom + atom   : (r_X, theta_X)
        diatom + diatom : (r_X, r_Y, theta_X, theta_Y, phi)

    If basis.exchange is present, applies A_adapted = A_source @ T_eta.
    """
    mon_X, mon_Y = basis.monomer_X, basis.monomer_Y
    quadrature.validate_for(mon_X, mon_Y)

    both_diatom = mon_X.is_diatom and mon_Y.is_diatom
    if mon_X.is_atom and mon_Y.is_atom:
        grid_shape: tuple[int, ...] = ()
    elif mon_X.is_atom and mon_Y.is_diatom:
        assert quadrature.theta_Y is not None
        grid_shape = (mon_Y.vib.grids.size, quadrature.theta_Y.size)
    elif mon_X.is_diatom and mon_Y.is_atom:
        assert quadrature.theta_X is not None
        grid_shape = (mon_X.vib.grids.size, quadrature.theta_X.size)
    else:
        assert quadrature.theta_X is not None and quadrature.theta_Y is not None and quadrature.phi is not None
        grid_shape = (mon_X.vib.grids.size, mon_Y.vib.grids.size, quadrature.theta_X.size, quadrature.theta_Y.size, quadrature.phi.size)
    n_grid = prod(grid_shape) if grid_shape else 1

    sqrt_wX = None if quadrature.theta_weights_X is None else np.sqrt(quadrature.theta_weights_X)
    sqrt_wY = None if quadrature.theta_weights_Y is None else np.sqrt(quadrature.theta_weights_Y)
    sqrt_wPhi = None if quadrature.phi_weights is None else np.sqrt(quadrature.phi_weights)

    d_cache_X: dict[tuple[int, int, int], NDArray[np.float64]] = {}
    d_cache_Y: dict[tuple[int, int, int], NDArray[np.float64]] = {}
    phi_cache: dict[int, NDArray[np.complex128]] = {}
    amp_cache_X: dict[tuple[int, int, int], dict[MonomerAmpKey, object]] = {}
    amp_cache_Y: dict[tuple[int, int, int], dict[MonomerAmpKey, object]] = {}

    def get_X(block_idx: int, tau: int, two_kf: int) -> dict[MonomerAmpKey, object]:
        key = (block_idx, tau, two_kf)
        if key not in amp_cache_X:
            if mon_X.is_atom:
                amp_cache_X[key] = _atom_monomer_amplitude(mon_X, block_idx, tau, two_kf)
            else:
                assert quadrature.theta_X is not None and sqrt_wX is not None
                amp_cache_X[key] = _diatom_monomer_amplitude(
                    mon_X,
                    block_idx,
                    tau,
                    two_kf,
                    quadrature.theta_X,
                    sqrt_wX,
                    quadrature.phi if both_diatom else None,
                    sqrt_wPhi if both_diatom else None,
                    d_cache_X,
                    phi_cache,
                )
        return amp_cache_X[key]

    def get_Y(block_idx: int, tau: int, two_kf: int) -> dict[MonomerAmpKey, object]:
        key = (block_idx, tau, two_kf)
        if key not in amp_cache_Y:
            if mon_Y.is_atom:
                amp_cache_Y[key] = _atom_monomer_amplitude(mon_Y, block_idx, tau, two_kf)
            else:
                assert quadrature.theta_Y is not None and sqrt_wY is not None
                amp_cache_Y[key] = _diatom_monomer_amplitude(
                    mon_Y, block_idx, tau, two_kf, quadrature.theta_Y, sqrt_wY, None, None, d_cache_Y, phi_cache
                )
        return amp_cache_Y[key]

    source = basis.channels if basis.exchange is None else basis.exchange.source_channels
    amp_dtype = np.complex128 if both_diatom else np.float64
    amplitudes: list[dict[AmplitudeKey, NDArray[np.float64] | NDArray[np.complex128]]] = []
    for channel in source:
        two_fX = mon_X.blocks[channel.block_X].two_f
        two_fY = mon_Y.blocks[channel.block_Y].two_f
        combined: dict[AmplitudeKey, NDArray[np.float64] | NDArray[np.complex128]] = {}
        for two_kfX in range(-two_fX, two_fX + 1, 2):
            two_kfY = channel.two_K - two_kfX
            if abs(two_kfY) > two_fY or (two_fY - two_kfY) % 2:
                continue
            cg_couple = clebsch_gordan_half(two_fX, two_kfX, two_fY, two_kfY, channel.two_fXY)
            if cg_couple == 0.0:
                continue
            dict_X = get_X(channel.block_X, channel.tau_X, two_kfX)
            if not dict_X:
                continue
            dict_Y = get_Y(channel.block_Y, channel.tau_Y, two_kfY)
            if not dict_Y:
                continue
            for (aX, sX, IX, kIX), valX in dict_X.items():
                for (aY, sY, IY, kIY), valY in dict_Y.items():
                    if mon_X.is_atom and mon_Y.is_atom:
                        prod_val = np.array([cg_couple * valX * valY], dtype=amp_dtype)  # type: ignore[operator]
                    elif mon_X.is_atom and mon_Y.is_diatom:
                        prod_val = np.asarray(cg_couple * valX * valY, dtype=amp_dtype).reshape(n_grid)  # type: ignore[operator]
                    elif mon_X.is_diatom and mon_Y.is_atom:
                        prod_val = np.asarray(cg_couple * valX * valY, dtype=amp_dtype).reshape(n_grid)  # type: ignore[operator]
                    else:
                        arrX = np.asarray(valX, dtype=np.complex128)
                        arrY = np.asarray(valY, dtype=np.float64)
                        prod_val = (cg_couple * arrX[:, None, :, None, :] * arrY[None, :, None, :, None]).reshape(n_grid)
                    key: AmplitudeKey = (aX, sX, aY, sY, IX, kIX, IY, kIY)
                    combined[key] = combined[key] + prod_val if key in combined else prod_val
        amplitudes.append(combined)

    if basis.exchange is not None:
        adapted: list[dict[AmplitudeKey, NDArray[np.float64] | NDArray[np.complex128]]] = []
        for indices, coeffs in zip(basis.exchange.source_indices, basis.exchange.coefficients, strict=True):
            combined = {}
            for idx, c in zip(indices, coeffs, strict=True):
                if c == 0.0:
                    continue
                for key, amp in amplitudes[int(idx)].items():
                    val = float(c) * amp
                    combined[key] = combined[key] + val if key in combined else val
            adapted.append(combined)
        amplitudes = adapted

    return grid_shape, amplitudes
