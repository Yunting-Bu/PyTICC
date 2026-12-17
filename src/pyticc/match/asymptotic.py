from collections.abc import Sequence

import numpy as np
from loguru import logger
from numpy.typing import ArrayLike, NDArray

from pyticc.basis.channel import ChannelBasis
from pyticc.matrix.centrifugal import get_Umat_BF, get_Umat_spin_BF
from pyticc.spin.channel import SpinChannelBasis, validate_channel_indices


def get_Bmat_BF_to_SF(
    basis: ChannelBasis,
    channel_indices: Sequence[int] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Get the body-fixed to space-fixed asymptotic transformation for closed-shell channels."""
    indices = tuple(range(basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    if not indices:
        message = "At least one channel is required for the BF-to-SF transformation"
        logger.error(message)
        raise ValueError(message)

    channels = tuple(basis[index] for index in indices)
    Umat = get_Umat_BF(basis, indices)
    n_channel = len(indices)
    Bmat = np.zeros((n_channel, n_channel), dtype=np.float64)
    L = np.empty(n_channel, dtype=np.float64)

    groups: dict[tuple[object, object, int], list[int]] = {}
    for local_index, channel in enumerate(channels):
        groups.setdefault((channel.mis_X, channel.mis_Y, channel.j_couple), []).append(local_index)

    for positions_list in groups.values():
        positions = np.asarray(positions_list, dtype=np.int64)
        eigenvalues, eigenvectors = np.linalg.eigh(Umat[np.ix_(positions, positions)])
        if np.min(eigenvalues) < -1.0e-10:
            message = f"Centrifugal matrix has a negative eigenvalue {np.min(eigenvalues)}"
            logger.error(message)
            raise ValueError(message)

        channel = channels[positions_list[0]]
        phase = (-1) ** (channel.j_couple + min(basis.Jtot, channel.j_couple))
        signs = np.where(eigenvectors[-1] * phase < 0.0, -1.0, 1.0)
        eigenvectors *= signs

        Bmat[np.ix_(positions, positions)] = eigenvectors
        eigenvalues = np.maximum(eigenvalues, 0.0)
        L[positions] = np.sqrt(eigenvalues + 0.25) - 0.5

    return Bmat, L


def transform_logD_BF_to_SF(Ymat: ArrayLike, Bmat: ArrayLike) -> NDArray[np.float64] | NDArray[np.complex128]:
    """Transform one or more log-derivative matrices from BF to SF representation."""
    Ymat_array = np.asarray(Ymat)
    Bmat_array = np.asarray(Bmat, dtype=np.float64)
    if Bmat_array.ndim != 2 or Bmat_array.shape[0] != Bmat_array.shape[1]:
        raise ValueError(f"Bmat must be square, but got shape={Bmat_array.shape}")
    if Ymat_array.ndim < 2 or Ymat_array.shape[-2:] != Bmat_array.shape:
        raise ValueError(f"Ymat must end with matrix shape {Bmat_array.shape}, but got shape={Ymat_array.shape}")
    return np.einsum("ia,...ij,jb->...ab", Bmat_array, Ymat_array, Bmat_array, optimize=True)


def get_Bmat_spin_BF_to_SF(
    basis: SpinChannelBasis,
    channel_indices: Sequence[int] | None = None,
    *,
    coriolis: bool = True,
    require_complete_ladders: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Diagonalize unified spin BF centrifugal ladders into asymptotic orbital L."""
    indices = validate_channel_indices(basis, channel_indices)
    if not indices:
        raise ValueError("At least one spin channel is required for the BF-to-SF transformation")

    groups: dict[tuple[int, int, int, int, int], list[int]] = {}
    for local, global_index in enumerate(indices):
        groups.setdefault(basis[global_index].ladder, []).append(local)

    Umat = get_Umat_spin_BF(basis, indices, coriolis=coriolis)
    Bmat = np.zeros_like(Umat)
    ell = np.empty(len(indices), dtype=np.float64)

    for key, positions in groups.items():
        block_X, _, block_Y, _, two_fXY = key
        retained_K = tuple(basis[indices[pos]].two_K for pos in positions)
        epsilon = basis.monomer_X.blocks[block_X].parity * basis.monomer_Y.blocks[block_Y].parity
        phase = basis.system_parity * epsilon * (-1) ** ((two_fXY - basis.two_J) // 2)
        expected_K = tuple(k for k in range(basis.two_J % 2, min(basis.two_J, two_fXY) + 1, 2) if k != 0 or phase == 1)
        is_complete = coriolis and sorted(retained_K) == list(expected_K)
        if require_complete_ladders and not is_complete:
            raise ValueError(f"Exact BF-to-SF transformation requires complete K ladders; ladder {key} retains {retained_K}, expected {expected_K}")

        eigenvalues, eigenvectors = np.linalg.eigh(Umat[np.ix_(positions, positions)])
        if np.min(eigenvalues) < -1.0e-10:
            raise ValueError(f"Spin centrifugal matrix has a negative eigenvalue {np.min(eigenvalues)}")
        highest_K = int(np.argmax(retained_K))
        eigenvectors *= np.where(eigenvectors[highest_K] < 0.0, -1.0, 1.0)
        Bmat[np.ix_(positions, positions)] = eigenvectors
        if is_complete:
            allowed_ell = np.asarray(
                [L for L in range(abs(basis.two_J - two_fXY) // 2, (basis.two_J + two_fXY) // 2 + 1) if epsilon * (-1) ** L == basis.system_parity],
                dtype=np.float64,
            )
            expected = allowed_ell * (allowed_ell + 1.0)
            tolerance = 128 * np.finfo(np.float64).eps * max(1.0, float(expected[-1]))
            if not np.allclose(eigenvalues, expected, rtol=0.0, atol=tolerance):
                raise ValueError("Spin centrifugal spectrum does not match the exact SF orbital channels")
            ell[positions] = allowed_ell
        else:
            ell[positions] = np.sqrt(np.maximum(eigenvalues, 0.0) + 0.25) - 0.5

    return Bmat, ell
