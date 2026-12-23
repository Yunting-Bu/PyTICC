from typing import cast

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.channel import ChannelBasis
from pyticc.basis.delves import DelvesBasis
from pyticc.basis.kblock import KBlock
from pyticc.energy import EnergyInput, get_Etot
from pyticc.match.asymptotic import get_Bmat_BF_to_SF, get_Bmat_spin_BF_to_SF
from pyticc.match.delves import build_delves_asymptotic_basis, transform_logD_to_delves_channels
from pyticc.match.delves_bessel import get_delves_Smat
from pyticc.match.smatrix import get_Smat
from pyticc.pes.total import TotalPES
from pyticc.propagation.delves import DelvesPropagationResult
from pyticc.result import FieldFreeBasis, KBlockResult, LogDArray, ReactiveScatteringResult, ScatteringResult
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.spin.magnetic_channel import SpinMagneticChannelBasis
from pyticc.system import Approx


def finalize_scattering(
    basis: ChannelBasis | SpinChannelBasis | FSElectricChannelBasis | SpinMagneticChannelBasis,
    Y_propagated: LogDArray,
    Etot: EnergyInput,
    reduced_mass: float,
    Rmatch: float,
) -> ScatteringResult:
    """Transform, asymptotically match, and package one exact result."""
    energies = get_Etot(Etot)
    Y_array = cast(LogDArray, np.asarray(Y_propagated))
    if isinstance(basis, FSElectricChannelBasis | SpinMagneticChannelBasis):
        asymptotic_transform = np.eye(basis.n_channel, dtype=np.float64)
        L = np.asarray([channel.l for channel in basis], dtype=np.float64)
        transform = None
    elif isinstance(basis, SpinChannelBasis):
        asymptotic_transform, L = get_Bmat_spin_BF_to_SF(basis)
        transform = asymptotic_transform
    else:
        asymptotic_transform, L = get_Bmat_BF_to_SF(basis)
        transform = asymptotic_transform
    Smat = get_Smat(Y_array, Rmatch, energies, reduced_mass, basis.E_int, L, transform=transform)
    return ScatteringResult(
        basis=basis,
        Etot=energies,
        Y_propagated=Y_array,
        asymptotic_transform=asymptotic_transform,
        L=L,
        Smat=Smat,
        reduced_mass=float(reduced_mass),
    )


def finalize_reactive_scattering(
    basis: DelvesBasis,
    total_potential: TotalPES,
    propagation: DelvesPropagationResult,
    Etot: EnergyInput,
    *,
    energy_zero: float = 0.0,
) -> ReactiveScatteringResult:
    """Transform, asymptotically match, and package one Delves reactive result."""
    energies = get_Etot(Etot)
    channels = build_delves_asymptotic_basis(basis, total_potential, propagation.rho_final)
    Y_asymptotic = transform_logD_to_delves_channels(
        basis,
        propagation.surface_rho,
        propagation.surface_coefficients,
        propagation.Y_final,
        channels,
        reference_coefficients=propagation.surface_reference_coefficients,
    )
    Smat = get_delves_Smat(Y_asymptotic, energies, basis, channels)
    return ReactiveScatteringResult(
        basis=channels,
        Etot=energies,
        Y_propagated=np.asarray(propagation.Y_final),
        Y_asymptotic=Y_asymptotic,
        Smat=Smat,
        rho_final=propagation.rho_final,
        surface_rho=propagation.surface_rho,
        radial_points=propagation.radial_points,
        energy_zero=float(energy_zero),
        Jtot=int(basis.Jtot),
        system_parity=int(basis.system_parity),
        exchange_parity=int(basis.exchange_parity),
        mass=(float(basis.mass[0]), float(basis.mass[1]), float(basis.mass[2])),
    )


def finalize_K_block(
    basis: FieldFreeBasis,
    block: KBlock,
    Y_BF: LogDArray,
    Etot: EnergyInput,
    reduced_mass: float,
    Rmatch: float,
    *,
    approx: Approx = Approx.NNCC,
) -> KBlockResult:
    """Transform, asymptotically match, and package one CS or NNCC K block."""
    energies = get_Etot(Etot)
    indices = np.asarray(block.channel_indices, dtype=np.int64)
    E_int = basis.E_int[indices]
    if isinstance(basis, SpinChannelBasis):
        Bmat, L = get_Bmat_spin_BF_to_SF(basis, block.channel_indices, coriolis=approx is not Approx.CS)
    else:
        Bmat, L = get_Bmat_BF_to_SF(basis, block.channel_indices)
    Y_BF_array = cast(LogDArray, np.asarray(Y_BF))
    Smat_asymptotic = get_Smat(Y_BF_array, Rmatch, energies, reduced_mass, E_int, L, transform=Bmat)

    global_open_indices: list[NDArray[np.int64]] = []
    for energy in energies:
        local_open = np.asarray(np.flatnonzero(E_int < energy), dtype=np.int64)
        global_open_indices.append(indices[local_open])

    return KBlockResult(
        block=block,
        open_channel_indices=tuple(global_open_indices),
        Y_BF=Y_BF_array,
        Bmat=Bmat,
        L=L,
        Smat_asymptotic=Smat_asymptotic,
    )
