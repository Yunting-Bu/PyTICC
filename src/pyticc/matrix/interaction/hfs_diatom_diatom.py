"""Ordinary scalar and electronic PES matrices in two-diatom hyperfine channels."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import jax
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.hyperfine_structure.diatom_diatom import HFSDiatomDiatomBasis
from pyticc.matrix.centrifugal import _hfs_channel_indices
from pyticc.matrix.interaction import fs_diatom_diatom as scalar
from pyticc.matrix.interaction import fs_diatom_diatom_spin as electronic
from pyticc.matrix.interaction.hfs_angular import _primitive_amplitudes
from pyticc.pes.spin_resolved_diatom_diatom import OrbitalState, allowed_total_spins, orbital_product_states


@dataclass(frozen=True)
class HFSDiatomDiatomVBasis:
    """Reusable ordinary-PES contraction in a normalized HFS channel basis.

    Members:
        channels: HFSDiatomDiatomBasis - physical HFS channel labels and order
        backend: scalar or electronic packed basis - weighted dimensionless
            amplitudes/kernels; trailing amplitude labels resolve orthogonal
            total-I nuclear states. The PES acts as nuclear identity.
    """

    channels: HFSDiatomDiatomBasis
    backend: scalar.FSDiatomDiatomVBasis | electronic.SpinResolvedFSDiatomDiatomVBasis

    @property
    def n_channel(self) -> int:
        """Return the number of HFS channels."""
        return self.channels.n_channel

    @property
    def grid_shape(self) -> tuple[int, int, int, int, int]:
        """Return grid sizes ordered (r_X,r_Y,theta_X,theta_Y,phi)."""
        return self.backend.grid_shape


@dataclass(frozen=True)
class HFSDiatomDiatomVBasisDevice:
    """Device handle for ordinary-PES contractions in HFS channels.

    Members:
        backend: scalar or electronic device basis - reusable device data;
            prepared and used with the corresponding host VBasis
    """

    backend: scalar.FSDiatomDiatomVBasisDevice | electronic.SpinResolvedFSDiatomDiatomVBasisDevice


def prepare(
    basis: HFSDiatomDiatomBasis,
    theta_X: NDArray[np.float64],
    theta_weights_X: NDArray[np.float64],
    theta_Y: NDArray[np.float64],
    theta_weights_Y: NDArray[np.float64],
    phi: NDArray[np.float64],
    phi_weights: NDArray[np.float64],
    *,
    two_total_spins: Sequence[int] | None = None,
    orbital_states: Sequence[OrbitalState] | None = None,
) -> HFSDiatomDiatomVBasis:
    r"""Prepare the complete ordinary interaction without nuclear-changing couplings.

    Formula:
        V_el(q)=sum_S P_S tensor W^S(q), V=V_el tensor 1_nuclear,
        V[c,d](R)=delta(K_c,K_d)/(2pi) sum_(g,e',e,n,S)
          [F[c,d,e',e,n,S,g] W^S_(alpha',alpha)(R,g)
           +conj(F[c,d,e',e,n,S,g]) W^S_(bar(alpha'),bar(alpha))(R,g)],
        F=conj(A[c,e',n,g]) Q^S_(Sigma',Sigma)(g) A[d,e,n,g].

        c,d label normalized HFS channels (v_X,f_X,tau_X,epsilon_X;
        v_Y,f_Y,tau_Y,epsilon_Y;f12,K;J,P). e=(Lambda_X,Sigma_X,Lambda_Y,
        Sigma_Y), alpha=(Lambda_X,Lambda_Y), and bar reverses both Lambdas.
        n=(I_X,M_X,I_Y,M_Y) is summed with identical bra/ket values. A is
        formed from complete monomer primitive eigenvectors and the analytic
        9j/CG recoupling in hfs_angular. Q^S is the electronic spin projector
        in molecular-axis spin bases. All angular momenta are in hbar units.
        No nuclear projections become new propagation-channel labels.

        g orders (r_X,r_Y,theta_X,theta_Y,phi). A contains Gaussian angular
        weights, normalized Wigner d functions and discrete PODVR vibration.
        The torsion uses [0,pi]; the second term folds the reflected geometry.
        The internal FS gauge is X:(phi,theta_X,0), Y:(0,theta_Y,0), z||R.
        No additional parity or exchange factors are applied: these are
        already in the monomer eigenvectors and channel selection/expansion.

        Omitting both electronic metadata arguments selects scalar V(q),
        the identity in orbital and electronic-spin spaces. Then this reduces
        to delta(K_c,K_d) sum_(g,e,n) V Re[conj(A_c) A_d]/pi.
        Nuclear-spin mixing in the monomer eigenvectors is retained; only
        the interaction itself is nuclear identity. DD and FC are absent.

    Inputs:
        basis: HFSDiatomDiatomBasis - fixed-(J,P) HFS channels
        theta_X, theta_Y: arrays - polar nodes in radians on [0,pi]
        theta_weights_X, theta_weights_Y: arrays - positive weights over cos(theta)
        phi, phi_weights: arrays - torsional nodes on [0,pi] and positive weights
        two_total_spins: sequence or None - complete twice-electronic-spin
            surface labels; must accompany orbital_states
        orbital_states: sequence or None - complete signed-Lambda product
            states in the same order as both orbital PES matrix axes

    Returns:
        prepared: HFSDiatomDiatomVBasis - reusable PES-independent kernel
    """
    _hfs_channel_indices(basis, None)
    if (two_total_spins is None) != (orbital_states is None):
        raise ValueError("two_total_spins and orbital_states must be provided together")
    quadrature = tuple(np.asarray(values, dtype=np.float64) for values in (theta_X, theta_weights_X, theta_Y, theta_weights_Y, phi, phi_weights))
    for nodes, weights in zip(quadrature[::2], quadrature[1::2], strict=True):
        if nodes.ndim != 1 or weights.shape != nodes.shape or nodes.size == 0:
            raise ValueError("Angular nodes and weights must be nonempty one-dimensional arrays of equal length")
        if not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
            raise ValueError("Angular quadrature must be finite with strictly positive weights")
        if np.any(nodes < 0) or np.any(nodes > np.pi):
            raise ValueError("HFS angular nodes must lie on [0,pi]")
    fs_X, fs_Y = basis.monomer_X.fine_structure, basis.monomer_Y.fine_structure
    if two_total_spins is not None:
        spins, orbitals = tuple(two_total_spins), tuple(orbital_states)
        if any(isinstance(spin, bool) or not isinstance(spin, Integral) for spin in spins):
            raise ValueError("two_total_spins must contain doubled integer angular momenta")
        expected_spins = allowed_total_spins(fs_X.two_S, fs_Y.two_S)
        expected_orbitals = orbital_product_states(fs_X.two_lambda_abs, fs_Y.two_lambda_abs)
        if len(spins) != len(expected_spins) or set(spins) != set(expected_spins):
            raise ValueError("HFS PES requires all allowed total electronic spin surfaces exactly once")
        if len(orbitals) != len(expected_orbitals) or set(orbitals) != set(expected_orbitals):
            raise ValueError("HFS PES requires the complete signed-Lambda orbital product space exactly once")
    grid_shape, amplitudes = _primitive_amplitudes(basis, quadrature)
    two_K = np.asarray([channel.two_K for channel in basis], dtype=np.int64)
    if two_total_spins is None:
        backend = scalar._prepare_amplitudes(basis.n_channel, grid_shape, amplitudes, two_K)
    else:
        backend = electronic._prepare_amplitudes(
            basis.n_channel,
            grid_shape,
            amplitudes,
            two_K,
            fs_X.two_S,
            fs_Y.two_S,
            spins,
            orbitals,
            quadrature[0],
            quadrature[2],
            quadrature[4],
        )
    return HFSDiatomDiatomVBasis(basis, backend)


def _potential(prepared: HFSDiatomDiatomVBasis, potential) -> NDArray:
    values = np.asarray(potential)
    if not np.all(np.isfinite(values)):
        raise ValueError("HFS PES grid must contain finite values")
    if isinstance(prepared.backend, scalar.FSDiatomDiatomVBasis):
        if np.iscomplexobj(values) and np.any(values.imag != 0):
            raise ValueError("Scalar HFS PES grid must be real")
        return np.asarray(values.real, dtype=np.float64)
    if values.ndim < 3 or values.shape[-3:] != prepared.backend.electronic_shape:
        raise ValueError("HFS electronic PES grid has incompatible spin/orbital axes")
    if not np.allclose(values, values.conj().swapaxes(-1, -2), rtol=0, atol=1e-12):
        raise ValueError("Every HFS electronic PES orbital matrix must be Hermitian")
    return values


def contract(
    prepared: HFSDiatomDiatomVBasis,
    potential: NDArray[np.float64] | NDArray[np.complex128],
    channel_indices: Sequence[int] | None = None,
) -> NDArray[np.float64] | NDArray[np.complex128]:
    r"""Contract a scalar or electronic ordinary PES into HFS channel matrices.

    Formula:
        V_cd=delta(K_c,K_d)/(2pi) sum_(g,e',e,n,S)
          [F_cd W^S_(alpha',alpha)+conj(F_cd) W^S_(bar(alpha'),bar(alpha))],
        F_cd=conj(A[c,e',n,g]) Q^S_(Sigma',Sigma)(g) A[d,e,n,g].
        A contains normalized rotor/vibration functions and grid weights;
        Q is the dimensionless electronic spin projector. e=(Lambda_X,
        Sigma_X,Lambda_Y,Sigma_Y), alpha=(Lambda_X,Lambda_Y), bar flips both
        Lambdas, and n=(I_X,M_X,I_Y,M_Y) is identical in bra and ket. Angular
        momenta are in hbar units. W and V are in Hartree. Scalar V reduces
        to delta(K_c,K_d) sum_(g,e,n) V_g Re[conj(A_c) A_d]/pi.

    Inputs:
        prepared: HFSDiatomDiatomVBasis - reusable weighted kernel
        potential: array - grid_shape, or grid_shape+(n_spin,n_orb,n_orb),
            optionally preceded by n_R; values in Hartree
        channel_indices: sequence or None - distinct nonnegative channel positions

    Returns:
        matrix: array - (n_selected,n_selected) or (n_R,n_selected,n_selected),
            bra row and ket column in selected order, Hartree
    """
    indices = _hfs_channel_indices(prepared.channels, channel_indices)
    values = _potential(prepared, potential)
    if isinstance(prepared.backend, scalar.FSDiatomDiatomVBasis):
        return scalar.contract(prepared.backend, values, indices)
    return electronic.contract(prepared.backend, values, indices)


def device_basis(prepared: HFSDiatomDiatomVBasis, device: JaxDevice) -> HFSDiatomDiatomVBasisDevice:
    """Prepare the reusable contraction data for a JAX device.

    Inputs:
        prepared: HFSDiatomDiatomVBasis - host interaction kernel
        device: JaxDevice - destination CPU or GPU device

    Returns:
        handle: HFSDiatomDiatomVBasisDevice - corresponding contraction handle
    """
    if isinstance(prepared.backend, scalar.FSDiatomDiatomVBasis):
        return HFSDiatomDiatomVBasisDevice(scalar.device_basis(prepared.backend, device))
    return HFSDiatomDiatomVBasisDevice(electronic.device_basis(prepared.backend, device))


def contract_device(
    prepared: HFSDiatomDiatomVBasis,
    handle: HFSDiatomDiatomVBasisDevice,
    potential: NDArray[np.float64] | NDArray[np.complex128] | jax.Array,
    device: JaxDevice,
    channel_indices: Sequence[int] | None = None,
) -> jax.Array:
    r"""Evaluate the same nuclear-identity interaction on a JAX CPU or GPU device.

    Formula:
        V_cd=delta(K_c,K_d)/(2pi) sum_(g,e',e,n,S)
          [F_cd W^S_(alpha',alpha)+conj(F_cd) W^S_(bar(alpha'),bar(alpha))],
        F_cd=conj(A[c,e',n,g]) Q^S_(Sigma',Sigma)(g) A[d,e,n,g].
        e contains signed orbital/spin labels, alpha the orbital labels,
        bar reverses both Lambdas, and n=(I_X,M_X,I_Y,M_Y) matches exactly.
        A is weighted and normalized, Q dimensionless, angular momenta are
        in hbar units, and W,V are Hartree. Scalar PES uses orbital/spin
        identity, giving sum_(g,e,n) V_g Re[conj(A_c) A_d]/pi at fixed K.

    Inputs:
        prepared: HFSDiatomDiatomVBasis - host interaction kernel
        handle: HFSDiatomDiatomVBasisDevice - corresponding reusable device data
        potential: array - scalar/electronic grid with optional leading R axis, Hartree
        device: JaxDevice - computation device
        channel_indices: sequence or None - distinct nonnegative channel positions

    Returns:
        matrix: jax.Array - selected channel matrix or radial batch, Hartree
    """
    indices = _hfs_channel_indices(prepared.channels, channel_indices)
    values = _potential(prepared, potential)
    if isinstance(prepared.backend, scalar.FSDiatomDiatomVBasis):
        if not isinstance(handle.backend, scalar.FSDiatomDiatomVBasisDevice):
            raise TypeError("HFS device handle does not match the scalar interaction kernel")
        return scalar.contract_device(prepared.backend, handle.backend, values, device, indices)
    if not isinstance(handle.backend, electronic.SpinResolvedFSDiatomDiatomVBasisDevice):
        raise TypeError("HFS device handle does not match the electronic interaction kernel")
    return electronic.contract_device(prepared.backend, handle.backend, values, device, indices)
