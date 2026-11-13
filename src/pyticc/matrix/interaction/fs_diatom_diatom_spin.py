import os
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod, sqrt
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import clebsch_gordan_half, norm_reduced_wigner_d_half
from pyticc.fine_structure.diatom_diatom import FSDiatomDiatomBasis
from pyticc.matrix.interaction.fs_diatom_diatom import ElectronicKey, _packed_positions, _primitive_amplitudes
from pyticc.matrix.interaction.streamed_device import pair_contract
from pyticc.pes.spin_resolved_diatom_diatom import OrbitalState


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SpinResolvedFSDiatomDiatomVBasis:
    """Positive-K channel amplitudes and angular-only spin projectors."""

    n_channel: int
    grid_shape: tuple[int, int, int, int, int]
    two_total_spins: tuple[int, ...]
    orbital_states: tuple[OrbitalState, ...]
    pair_rows: NDArray[np.int64]
    pair_columns: NDArray[np.int64]
    amplitudes: list[dict[ElectronicKey, NDArray[np.complex128]]]
    projector_keys: NDArray[np.int64]
    projectors: NDArray[np.complex128]
    projector_lookup: dict[tuple[int, int, int, int, int], int]
    orbital_index: dict[tuple[int, int], int]
    two_K: NDArray[np.int64]
    dense_amplitudes: NDArray[np.complex128] | None = None
    term_bra: NDArray[np.int64] | None = None
    term_ket: NDArray[np.int64] | None = None
    term_electronic: NDArray[np.int64] | None = None
    term_mirror: NDArray[np.int64] | None = None
    term_projector: NDArray[np.complex128] | None = None

    @property
    def electronic_shape(self) -> tuple[int, int, int]:
        """Return ``(n_spin,n_orbital,n_orbital)``."""
        n_orbital = len(self.orbital_states)
        return len(self.two_total_spins), n_orbital, n_orbital

    @property
    def n_electronic(self) -> int:
        return prod(self.electronic_shape)


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SpinResolvedFSDiatomDiatomVBasisDevice:
    """Compatibility handle; factorized contraction stores no device kernel."""

    kernel: NDArray[np.complex128] | None
    resident_kernel: jax.Array | None = None


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _raw_wigner_d(
    two_S: int,
    two_mu: int,
    two_sigma: int,
    theta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the unnormalized Wigner ``d^S_(mu,sigma)``."""
    normalized = norm_reduced_wigner_d_half(two_S, two_mu, two_sigma, theta)
    return np.asarray(normalized, dtype=np.float64) / sqrt((two_S + 1.0) / 2.0)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _spin_projector_kernel(
    two_S_X: int,
    two_S_Y: int,
    two_total_spin: int,
    two_sigma_X_bra: int,
    two_sigma_Y_bra: int,
    two_sigma_X_ket: int,
    two_sigma_Y_ket: int,
    theta_X: NDArray[np.float64],
    theta_Y: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> NDArray[np.complex128]:
    r"""Return ``<Sigma'_X Sigma'_Y|P_S|Sigma_X Sigma_Y>`` on the angle grid.

    The BF spin basis is coupled along the intermolecular axis. Consistently
    with the rotor phase used by the scalar 5D kernel, molecule X has Euler
    angles ``(phi,theta_X,0)`` and molecule Y has ``(0,theta_Y,0)``.
    """
    result = np.zeros((theta_X.size, theta_Y.size, phi.size), dtype=np.complex128)
    mu_X_values = range(-two_S_X, two_S_X + 1, 2)
    mu_Y_values = range(-two_S_Y, two_S_Y + 1, 2)
    d_X_bra = {two_mu: _raw_wigner_d(two_S_X, two_mu, two_sigma_X_bra, theta_X) for two_mu in mu_X_values}
    d_X_ket = {two_mu: _raw_wigner_d(two_S_X, two_mu, two_sigma_X_ket, theta_X) for two_mu in mu_X_values}
    d_Y_bra = {two_mu: _raw_wigner_d(two_S_Y, two_mu, two_sigma_Y_bra, theta_Y) for two_mu in mu_Y_values}
    d_Y_ket = {two_mu: _raw_wigner_d(two_S_Y, two_mu, two_sigma_Y_ket, theta_Y) for two_mu in mu_Y_values}
    for two_mu_X_bra in mu_X_values:
        for two_mu_Y_bra in mu_Y_values:
            two_M_bra = two_mu_X_bra + two_mu_Y_bra
            coefficient_bra = clebsch_gordan_half(
                two_S_X,
                two_mu_X_bra,
                two_S_Y,
                two_mu_Y_bra,
                two_total_spin,
            )
            if coefficient_bra == 0.0:
                continue
            for two_mu_X_ket in mu_X_values:
                two_mu_Y_ket = two_M_bra - two_mu_X_ket
                if abs(two_mu_Y_ket) > two_S_Y or (two_S_Y - two_mu_Y_ket) % 2:
                    continue
                coefficient_ket = clebsch_gordan_half(
                    two_S_X,
                    two_mu_X_ket,
                    two_S_Y,
                    two_mu_Y_ket,
                    two_total_spin,
                )
                if coefficient_ket == 0.0:
                    continue
                phase = np.exp(0.5j * (two_mu_X_bra - two_mu_X_ket) * phi)
                result += (
                    coefficient_bra
                    * coefficient_ket
                    * d_X_bra[two_mu_X_bra][:, None, None]
                    * d_X_ket[two_mu_X_ket][:, None, None]
                    * d_Y_bra[two_mu_Y_bra][None, :, None]
                    * d_Y_ket[two_mu_Y_ket][None, :, None]
                    * phase[None, None, :]
                )
    return result


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _ladder_factor(two_S: int, two_mu: int, direction: int) -> float:
    """Return the spin raising/lowering factor for doubled quantum numbers."""
    S = two_S / 2.0
    mu = two_mu / 2.0
    return sqrt(S * (S + 1.0) - mu * (mu + direction))


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _spin_dipole_kernel(
    two_S_X: int,
    two_S_Y: int,
    two_sigma_X_bra: int,
    two_sigma_Y_bra: int,
    two_sigma_X_ket: int,
    two_sigma_Y_ket: int,
    theta_X: NDArray[np.float64],
    theta_Y: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> NDArray[np.complex128]:
    r"""Return the dimensionless direct spin-dipole kernel in the molecular frames.

    Formula:
        With the intermolecular axis as BF z,

        T_dd = -2 S_Xz S_Yz + (S_X+ S_Y- + S_X- S_Y+)/2.

        Molecular-frame spin functions are rotated to BF projections by
        ``|S Sigma> = sum_mu D^S_(mu,Sigma)(omega)|S mu>``. Molecule X uses
        ``omega_X=(phi,theta_X,0)`` and molecule Y uses
        ``omega_Y=(0,theta_Y,0)``. The returned array is
        ``<Sigma'_X Sigma'_Y|T_dd|Sigma_X Sigma_Y>``.

    Inputs:
        two_S_X: int - twice spin of monomer X
        two_S_Y: int - twice spin of monomer Y
        two_sigma_X_bra: int - twice molecular-frame bra projection on X
        two_sigma_Y_bra: int - twice molecular-frame bra projection on Y
        two_sigma_X_ket: int - twice molecular-frame ket projection on X
        two_sigma_Y_ket: int - twice molecular-frame ket projection on Y
        theta_X: NDArray[np.float64] - X polar angles in radians
        theta_Y: NDArray[np.float64] - Y polar angles in radians
        phi: NDArray[np.float64] - torsional angles in radians

    Returns:
        kernel: NDArray[np.complex128] - shape
            ``(n_theta_X,n_theta_Y,n_phi)``
    """
    result = np.zeros((theta_X.size, theta_Y.size, phi.size), dtype=np.complex128)
    mu_X_values = range(-two_S_X, two_S_X + 1, 2)
    mu_Y_values = range(-two_S_Y, two_S_Y + 1, 2)
    d_X_bra = {two_mu: _raw_wigner_d(two_S_X, two_mu, two_sigma_X_bra, theta_X) for two_mu in mu_X_values}
    d_X_ket = {two_mu: _raw_wigner_d(two_S_X, two_mu, two_sigma_X_ket, theta_X) for two_mu in mu_X_values}
    d_Y_bra = {two_mu: _raw_wigner_d(two_S_Y, two_mu, two_sigma_Y_bra, theta_Y) for two_mu in mu_Y_values}
    d_Y_ket = {two_mu: _raw_wigner_d(two_S_Y, two_mu, two_sigma_Y_ket, theta_Y) for two_mu in mu_Y_values}
    for two_mu_X_ket in mu_X_values:
        for two_mu_Y_ket in mu_Y_values:
            transitions = (
                (two_mu_X_ket, two_mu_Y_ket, -2.0 * (two_mu_X_ket / 2.0) * (two_mu_Y_ket / 2.0)),
                (
                    two_mu_X_ket + 2,
                    two_mu_Y_ket - 2,
                    0.5 * _ladder_factor(two_S_X, two_mu_X_ket, 1) * _ladder_factor(two_S_Y, two_mu_Y_ket, -1),
                ),
                (
                    two_mu_X_ket - 2,
                    two_mu_Y_ket + 2,
                    0.5 * _ladder_factor(two_S_X, two_mu_X_ket, -1) * _ladder_factor(two_S_Y, two_mu_Y_ket, 1),
                ),
            )
            for two_mu_X_bra, two_mu_Y_bra, coefficient in transitions:
                if coefficient == 0.0 or two_mu_X_bra not in d_X_bra or two_mu_Y_bra not in d_Y_bra:
                    continue
                phase = np.exp(0.5j * (two_mu_X_bra - two_mu_X_ket) * phi)
                result += (
                    coefficient
                    * d_X_bra[two_mu_X_bra][:, None, None]
                    * d_X_ket[two_mu_X_ket][:, None, None]
                    * d_Y_bra[two_mu_Y_bra][None, :, None]
                    * d_Y_ket[two_mu_Y_ket][None, :, None]
                    * phase[None, None, :]
                )
    return result


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def dd_ele_ele_matrix(
    basis: FSDiatomDiatomBasis,
    theta_X: NDArray[np.float64],
    theta_weights_X: NDArray[np.float64],
    theta_Y: NDArray[np.float64],
    theta_weights_Y: NDArray[np.float64],
    phi: NDArray[np.float64],
    phi_weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Build the dimensionless direct electron-spin dipole matrix.

    Formula:
        For channel amplitudes ``A_(eta,e)(g)`` used by the orbital PES kernel,

        M_dd(eta',eta) = delta_(K'K)/pi sum_g sum_(Lambda_X,Lambda_Y)
          Re[A*_(eta',e')(g) T_dd(Sigma',Sigma;g) A_(eta,e)(g)],

        where the signed orbital projections are conserved and ``T_dd`` is
        defined by :func:`_spin_dipole_kernel`. The physical interaction added
        by the scattering Hamiltonian is ``C_dd M_dd/R^3``.

    Inputs:
        basis: FSDiatomDiatomBasis - parity-adapted two-diatom channels
        theta_X: NDArray[np.float64] - X polar nodes in radians
        theta_weights_X: NDArray[np.float64] - weights over cos(theta_X)
        theta_Y: NDArray[np.float64] - Y polar nodes in radians
        theta_weights_Y: NDArray[np.float64] - weights over cos(theta_Y)
        phi: NDArray[np.float64] - torsional nodes on [0,pi]
        phi_weights: NDArray[np.float64] - torsional weights

    Returns:
        matrix: NDArray[np.float64] - real symmetric dimensionless matrix with
            shape ``(n_channel,n_channel)``
    """
    grid_shape, amplitudes = _primitive_amplitudes(
        basis,
        theta_X,
        theta_weights_X,
        theta_Y,
        theta_weights_Y,
        phi,
        phi_weights,
    )
    n_grid = prod(grid_shape)
    matrix = np.zeros((basis.n_channel, basis.n_channel), dtype=np.float64)
    kernel_cache: dict[tuple[int, int, int, int], NDArray[np.complex128]] = {}
    for row in range(basis.n_channel):
        for column in range(row + 1):
            if basis[row].two_K != basis[column].two_K:
                continue
            value = 0.0
            for bra_key, bra_amplitude in amplitudes[row].items():
                for ket_key, ket_amplitude in amplitudes[column].items():
                    if bra_key[0] != ket_key[0] or bra_key[2] != ket_key[2]:
                        continue
                    spin_key = (bra_key[1], bra_key[3], ket_key[1], ket_key[3])
                    if spin_key not in kernel_cache:
                        kernel_cache[spin_key] = np.broadcast_to(
                            _spin_dipole_kernel(
                                basis.monomer_X.two_S,
                                basis.monomer_Y.two_S,
                                *spin_key,
                                theta_X,
                                theta_Y,
                                phi,
                            )[None, None],
                            grid_shape,
                        ).reshape(n_grid)
                    value += float(np.sum(np.real(np.conjugate(bra_amplitude) * kernel_cache[spin_key] * ket_amplitude)))
            matrix[row, column] = value / np.pi
            matrix[column, row] = matrix[row, column]
    return matrix


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
magnetic_dipole_matrix = dd_ele_ele_matrix


def prepare(
    basis: FSDiatomDiatomBasis,
    two_total_spins: Sequence[int],
    orbital_states: Sequence[OrbitalState],
    theta_X: NDArray[np.float64],
    theta_weights_X: NDArray[np.float64],
    theta_Y: NDArray[np.float64],
    theta_weights_Y: NDArray[np.float64],
    phi: NDArray[np.float64],
    phi_weights: NDArray[np.float64],
) -> SpinResolvedFSDiatomDiatomVBasis:
    r"""Prepare the total-spin-resolved two-diatom interaction kernel.

    For primitive electronic labels
    ``e=(Lambda_X,Sigma_X,Lambda_Y,Sigma_Y)``, this evaluates

    ``G[g,S,alpha',alpha,eta',eta] = A*_(eta',e') Q^S_(Sigma',Sigma) A_(eta,e)/pi``

    subject to ``alpha'=(Lambda'_X,Lambda'_Y)`` and
    ``alpha=(Lambda_X,Lambda_Y)``. Contracting it with dense Hermitian orbital
    matrices ``W^(S)_(alpha',alpha)`` gives the channel interaction. Retaining
    the complex kernel is essential when ``W`` itself has imaginary couplings.

    Channel parity and nonnegative K have already been selected. The PES
    must obey the fixed-parity interface; no second helicity adaptation occurs.
    """
    grid_shape, amplitudes = _primitive_amplitudes(
        basis,
        theta_X,
        theta_weights_X,
        theta_Y,
        theta_weights_Y,
        phi,
        phi_weights,
    )

    return _prepare_amplitudes(
        basis.n_channel,
        grid_shape,
        amplitudes,
        np.asarray([c.two_K for c in basis], dtype=np.int64),
        basis.monomer_X.two_S,
        basis.monomer_Y.two_S,
        two_total_spins,
        orbital_states,
        theta_X,
        theta_Y,
        phi,
    )


def _prepare_amplitudes(
    n_channel: int,
    grid_shape: tuple[int, int, int, int, int],
    amplitudes: list[dict[ElectronicKey, NDArray[np.complex128]]],
    two_K: NDArray[np.int64],
    two_S_X: int,
    two_S_Y: int,
    two_total_spins: Sequence[int],
    orbital_states: Sequence[OrbitalState],
    theta_X: NDArray[np.float64],
    theta_Y: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> SpinResolvedFSDiatomDiatomVBasis:
    r"""Prepare electronic spin projectors and contractions for weighted amplitudes.

    Formula:
        Q^S_(Sigma',Sigma)(g)=<S_X Sigma_X',S_Y Sigma_Y'|P_S|
          S_X Sigma_X,S_Y Sigma_Y>, with molecular spins rotated to the
          common BF axis by raw unitary Wigner D matrices.
        Each contraction term is conj(A[c,e',n,g]) Q^S_(Sigma',Sigma)(g)
          A[d,e,n,g]. e contains four signed orbital/spin entries and n
          contains any trailing orthogonal spectator labels. Only equal n
          contributes. A is dimensionless and includes normalized rotor,
          vibrational, and quadrature factors; Q is dimensionless. The
          Hermitian energy contraction and 1/(2pi) reflection normalization
          are those of contract. No spectator statistical weight is added.

    Inputs:
        n_channel: int - orthonormal BF channel count
        grid_shape: tuple - (r_X,r_Y,theta_X,theta_Y,phi) sizes
        amplitudes: list[dict] - complex weighted amplitudes, with the first
            four key entries (2Lambda_X,2Sigma_X,2Lambda_Y,2Sigma_Y);
            optional trailing orthogonal spectator labels must match in V
        two_K: array - doubled total internal BF projections, (n_channel,)
        two_S_X, two_S_Y: int - twice electronic spin of each monomer
        two_total_spins: sequence - twice total electronic spin surface order
        orbital_states: sequence - signed orbital product basis order
        theta_X, theta_Y, phi: arrays - angular nodes in radians

    Returns:
        prepared: SpinResolvedFSDiatomDiatomVBasis - reusable electronic kernel
    """
    theta_X = np.asarray(theta_X, dtype=np.float64)
    theta_Y = np.asarray(theta_Y, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    spins = tuple(int(value) for value in two_total_spins)
    orbitals = tuple(orbital_states)
    if not spins or len(set(spins)) != len(spins):
        raise ValueError("two_total_spins must contain unique values")
    if not orbitals or len(set(orbitals)) != len(orbitals):
        raise ValueError("orbital_states must contain unique values")

    pair_rows, pair_columns = np.tril_indices(n_channel)
    orbital_index = {(state.two_lambda_X, state.two_lambda_Y): index for index, state in enumerate(orbitals)}
    projector_keys: list[tuple[int, int, int, int, int]] = []
    projector_values: list[NDArray[np.complex128]] = []
    projector_lookup: dict[tuple[int, int, int, int, int], int] = {}
    for two_total_spin in spins:
        for s_xb in range(-two_S_X, two_S_X + 1, 2):
            for s_yb in range(-two_S_Y, two_S_Y + 1, 2):
                for s_xk in range(-two_S_X, two_S_X + 1, 2):
                    for s_yk in range(-two_S_Y, two_S_Y + 1, 2):
                        key = (two_total_spin, s_xb, s_yb, s_xk, s_yk)
                        projector_lookup[key] = len(projector_keys)
                        projector_keys.append(key)
                        projector = _spin_projector_kernel(two_S_X, two_S_Y, *key, theta_X, theta_Y, phi)
                        projector_values.append(projector.reshape(-1))
    projectors_flat = np.asarray(projector_values)
    n_grid = prod(grid_shape)
    keys = sorted({key for channel_amps in amplitudes for key in channel_amps})
    key_index = {key: position for position, key in enumerate(keys)}
    dense = np.zeros((n_channel, len(keys), n_grid), dtype=np.complex128)
    for channel_index, channel_amps in enumerate(amplitudes):
        for key, value in channel_amps.items():
            dense[channel_index, key_index[key]] = value
    key_orb = np.asarray([orbital_index[(key[0], key[2])] for key in keys], dtype=np.int64)
    key_mirror = np.asarray([orbital_index[(-key[0], -key[2])] for key in keys], dtype=np.int64)
    term_bra: list[int] = []
    term_ket: list[int] = []
    term_electronic: list[int] = []
    term_mirror_index: list[int] = []
    term_projector: list[NDArray[np.complex128]] = []
    for spin_index, spin in enumerate(spins):
        for bra_index, bra_key in enumerate(keys):
            for ket_index, ket_key in enumerate(keys):
                if bra_key[4:] != ket_key[4:]:
                    continue
                lookup = (spin, bra_key[1], bra_key[3], ket_key[1], ket_key[3])
                if lookup not in projector_lookup:
                    continue
                term_bra.append(bra_index)
                term_ket.append(ket_index)
                term_electronic.append(spin_index * len(orbitals) ** 2 + key_orb[bra_index] * len(orbitals) + key_orb[ket_index])
                term_mirror_index.append(spin_index * len(orbitals) ** 2 + key_mirror[bra_index] * len(orbitals) + key_mirror[ket_index])
                flat = projectors_flat[projector_lookup[lookup]]
                term_projector.append(np.broadcast_to(flat.reshape(grid_shape[2:])[None, None], grid_shape).reshape(n_grid))
    return SpinResolvedFSDiatomDiatomVBasis(
        n_channel=n_channel,
        grid_shape=grid_shape,
        two_total_spins=spins,
        orbital_states=orbitals,
        pair_rows=np.asarray(pair_rows, dtype=np.int64),
        pair_columns=np.asarray(pair_columns, dtype=np.int64),
        amplitudes=amplitudes,
        projector_keys=np.asarray(projector_keys, dtype=np.int64),
        projectors=np.ascontiguousarray(np.asarray(projector_values)),
        projector_lookup=projector_lookup,
        orbital_index=orbital_index,
        two_K=two_K,
        dense_amplitudes=dense,
        term_bra=np.asarray(term_bra, dtype=np.int64),
        term_ket=np.asarray(term_ket, dtype=np.int64),
        term_electronic=np.asarray(term_electronic, dtype=np.int64),
        term_mirror=np.asarray(term_mirror_index, dtype=np.int64),
        term_projector=np.ascontiguousarray(np.asarray(term_projector)),
    )


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _potential_batches(
    V_basis: SpinResolvedFSDiatomDiatomVBasis,
    potential: NDArray[np.float64] | NDArray[np.complex128] | jax.Array,
) -> tuple[NDArray[np.float64] | NDArray[np.complex128] | jax.Array, bool]:
    """Validate and flatten spin/orbital PES grids."""
    values = potential if isinstance(potential, jax.Array) else np.asarray(potential)
    expected = (*V_basis.grid_shape, *V_basis.electronic_shape)
    n_grid = prod(V_basis.grid_shape)
    n_electronic = prod(V_basis.electronic_shape)
    if values.shape == expected:
        return cast(NDArray[np.float64] | NDArray[np.complex128] | jax.Array, values.reshape(1, n_grid, n_electronic)), False
    if values.ndim == len(expected) + 1 and values.shape[1:] == expected:
        return cast(
            NDArray[np.float64] | NDArray[np.complex128] | jax.Array,
            values.reshape(values.shape[0], n_grid, n_electronic),
        ), True
    if values.ndim == 3 and values.shape[1:] == (n_grid, n_electronic):
        return cast(NDArray[np.float64] | NDArray[np.complex128] | jax.Array, values), True
    message = f"Spin-resolved FS diatom-diatom PES grid has shape {values.shape}, expected {expected} with optional leading R axis"
    logger.error(message)
    raise ValueError(message)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def contract(
    V_basis: SpinResolvedFSDiatomDiatomVBasis,
    potential: NDArray[np.float64] | NDArray[np.complex128],
    channel_indices: Sequence[int] | None = None,
) -> NDArray[np.complex128]:
    r"""Contract positive-K amplitudes without materializing a pair kernel.

    Formula:
        F[c,d,S,a,b,g] = conj(A[c,a,g]) Q[S,a,b,g] A[d,b,g].
        V[c,d](R) = delta(K_c,K_d)/(2 pi) sum_(g,S,a,b)
            (F W[S,orb(a),orb(b),R,g]
             + conj(F) W[S,bar(orb(a)),bar(orb(b)),R,g]).
        The half-range torsional grid folds reflected geometries: bar reverses
        both signed orbital Lambdas. This is electronic-frame reflection,
        not a second helicity channel. Complex W is never replaced by Re(W).
        A includes quadrature weights; Q is dimensionless and W is in Hartree.
        Total-parity channel selection is performed by the channel builder.
        For fixed bra/ket and grid slice, sum all amplitude terms into the
        electronic-axis kernel before contracting any radial batch:

        G[g,e] = sum_t [delta_(e,e_t) F_t[g]
                       +delta_(e,mirror_t) conj(F_t[g])]/2,
        V[c,d](R) = sum_(g,e) W[R,g,e] G[g,e]/pi.

        t runs over signed electronic bra/ket keys with identical nuclear
        spectator suffix, and e flattens (S,orbital_bra,orbital_ket). This is
        a reassociation of finite sums; no small coefficient is dropped.

    Inputs:
        V_basis: SpinResolvedFSDiatomDiatomVBasis - factorized host basis
        potential: array - PES grid with optional leading radial batch
        channel_indices: sequence or None - requested channel ordering

    Returns:
        matrix: complex array - Hartree, shape (n_R,n_selected,n_selected)
            or (n_selected,n_selected) for a scalar radial point

    PYTICC_KERNEL_BUDGET_MB bounds contraction scratch, excluding the caller's
    PES, stored amplitudes, and required output. R and g use bounded slices.
    """
    batches, batched = _potential_batches(V_basis, potential)
    host = np.asarray(batches)
    n_batch, n_grid, _ = host.shape
    indices = tuple(range(V_basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    _packed_positions(V_basis.n_channel, indices)
    budget = float(os.environ.get("PYTICC_KERNEL_BUDGET_MB", "64"))
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("PYTICC_KERNEL_BUDGET_MB must be finite and positive")
    radial_chunk = min(32, max(1, n_batch))
    n_electronic = host.shape[-1]
    grid_chunk = max(1, min(n_grid, int(budget * 1024**2 // (32 * n_electronic + 128))))
    n_angle = prod(V_basis.grid_shape[2:])
    n_orb = len(V_basis.orbital_states)
    matrix = np.zeros((n_batch, len(indices), len(indices)), dtype=np.complex128)
    for row, bra in enumerate(indices):
        for column in range(row + 1):
            ket = indices[column]
            if V_basis.two_K[bra] != V_basis.two_K[ket]:
                continue
            value = np.zeros(n_batch, dtype=np.complex128)
            for first in range(0, n_grid, grid_chunk):
                last = min(first + grid_chunk, n_grid)
                angular = np.arange(first, last) % n_angle
                kernel = np.zeros((last - first, n_electronic), dtype=np.complex128)
                for bra_key, bra_amp in V_basis.amplitudes[bra].items():
                    orb_bra = V_basis.orbital_index[(bra_key[0], bra_key[2])]
                    for ket_key, ket_amp in V_basis.amplitudes[ket].items():
                        if bra_key[4:] != ket_key[4:]:
                            continue
                        orb_ket = V_basis.orbital_index[(ket_key[0], ket_key[2])]
                        mirror_bra = V_basis.orbital_index[(-bra_key[0], -bra_key[2])]
                        mirror_ket = V_basis.orbital_index[(-ket_key[0], -ket_key[2])]
                        amplitude = np.conjugate(bra_amp[first:last]) * ket_amp[first:last]
                        for spin_index, spin in enumerate(V_basis.two_total_spins):
                            key = (spin, bra_key[1], bra_key[3], ket_key[1], ket_key[3])
                            projector = V_basis.projectors[V_basis.projector_lookup[key]]
                            factor = 0.5 * amplitude * projector[angular]
                            electronic = spin_index * n_orb**2 + orb_bra * n_orb + orb_ket
                            mirror = spin_index * n_orb**2 + mirror_bra * n_orb + mirror_ket
                            kernel[:, electronic] += factor
                            kernel[:, mirror] += factor.conj()
                for radial in range(0, n_batch, radial_chunk):
                    stop = min(radial + radial_chunk, n_batch)
                    value[radial:stop] += np.einsum("rge,ge->r", host[radial:stop, first:last], kernel, optimize=False)
            value /= np.pi
            if row == column:
                value = value.real
            matrix[:, row, column] = value
            matrix[:, column, row] = np.conjugate(value)
    return matrix if batched else matrix[0]


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def device_basis(V_basis: SpinResolvedFSDiatomDiatomVBasis, device: JaxDevice) -> SpinResolvedFSDiatomDiatomVBasisDevice:
    """Amplitude path keeps no device-resident kernel."""
    return SpinResolvedFSDiatomDiatomVBasisDevice(kernel=None)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _factorized_terms(V_basis: SpinResolvedFSDiatomDiatomVBasis) -> tuple:
    """Return dense amplitudes and fused (bra,ket,electronic,mirror,projector) terms.

    Uses the tensors prepared by :func:`prepare`; rebuilds them for bases
    constructed directly from the amplitude dictionaries (e.g. unit tests).
    """
    if V_basis.dense_amplitudes is not None:
        return (
            V_basis.dense_amplitudes,
            V_basis.term_bra,
            V_basis.term_ket,
            V_basis.term_electronic,
            V_basis.term_mirror,
            V_basis.term_projector,
        )
    amplitudes = V_basis.amplitudes
    grid_shape = V_basis.grid_shape
    n_grid = prod(grid_shape)
    keys = sorted({key for channel_amps in amplitudes for key in channel_amps})
    key_index = {key: position for position, key in enumerate(keys)}
    dense = np.zeros((V_basis.n_channel, len(keys), n_grid), dtype=np.complex128)
    for channel_index, channel_amps in enumerate(amplitudes):
        for key, value in channel_amps.items():
            dense[channel_index, key_index[key]] = value
    key_orbital = np.asarray([V_basis.orbital_index[(key[0], key[2])] for key in keys], dtype=np.int64)
    key_mirror = np.asarray([V_basis.orbital_index[(-key[0], -key[2])] for key in keys], dtype=np.int64)
    n_orbital = len(V_basis.orbital_states)
    term_bra: list[int] = []
    term_ket: list[int] = []
    term_electronic: list[int] = []
    term_mirror: list[int] = []
    term_projector: list[NDArray[np.complex128]] = []
    for spin_index, spin in enumerate(V_basis.two_total_spins):
        for bra_index, bra_key in enumerate(keys):
            for ket_index, ket_key in enumerate(keys):
                if bra_key[4:] != ket_key[4:]:
                    continue
                lookup = (spin, bra_key[1], bra_key[3], ket_key[1], ket_key[3])
                if lookup not in V_basis.projector_lookup:
                    continue
                term_bra.append(bra_index)
                term_ket.append(ket_index)
                term_electronic.append(spin_index * n_orbital**2 + key_orbital[bra_index] * n_orbital + key_orbital[ket_index])
                term_mirror.append(spin_index * n_orbital**2 + key_mirror[bra_index] * n_orbital + key_mirror[ket_index])
                flat = V_basis.projectors[V_basis.projector_lookup[lookup]]
                term_projector.append(np.broadcast_to(flat.reshape(grid_shape[2:])[None, None], grid_shape).reshape(n_grid))
    return (
        dense,
        np.asarray(term_bra, dtype=np.int64),
        np.asarray(term_ket, dtype=np.int64),
        np.asarray(term_electronic, dtype=np.int64),
        np.asarray(term_mirror, dtype=np.int64),
        np.ascontiguousarray(np.asarray(term_projector)),
    )


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def contract_device(
    V_basis: SpinResolvedFSDiatomDiatomVBasis,
    basis_device: SpinResolvedFSDiatomDiatomVBasisDevice,
    potential: NDArray[np.float64] | NDArray[np.complex128] | jax.Array,
    device: JaxDevice,
    channel_indices: Sequence[int] | None = None,
) -> jax.Array:
    """Contract on the device with a single fused kernel per channel-pair block.

    All amplitude-key terms are fused into one XLA program; the host only loops
    over channel-pair blocks sized so that one gathered amplitude block stays
    within ``PYTICC_KERNEL_BUDGET_MB``. Peak device scratch is one such block.
    """
    batches, batched = _potential_batches(V_basis, potential)
    host = np.asarray(batches)
    n_R, n_grid, _ = host.shape
    indices = tuple(range(V_basis.n_channel)) if channel_indices is None else tuple(channel_indices)
    rows, columns, _ = _packed_positions(V_basis.n_channel, indices)
    selected = np.asarray(indices, dtype=np.int64)
    same = V_basis.two_K[selected[rows]] == V_basis.two_K[selected[columns]]
    rows = np.asarray(rows, dtype=np.int64)[same]
    columns = np.asarray(columns, dtype=np.int64)[same]
    budget = float(os.environ.get("PYTICC_KERNEL_BUDGET_MB", "256"))
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("PYTICC_KERNEL_BUDGET_MB must be finite and positive")
    dense, term_bra, term_ket, term_electronic, term_mirror, term_projector = _factorized_terms(V_basis)
    n_keys = int(dense.shape[1])
    pair_chunk = max(1, min(max(1, rows.size), int(budget * 1024**2 // (16 * n_keys * n_grid))))
    amplitudes_device = jax.device_put(dense, device)
    projectors_device = jax.device_put(term_projector, device)
    potential_device = jax.device_put(host, device)
    term_bra = jax.device_put(np.asarray(term_bra, dtype=np.int64), device)
    term_ket = jax.device_put(np.asarray(term_ket, dtype=np.int64), device)
    term_electronic = jax.device_put(np.asarray(term_electronic, dtype=np.int64), device)
    term_mirror = jax.device_put(np.asarray(term_mirror, dtype=np.int64), device)
    matrix = jnp.zeros((n_R, len(indices), len(indices)), dtype=jnp.complex128, device=device)
    for start in range(0, rows.size, pair_chunk):
        stop = min(start + pair_chunk, rows.size)
        rr = rows[start:stop]
        cc = columns[start:stop]
        gi = jax.device_put(selected[rr], device)
        gj = jax.device_put(selected[cc], device)
        values = pair_contract(amplitudes_device, gi, gj, projectors_device, potential_device, term_bra, term_ket, term_electronic, term_mirror)
        values = jnp.where(jax.device_put((rr == cc)[None, :], device), values.real, values)
        matrix = matrix.at[:, rr, cc].set(values)
        matrix = matrix.at[:, cc, rr].set(values.conj())
    matrix.block_until_ready()
    return matrix if batched else matrix[0]


# ----------------------------------------------------------------------------------------
