import numpy as np
from loguru import logger
from numpy.typing import ArrayLike, NDArray

from pyticc.basis.angle import norm_YjK
from pyticc.basis.delves import DelvesBasis, _coefficient_blocks, delves_theta_basis, sine_basis, theta_max
from pyticc.matrix.delves.coupling import _arrangement_qns, _channel_groups, _cross_grid, _exchange_factor, _integrate_channel_cross, parity_rotation
from pyticc.matrix.delves.surface import _arrangement_slices


# ----------------------------------------------------------------------------------------
def get_sector_overlap_delves(
    basis: DelvesBasis,
    rho_a: float,
    rho_b: float,
    *,
    coefficients_a: NDArray[np.float64] | None = None,
    coefficients_b: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    r"""
    Construct directed sector overlap, optionally contracting before quadrature.

    Rows belong to the primitive basis at ``rho_a`` and columns to the basis at
    ``rho_b``. This implements ABC ``overlp``; unlike the fixed-rho surface
    overlap, the reverse quadrature is not averaged because the propagator
    requires a directed old-to-new sector transformation.

    Formula:
        Define

        theta_max^a = asin[min(1,scaled_r_max/rho_a)],
        theta_max^b = asin[min(1,scaled_r_max/rho_b)].

        Within one arrangement, angular labels are conserved and

        P^(aa)_{jKn,j'K'm}
          = delta_jj' delta_KK'
            integral_0^min(theta_max^a,theta_max^b)
            u_n(theta;rho_a)u_m(theta;rho_b)dtheta.

        The integral is evaluated on rho_a's midpoint grid, matching ABC
        ``overdi``. Between arrangements a!=b,

        P^(ab)_{ja Ka n,jb Kb m}
          = sum_qp w_q^a w_p sin(2theta_aq)/sin(2theta_bqp)
            u_n(theta_aq;rho_a) P_tilde_ja^Ka(x_ap)
            D^JP_KaKb(beta_ab,qp) A_ab(jb)
            P_tilde_jb^Kb(x_bqp)u_m(theta_bqp;rho_b),

        retaining only theta_bqp < theta_max^b. Coordinate transformation,
        parity rotation, normalized angular functions, and exchange factors
        are identical to the fixed-rho overlap.

        For exchange_parity p=+/-1, arrangement 3 is represented by
        arrangement 2's stored labels and its directed 2-to-3 contribution is
        added to the explicit (2,2) block, as in ABC ``overlp``.

        Given expansion matrices A and B, evaluate the radial functions
        f_(a,j,K),i(theta)=sum_n u_n(theta) A_(a,j,K,n),i before integration.
        The returned overlap is then A^T P B. No full primitive P is allocated.

    Inputs:
        basis: DelvesBasis - resolved primitive multiple-arrangement basis
        rho_a: float - positive old/source sector hyperradius in bohr
        rho_b: float - positive new/target sector hyperradius in bohr
        coefficients_a: NDArray[np.float64] | None - optional source expansion,
            shape (n_primitive,n_a)
        coefficients_b: NDArray[np.float64] | None - optional target expansion,
            shape (n_primitive,n_b); supply both expansions or neither

    Returns:
        overlap: NDArray[np.float64] - directed primitive overlap indexed as
            ``[primitive_at_rho_a,primitive_at_rho_b]``, shape
            (n_a,n_b) when contracted, otherwise (n_primitive,n_primitive)
    """
    _validate_rho(rho_a, "rho_a")
    _validate_rho(rho_b, "rho_b")
    if (coefficients_a is None) != (coefficients_b is None):
        raise ValueError("coefficients_a and coefficients_b must be supplied together")
    contracted = coefficients_a is not None and coefficients_b is not None
    if coefficients_a is not None and coefficients_b is not None:
        coefficients_a = _validate_coefficients(coefficients_a, basis.n_primitive, "coefficients_a")
        coefficients_b = _validate_coefficients(coefficients_b, basis.n_primitive, "coefficients_b")
    arrangements = tuple(dict.fromkeys(arrangement for arrangement, _, _ in basis.angular_qns))
    blocks = _arrangement_slices(basis, arrangements)
    shape = (basis.n_primitive, basis.n_primitive)
    if coefficients_a is not None and coefficients_b is not None:
        shape = (coefficients_a.shape[1], coefficients_b.shape[1])
    overlap = np.zeros(shape, dtype=np.float64)

    for arrangement_a in arrangements:
        block_a = blocks[arrangement_a]
        for arrangement_b in arrangements:
            block_b = blocks[arrangement_b]
            if arrangement_a == arrangement_b:
                value = _same_arrangement_overlap(basis, rho_a, rho_b, arrangement_a, coefficients_a, coefficients_b)
            else:
                value = _cross_arrangement_overlap(basis, rho_a, rho_b, arrangement_a, arrangement_b, coefficients_a, coefficients_b)
            if contracted:
                overlap += value
            else:
                overlap[block_a, block_b] = value

    if basis.exchange_parity != 0:
        if arrangements != (1, 2):
            message = f"exchange-symmetric Delves basis must contain explicit arrangements (1,2), but got {arrangements}"
            logger.error(message)
            raise ValueError(message)
        block_2 = blocks[2]
        value = _cross_arrangement_overlap(basis, rho_a, rho_b, 2, 3, coefficients_a, coefficients_b)
        if contracted:
            overlap += value
        else:
            overlap[block_2, block_2] += value
    return overlap


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def get_sector_transform_delves(
    basis: DelvesBasis,
    rho_a: float,
    coefficients_a: ArrayLike,
    rho_b: float,
    coefficients_b: ArrayLike,
    *,
    reference_a: NDArray[np.float64] | None = None,
    reference_b: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    r"""
    Transform between adjacent orthonormal Delves surface bases.

    Formula:
        Let C_a and C_b contain primitive-to-surface coefficients returned by
        ``solve_surface_delves`` at rho_a and rho_b. With the directed primitive
        overlap P(rho_a,rho_b),

        T(rho_a,rho_b) = C_a^T P(rho_a,rho_b) C_b.

        Consequently

        T_ij = <Phi_i(rho_a)|Phi_j(rho_b)>,

        and its shape is ``(n_surface_a,n_surface_b)``. The two dimensions may
        differ when canonical orthogonalization retains different numbers of
        overlap eigenvectors in adjacent sectors.

        For a known reference expansion C_a=B_a D_a, integrate B_a rather
        than dense C_a and apply D_a afterwards. The orthonormal sine-FBR
        reference columns give D_a=B_a^T C_a by angular blocks. The same
        factorization applies to b, giving T=D_a^T [B_a^T P B_b] D_b.

    Inputs:
        basis: DelvesBasis - resolved primitive multiple-arrangement basis
        rho_a: float - positive old/source sector hyperradius in bohr
        coefficients_a: ArrayLike - old primitive-to-surface coefficients,
            shape ``(basis.n_primitive,n_surface_a)``
        rho_b: float - positive new/target sector hyperradius in bohr
        coefficients_b: ArrayLike - new primitive-to-surface coefficients,
            shape ``(basis.n_primitive,n_surface_b)``
        reference_a: NDArray[np.float64] | None - optional orthonormal mode-0/1
            reference columns spanning coefficients_a, shape (n_primitive,n_ref_a)
        reference_b: NDArray[np.float64] | None - optional orthonormal reference
            columns spanning coefficients_b, shape (n_primitive,n_ref_b)

    Returns:
        transform: NDArray[np.float64] - old-to-new surface overlap, shape
            ``(n_surface_a,n_surface_b)``
    """
    C_a = _validate_coefficients(coefficients_a, basis.n_primitive, "coefficients_a")
    C_b = _validate_coefficients(coefficients_b, basis.n_primitive, "coefficients_b")
    projection_a = projection_b = None
    if reference_a is not None:
        reference_a = _validate_coefficients(reference_a, basis.n_primitive, "reference_a")
        projection_a = _reference_projection(basis, reference_a, C_a)
        C_a = reference_a
    if reference_b is not None:
        reference_b = _validate_coefficients(reference_b, basis.n_primitive, "reference_b")
        projection_b = _reference_projection(basis, reference_b, C_b)
        C_b = reference_b
    transform = get_sector_overlap_delves(basis, rho_a, rho_b, coefficients_a=C_a, coefficients_b=C_b)
    if projection_a is not None:
        transform = projection_a.T @ transform
    if projection_b is not None:
        transform = transform @ projection_b
    return transform


def _reference_projection(
    basis: DelvesBasis,
    reference: NDArray[np.float64],
    coefficients: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""
    Evaluate D=B^T C using the nonzero (a,j,K) blocks of reference B.

    Formula:
        D_Qs=sum_n B_(a_Q,j_Q,K_Q,n),Q C_(a_Q,j_Q,K_Q,n),s.
        Each dimensionless column Q of B has support in one angular block
        and is orthonormal in the sine FBR. Thus C=B D implies D=B^T C.
        Return indices are [reference channel Q, surface s].
    """
    projection = np.zeros((reference.shape[1], coefficients.shape[1]), dtype=np.float64)
    positions = {label: position for position, label in enumerate(basis.angular_qns)}
    for arrangement in dict.fromkeys(a for a, _, _ in basis.angular_qns):
        for (j, K), (indices, c) in _coefficient_blocks(basis, reference, arrangement).items():
            start = positions[arrangement, j, K] * basis.n_sine
            projection[indices] += c.T @ coefficients[start : start + basis.n_sine]
    return projection


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _same_arrangement_overlap(
    basis: DelvesBasis,
    rho_a: float,
    rho_b: float,
    arrangement: int,
    coefficients_a: NDArray[np.float64] | None = None,
    coefficients_b: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return one same-arrangement sector-overlap block."""
    qns = _arrangement_qns(basis, arrangement)
    theta_a, weights_a, sine_a = delves_theta_basis(basis, rho_a)
    limit_b = float(theta_max(rho_b, basis.scaled_r_max))
    valid = theta_a < limit_b
    sine_b = sine_basis(0.0, limit_b, basis.n_sine, theta_a)
    if coefficients_a is not None and coefficients_b is not None:
        blocks_a = _coefficient_blocks(basis, coefficients_a, arrangement)
        blocks_b = _coefficient_blocks(basis, coefficients_b, arrangement)
        overlap = np.zeros((coefficients_a.shape[1], coefficients_b.shape[1]), dtype=np.float64)
        for qn in blocks_a.keys() & blocks_b.keys():
            rows, c_a = blocks_a[qn]
            columns, c_b = blocks_b[qn]
            overlap[np.ix_(rows, columns)] += (sine_a @ c_a).T @ ((weights_a * valid)[:, None] * (sine_b @ c_b))
        return overlap
    radial_overlap = sine_a.T @ (weights_a[:, None] * valid[:, None] * sine_b)
    return np.asarray(np.kron(np.eye(len(qns)), radial_overlap), dtype=np.float64)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _cross_arrangement_overlap(
    basis: DelvesBasis,
    rho_a: float,
    rho_b: float,
    arrangement_a: int,
    arrangement_b: int,
    coefficients_a: NDArray[np.float64] | None = None,
    coefficients_b: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return one directed cross-arrangement sector-overlap block."""
    qns_a = _arrangement_qns(basis, arrangement_a)
    qns_b = _arrangement_qns(basis, arrangement_b)
    blocks_a = _coefficient_blocks(basis, coefficients_a, arrangement_a) if coefficients_a is not None else None
    blocks_b = _coefficient_blocks(basis, coefficients_b, arrangement_b) if coefficients_b is not None else None
    if blocks_a is not None and blocks_b is not None:
        groups_a, groups_b = _channel_groups(blocks_a), _channel_groups(blocks_b)
        if groups_a is not None and groups_b is not None:
            assert coefficients_a is not None and coefficients_b is not None
            overlap, _, _ = _integrate_channel_cross(
                basis,
                rho_a,
                rho_b,
                arrangement_a,
                arrangement_b,
                groups_a,
                groups_b,
                (coefficients_a.shape[1], coefficients_b.shape[1]),
            )
            return overlap
        qns_a, qns_b = tuple(blocks_a), tuple(blocks_b)
    theta_a, sine_a, cos_gamma_a, theta_b, cos_gamma_b, beta_ab, jacobian = _cross_grid(basis, rho_a, rho_b, arrangement_a, arrangement_b)
    limit_b = float(theta_max(rho_b, basis.scaled_r_max))
    sine_b = sine_basis(0.0, limit_b, basis.n_sine, theta_b.ravel()).reshape(*theta_b.shape, basis.n_sine)
    angular_a = {(j, K): np.asarray(norm_YjK(j, K, cos_gamma_a)) for j, K in qns_a}
    angular_b = {(j, K): np.asarray(norm_YjK(j, K, cos_gamma_b)) for j, K in qns_b}
    rotations = {
        (K_a, K_b): np.asarray(parity_rotation(basis.Jtot, basis.system_parity, K_a, K_b, beta_ab))
        for K_a in {K for _, K in qns_a}
        for K_b in {K for _, K in qns_b}
    }

    n_sine = basis.n_sine
    shape = (len(qns_a) * n_sine, len(qns_b) * n_sine)
    if coefficients_a is not None and coefficients_b is not None:
        shape = (coefficients_a.shape[1], coefficients_b.shape[1])
    overlap = np.zeros(shape, dtype=np.float64)
    radial_a = {qn: sine_a @ block[1] for qn, block in blocks_a.items()} if blocks_a is not None else {}
    radial_b = {qn: sine_b @ block[1] for qn, block in blocks_b.items()} if blocks_b is not None else {}
    for index_a, (j_a, K_a) in enumerate(qns_a):
        row = slice(index_a * n_sine, (index_a + 1) * n_sine)
        values_a = radial_a[(j_a, K_a)] if blocks_a is not None else sine_a
        for index_b, (j_b, K_b) in enumerate(qns_b):
            column = slice(index_b * n_sine, (index_b + 1) * n_sine)
            index = (row, column)
            if blocks_a is not None and blocks_b is not None:
                index = np.ix_(blocks_a[(j_a, K_a)][0], blocks_b[(j_b, K_b)][0])
            values_b = radial_b[(j_b, K_b)] if blocks_b is not None else sine_b
            kernel = jacobian * angular_a[(j_a, K_a)][None, :] * angular_b[(j_b, K_b)] * rotations[(K_a, K_b)]
            kernel *= _exchange_factor(basis, arrangement_a, arrangement_b, j_b)
            overlap[index] += np.einsum("qn,qpm,qp->nm", values_a, values_b, kernel, optimize=True)
    return overlap


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _validate_rho(rho: float, name: str) -> None:
    """Validate one positive finite sector hyperradius."""
    if not np.isfinite(rho) or rho <= 0.0:
        message = f"{name} must be finite and positive, but got {rho}"
        logger.error(message)
        raise ValueError(message)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _validate_coefficients(values: ArrayLike, n_primitive: int, name: str) -> NDArray[np.float64]:
    """Return one finite primitive-to-surface coefficient matrix."""
    coefficients = np.asarray(values, dtype=np.float64)
    if coefficients.ndim != 2 or coefficients.shape[0] != n_primitive or coefficients.shape[1] < 1:
        message = f"{name} must have shape ({n_primitive},n_surface), but got {coefficients.shape}"
        logger.error(message)
        raise ValueError(message)
    if not np.all(np.isfinite(coefficients)):
        message = f"{name} must contain finite real values"
        logger.error(message)
        raise ValueError(message)
    return coefficients


# ----------------------------------------------------------------------------------------
