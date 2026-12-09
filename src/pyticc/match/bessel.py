import numpy as np
from loguru import logger
from scipy import special


# ----------------------------------------------------------------------------------------
def _bessel_next_ratio(nu: float, x: float, *, modified: bool = False) -> float:
    r"""Evaluate Z_(nu+1)/Z_nu by its continued fraction, Z=J or I.

    Formula:
        Z_(nu+1)/Z_nu = x/[2(nu+1) + sigma*x^2/[2(nu+2) + ...]],

        where sigma=-1 for J and +1 for I. Modified Lentz iteration is used;
        the J branch is called only for x < nu, below the first zero of J_nu.
    """
    numerator = x * x if modified else -x * x
    fraction = 2.0 * (nu + 1.0)
    c = fraction
    d = 0.0
    tiny = np.finfo(np.float64).tiny
    for index in range(1, 10001):
        denominator = 2.0 * (nu + index + 1.0)
        d = denominator + numerator * d
        c = denominator + numerator / c
        if abs(d) < tiny:
            d = np.copysign(tiny, d)
        if abs(c) < tiny:
            c = np.copysign(tiny, c)
        d = 1.0 / d
        delta = c * d
        fraction *= delta
        if abs(delta - 1.0) < 4.0 * np.finfo(np.float64).eps:
            return float(x / fraction)
    message = f"Bessel continued fraction did not converge for nu={nu}, x={x}"
    logger.error(message)
    raise ArithmeticError(message)


# ----------------------------------------------------------------------------------------
def _normalize_pair(value: float, derivative: float, log_scale: float) -> tuple[float, float, float]:
    """Normalize a reference value and derivative while retaining their common log scale."""
    norm = float(np.hypot(value, derivative))
    return value / norm, derivative / norm, log_scale + float(np.log(norm))


# ----------------------------------------------------------------------------------------
def riccati_bessel_jy_scaled(ell: float, x: float) -> tuple[float, float, float, float, float, float]:
    r"""
    Evaluate real Riccati-Bessel references without restoring large amplitudes.

    Use SciPy in the oscillatory region. For x < nu=ell+1/2, recur upwards
    from orders a=nu-round(nu) and a+1 for Y, renormalizing at each step,
    and obtain J from its continued-fraction logarithmic derivative and the
    Wronskian. This follows the scaled-recurrence strategy of ABC BESSJY.

    Formula:
        f(x)=sqrt(pi*x/2) J_nu(x)=c_f exp(s_f),
        g(x)=sqrt(pi*x/2) Y_nu(x)=c_g exp(s_g),
        f'(x)=d_f exp(s_f),  g'(x)=d_g exp(s_g),
        c_f^2+d_f^2=c_g^2+d_g^2=1.

        Y_(v+1)=(2v/x)Y_v-Y_(v-1),
        f'/f=(ell+1)/x-J_(nu+1)/J_nu,
        f g'-f' g=1,
        s_f=-s_g-ln(c_f d_g-d_f c_g).

        Primes differentiate dimensionless x, ell>=0, x>0. The scales apply
        to each value/derivative pair at this x, not to a differentiated
        x-dependent normalization. All returned quantities are dimensionless.

    Inputs:
        ell: float - non-negative orbital angular momentum, possibly non-integral
        x: float - positive wave number times separation

    Returns:
        references: tuple[float,...] - (c_f,c_g,d_f,d_g,s_f,s_g), with independent
            natural-log amplitude scales for the regular and irregular pairs
    """
    if not np.isfinite(x) or not np.isfinite(ell) or x <= 0.0 or ell < 0.0:
        message = f"x must be positive and ell non-negative and finite, but got x={x}, ell={ell}"
        logger.error(message)
        raise ValueError(message)
    nu = ell + 0.5
    riccati_scale = 0.5 * (np.log(np.pi / 2.0) + np.log(x))
    if x >= nu:
        j_value = float(special.jv(nu, x))
        y_value = float(special.yv(nu, x))
        j_derivative = float(special.jvp(nu, x)) + j_value / (2.0 * x)
        y_derivative = float(special.yvp(nu, x)) + y_value / (2.0 * x)
        cj, dj, sj = _normalize_pair(j_value, j_derivative, riccati_scale)
        cy, dy, sy = _normalize_pair(y_value, y_derivative, riccati_scale)
    else:
        steps = int(np.floor(nu + 0.5))
        base = nu - steps
        previous = float(special.yv(base, x))
        current = float(special.yv(base + 1.0, x))
        scale = max(abs(previous), abs(current))
        previous /= scale
        current /= scale
        sy = float(np.log(scale)) + riccati_scale
        for index in range(1, steps + 1):
            following = 2.0 * (base + index) / x * current - previous
            previous, current = current, following
            scale = max(abs(previous), abs(current))
            previous /= scale
            current /= scale
            sy += float(np.log(scale))
        cy, dy, sy = _normalize_pair(previous, (ell + 1.0) / x * previous - current, sy)
        log_derivative = (ell + 1.0) / x - _bessel_next_ratio(nu, x)
        cj, dj, _ = _normalize_pair(1.0, log_derivative, 0.0)
        sj = -sy - float(np.log(cj * dy - dj * cy))
    return cj, cy, dj, dy, sj, sy


# ----------------------------------------------------------------------------------------
def riccati_bessel_jy(ell: float, x: float) -> tuple[float, float, float, float]:
    r"""
    Open channel Riccati-Bessel functions and derivatives.

    Formula:
        f=sqrt(pi*x/2) J_(ell+1/2)(x),
        g=sqrt(pi*x/2) Y_(ell+1/2)(x),
        f'=df/dx, g'=dg/dx, f g'-f' g=1.

        This unscaled interface requires representable float64 amplitudes.
        Matching uses riccati_bessel_jy_scaled to avoid this restriction.

    Inputs:
        ell : float - angular momentum quantum number
        x : float - argument of the Riccati-Bessel functions

    Returns:
        j_ell : float - Riccati-Bessel function of the first kind
        y_ell : float - Riccati-Bessel function of the second kind
        j_ell_prime : float - derivative of the Riccati-Bessel function of the first kind
        y_ell_prime : float - derivative of the Riccati-Bessel function of the second kind
    """
    cj, cy, dj, dy, sj, sy = riccati_bessel_jy_scaled(ell, x)
    coefficients = np.asarray([cj, cy, dj, dy])
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        value = np.sign(coefficients) * np.exp(np.log(np.abs(coefficients)) + [sj, sy, sj, sy])
    if not np.isfinite(value).all():
        message = f"Unscaled Riccati-Bessel amplitudes exceed float64 for ell={ell}, x={x}; use riccati_bessel_jy_scaled"
        logger.error(message)
        raise ValueError(message)
    return float(value[0]), float(value[1]), float(value[2]), float(value[3])


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def modified_bessel_IK_logD(nu: float, x: float) -> tuple[float, float]:
    r"""
    Evaluate closed-channel modified Bessel log derivatives without large amplitudes.

    Formula:
        I'_nu/I_nu=nu/x+I_(nu+1)/I_nu,
        K'_nu/K_nu=-nu/x-K_(nu-1)/K_nu.

        Primes differentiate dimensionless x. A continued fraction supplies
        the I ratio when exponentially scaled SciPy values underflow.

    Inputs:
        nu: float - order of the modified Bessel function
        x: float - argument of the modified Bessel function

    Returns:
        I_logD: float - I'_nu(x) / I_nu(x)
        K_logD: float - K'_nu(x) / K_nu(x)
    """
    if x <= 0.0 or nu < 0.0:
        message = f"x must be positive and nu must be non-negative, but got x={x}, nu={nu}"
        logger.error(message)
        raise ValueError(message)

    I_nu = special.ive(nu, x)
    Ip_nu = special.ive(nu + 1.0, x)
    ratio = float(Ip_nu / I_nu) if I_nu > np.finfo(np.float64).tiny else _bessel_next_ratio(nu, x, modified=True)
    I_logD = nu / x + ratio
    K_logD = modified_bessel_K_logD(nu, x)

    value = np.array([I_logD, K_logD], dtype=np.float64)
    if not np.isfinite(value).all():
        message = f"Modified Bessel log derivatives must be finite, but got {value}"
        logger.error(message)
        raise ValueError(message)

    return I_logD, K_logD


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def modified_bessel_K_logD(nu: float, x: float) -> float:
    r"""
    Evaluate the logarithmic derivative of the decaying closed-channel solution.

    Exponentially scaled SciPy values handle large x. If large order makes
    them overflow, recur directly on ratios from orders a and a+1, |a|<=1/2.

    Formula:
        K'_nu(x) / K_nu(x) = -K_{nu-1}(x) / K_nu(x) - nu / x,
        r_(v+1) = 1/(2v/x+r_v),  r_v=K_(v-1)/K_v.

        where ``nu`` is the modified-Bessel order and ``x > 0`` is its argument.

    Inputs:
        nu: float - non-negative modified-Bessel order
        x: float - positive dimensionless argument

    Returns:
        K_logD: float - logarithmic derivative ``K'_nu(x) / K_nu(x)``
    """
    if x <= 0.0 or nu < 0.0:
        message = f"x must be positive and nu must be non-negative, but got x={x}, nu={nu}"
        logger.error(message)
        raise ValueError(message)

    K_nu = special.kve(nu, x)
    Km_nu = special.kve(nu - 1.0, x)
    if np.isfinite(K_nu) and np.isfinite(Km_nu) and K_nu > 0.0:
        ratio = float(Km_nu / K_nu)
    else:
        steps = int(np.floor(nu + 0.5))
        base = nu - steps
        ratio = float(special.kve(base, x) / special.kve(base + 1.0, x))
        for index in range(1, steps):
            ratio = 1.0 / (2.0 * (base + index) / x + ratio)
    K_logD = -ratio - nu / x
    if not np.isfinite(K_logD):
        message = f"Modified Bessel K logarithmic derivative must be finite, but got {K_logD}"
        logger.error(message)
        raise ValueError(message)

    return K_logD


# ----------------------------------------------------------------------------------------
