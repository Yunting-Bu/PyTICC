"""Bounded device-side contractions for factorized two-diatom bases."""

import os
from functools import lru_cache

import jax
import jax.numpy as jnp


def grid_chunk_size(n_grid: int, n_pair: int, n_radial: int) -> int:
    """Budget simultaneous input transfers and complex contraction scratch."""
    import math

    budget = float(os.environ.get("PYTICC_KERNEL_BUDGET_MB", "64"))
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("PYTICC_KERNEL_BUDGET_MB must be finite and positive")
    return max(1, min(n_grid, int(budget * 1024**2 // (16 * (8 * n_pair + 4 * n_radial + 16)))))


@jax.jit
def spin_term(left: jax.Array, right: jax.Array, projector: jax.Array, potential: jax.Array, reflected: jax.Array) -> jax.Array:
    r"""Return sum_g [W F + W_ref conj(F)]/(2 pi) on the device.

    Formula:
        F[p,g] = conj(left[p,g]) projector[g] right[p,g].

    Inputs:
        left, right: array - weighted amplitudes, (n_pair,n_grid)
        projector: array - dimensionless spin projector, (n_grid,)
        potential, reflected: array - Hartree PES slices, (n_R,n_grid)

    Returns:
        values: array - Hartree channel-pair contributions, (n_R,n_pair)
    """
    factor = left.conj() * projector[None, :] * right
    return (potential @ factor.T + reflected @ factor.conj().T) / (2 * jnp.pi)


@jax.jit
def scalar_term(left: jax.Array, right: jax.Array, potential: jax.Array) -> jax.Array:
    r"""Return W @ Re(conj(left)*right).T/pi on the device.

    Inputs:
        left, right: array - weighted amplitudes, (n_pair,n_grid)
        potential: array - Hartree PES slice, (n_R,n_grid)

    Returns:
        values: array - Hartree channel-pair contributions, (n_R,n_pair)
    """
    return potential @ jnp.real(left.conj() * right).T / jnp.pi


@jax.jit
def pair_contract(
    amplitudes: jax.Array,
    gi: jax.Array,
    gj: jax.Array,
    projectors: jax.Array,
    potential: jax.Array,
    term_bra: jax.Array,
    term_ket: jax.Array,
    term_electronic: jax.Array,
    term_mirror: jax.Array,
) -> jax.Array:
    r"""Fused channel-pair contraction over an arbitrary term structure.

    Formula:
        F[p,g]  = conj(A[gi[p],bra[t],g]) projector[t,g] A[gj[p],ket[t],g]
        value[R,p] = sum_t (W_e(t)(R,g) F + W_m(t)(R,g) conj(F)) / (2 pi)

    The term index runs in a ``lax.fori_loop`` so the compiled program has a
    single loop body regardless of how many amplitude terms the system has;
    this keeps compilation time and host launches independent of the basis.
    """
    left = amplitudes[gi].conj()
    right = amplitudes[gj]
    n_R = potential.shape[0]
    n_pair = left.shape[0]
    n_terms = term_bra.shape[0]

    def body(t: jax.Array, value: jax.Array) -> jax.Array:
        factor = left[:, term_bra[t], :] * projectors[t][None, :] * right[:, term_ket[t], :]
        return value + 0.5 * (
            potential[:, :, term_electronic[t]] @ factor.T
            + potential[:, :, term_mirror[t]] @ factor.conj().T
        )

    value = jax.lax.fori_loop(0, n_terms, body, jnp.zeros((n_R, n_pair), dtype=jnp.complex128))
    return value / jnp.pi
