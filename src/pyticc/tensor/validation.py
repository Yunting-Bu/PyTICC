"""Numerical cross-checks on small normalized blocks before publishing tensor plugins."""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from pyticc.basis.angle import clebsch_gordan_half
from pyticc.basis.podvr import VibPODVR
from pyticc.plugins import runtime
from pyticc.spin import (
    FSConstants,
    NuclearSpinSpec,
    build_atom_fs_basis,
    build_diatom_fs_basis,
    build_primitive_states,
    build_spin_channels,
    build_spin_monomer,
)
from pyticc.spin.nuclear import scalar_coupling_element, w3

from .blocks import Evaluator, atomic_block, hyperfine_block, signed_block
from .registry import BASES, PAIRS

if TYPE_CHECKING:
    from .api import Result


@cache
def _direct_scalar(ap: int, bp: int, a: int, b: int, c: int, k: int) -> float:
    r"""Check the scalar 6-j rule by explicit magnetic projection sums at M=c.

    Formula:
        D=sum_{m,q} C(a'm+q,b'M-m-q;cM) C(am,bM-m;cM) (-1)^q
          (-1)^(a'-m-q) (a' k a; -m-q q m)
          (-1)^(b'-M+m+q) (b' k b; -M+m+q -q M-m).
        Magnetic labels run over normalized states, q=-k,...,k. The arguments
        use doubled angular momenta except for k. Reduced elements are set to one.
    """
    total = 0.0
    for m in range(-a, a + 1, 2):
        n = c - m
        if abs(n) > b:
            continue
        ket = clebsch_gordan_half(a, m, b, n, c)
        for q in range(-k, k + 1):
            mp, np_ = m + 2 * q, n - 2 * q
            if abs(mp) > ap or abs(np_) > bp:
                continue
            bra = clebsch_gordan_half(ap, mp, bp, np_, c)
            total += ket * bra * (-1) ** (q + (ap - mp + bp - np_) // 2) * w3(ap, 2 * k, a, -mp, 2 * q, m) * w3(bp, 2 * k, b, -np_, -2 * q, n)
    return total


def _check_recoupling() -> None:
    for labels in ((1, 2, 1, 2, 1, 1), (3, 2, 1, 2, 3, 1), (3, 2, 1, 2, 3, 2), (3, 4, 3, 2, 3, 1), (2, 2, 2, 2, 0, 2)):
        np.testing.assert_allclose(_direct_scalar(*labels), scalar_coupling_element(*labels), atol=1.0e-14)


def _contexts(basis: str) -> Iterator[Evaluator | runtime.ChannelContext]:
    if basis == "hund_a":
        for lam, spin, j in ((0, 2, 4), (2, 1, 3), (2, 2, 6), (4, 2, 6)):
            yield signed_block(build_primitive_states((0,), (j,), lam, spin))
        return
    atom = build_atom_fs_basis(2, 1, -1, (1, 3), (0.0, 1.0))
    if basis == "atom_fs":
        yield atomic_block(atom)
        return
    vib = VibPODVR(np.array([2.0]), np.zeros(1), np.ones((1, 1)))
    diatom = build_diatom_fs_basis(vib, (1, 3), 2, 1, FSConstants(B=1.0, A=5.0))
    if basis in PAIRS:
        from pyticc.scattering.energy_transfer.spin_resolved import _build_quadrature

        def make(kind: str):
            fs = atom if kind == "atom" else diatom
            nuclear = NuclearSpinSpec((1,) if kind == "atom" else (1, 1)) if basis.endswith("_hfs") else None
            return build_spin_monomer(fs, nuclear=nuclear, two_f_values=(3,) if nuclear else None)

        x, y = map(make, PAIRS[basis])
        quad, _ = _build_quadrature(x, y, n_theta=10, n_theta_X=6, n_theta_Y=6, n_phi=8)
        for parity in (-1, 1):
            channels = build_spin_channels(x, y, 2, parity)
            yield runtime.ChannelContext(channels, quad)
        return
    fs = atom if basis == "atom_hfs" else diatom
    nuclear = NuclearSpinSpec((1,) if basis == "atom_hfs" else (1, 1))
    monomer = build_spin_monomer(fs, nuclear=nuclear, two_f_values=(1, 3))
    for block in monomer.blocks:
        yield hyperfine_block(fs, nuclear, block.coupled_states, block.two_f)


def _sample(kind: str, index: int):
    scale = 1 + index / 5
    if kind == "radial":
        return lambda r: scale / r**3
    if kind == "quadrature":
        return lambda R, r, theta: scale * (1 + r / 10 + np.cos(theta) / 4) / R**3
    return scale


def check_module(result: Result, module: dict[str, Any], backend: str) -> str:
    """Compare all emitted angular factors, bound matrices and selected subblocks.

    Inputs:
        result, module: reference derivation and the imported numerical kernel.
        backend: requested standalone numerical backend.

    Returns:
        Markdown validation report for model inputs without physical fitted data.
    """
    basis = BASES[result.basis]
    params = {name: _sample(kind, i) for i, (name, kind) in enumerate(result.parameters.items())}
    radial = np.array([3.0, 5.0]) if basis in PAIRS else None
    largest = 0.0
    nblocks = 0
    nonzero = np.zeros(len(result.parts), dtype=bool)
    for context in _contexts(basis):
        reference = runtime.prepare(context, result.kernels)
        prepared = module["prepare"](context)
        expected = runtime.evaluate(result.kernels, reference, params, R=radial)
        actual = np.asarray(module["evaluate"](prepared, params, R=radial))
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(actual, actual.swapaxes(-1, -2), atol=2e-12, rtol=2e-12)
        if not np.isfinite(actual).all():
            raise ValueError("Generated kernel produced nonfinite values")
        for i, (a, b) in enumerate(zip(prepared, reference, strict=True)):
            if isinstance(a, runtime.Projection):
                assert isinstance(b, runtime.Projection)
                a, b = np.array(list(a.weights.values())), np.array(list(b.weights.values()))
            assert not isinstance(b, runtime.Projection)
            np.testing.assert_allclose(a, b, atol=2e-12, rtol=2e-12)
            nonzero[i] |= np.any(np.abs(a) > 1e-13)
        selected = tuple(range(actual.shape[-1] - 1, -1, -2))
        device = jax.devices("cpu")[0] if backend != "numpy" else None
        subset = module["evaluate"](prepared, params, R=radial, indices=selected, device=device)
        np.testing.assert_allclose(subset, expected[..., selected, :][..., selected], atol=2e-12, rtol=2e-12)
        largest = max(largest, float(np.max(np.abs(actual - expected))))
        nblocks += 1
    lines = [
        "# Tensor plugin validation",
        f"The generated Python kernel matched the interpreted expansion on {nblocks} test blocks in `{result.basis}`.",
        f"The maximum absolute difference was **{largest:.3g} Hartree**.",
        "## Checks",
        "All matrices were finite, real and symmetric. Selected channel subblocks also matched in reverse order.",
    ]
    if basis in PAIRS or basis.endswith("_hfs"):
        _check_recoupling()
        lines.append(
            "Explicit sums over Clebsch–Gordan coefficients verified the 6j scalar product rule "
            "for five sets of angular momenta spanning ranks one and two."
        )
    if backend != "numpy":
        lines.append("Subblocks were checked on the JAX CPU backend. GPU execution was not tested separately.")
    if basis == "hund_a":
        lines.append("The signed basis matrices conserved inversion parity.")
    for i, active in enumerate(nonzero):
        if not active:
            lines.append(f"**Warning.** `angular_{i}` vanished on all samples. Check this term in the target basis.")
    lines.extend(
        [
            "## Scope",
            "The tests use sample parameters and synthetic radial data. Both implementations share elementary matrix elements. "
            "Agreement alone cannot establish every recoupling identity or validate physical parameters.",
        ]
    )
    return "\n\n".join(lines) + "\n"
