"""Angular matrices in bra/ket order. See derivation.md for the numbered factors."""

from collections.abc import Mapping
from typing import Any

from pyticc.plugins import runtime
from pyticc.tensor import Operator
from pyticc.tensor.blocks import Evaluator, Matrix


def angular_0(block: Evaluator) -> Matrix:
    """Dimensionless matrix in PyTICC bra/ket order."""
    m0 = block((('j', -1), ('j', 1)))
    m1 = block((('j', -1), ('S', 1)))
    m2 = block((('S', -1), ('j', 1)))
    m3 = block((('S', -1), ('S', 1)))
    m4 = block((('j', 0), ('j', 0)))
    m5 = block((('j', 0), ('S', 0)))
    m6 = block((('S', 0), ('j', 0)))
    m7 = block((('S', 0), ('S', 0)))
    m8 = block((('j', 1), ('j', -1)))
    m9 = block((('j', 1), ('S', -1)))
    m10 = block((('S', 1), ('j', -1)))
    m11 = block((('S', 1), ('S', -1)))
    m12 = (
        -m0
        + m1
        + m2
        - m3
        + m4
        - m5
        - m6
        + m7
        - m8
        + m9
        + m10
        - m11
    )
    m13 = block((('E', -2), ('j', 1), ('S', 1)))
    m14 = block((('E', -2), ('S', 1), ('S', 1)))
    m15 = block((('S', -1), ('j', -1), ('E', 2)))
    m16 = block((('S', -1), ('S', -1), ('E', 2)))
    m17 = (
        m13
        - m14
        + m15
        - m16
    )
    m18 = (
        -0.5 * (m12 @ m17)
        - 0.5 * (m17 @ m12)
    )
    return m18


def angular_1(block: Evaluator) -> Matrix:
    """Dimensionless matrix in PyTICC bra/ket order."""
    m0 = block((('j', -1), ('j', 1)))
    m1 = block((('j', -1), ('S', 1)))
    m2 = block((('S', -1), ('j', 1)))
    m3 = block((('S', -1), ('S', 1)))
    m4 = block((('j', 0), ('j', 0)))
    m5 = block((('j', 0), ('S', 0)))
    m6 = block((('S', 0), ('j', 0)))
    m7 = block((('S', 0), ('S', 0)))
    m8 = block((('j', 1), ('j', -1)))
    m9 = block((('j', 1), ('S', -1)))
    m10 = block((('S', 1), ('j', -1)))
    m11 = block((('S', 1), ('S', -1)))
    m12 = (
        -m0
        + m1
        + m2
        - m3
        + m4
        - m5
        - m6
        + m7
        - m8
        + m9
        + m10
        - m11
    )
    m13 = block((('E', -2), ('j', 1), ('j', 1)))
    m14 = block((('E', -2), ('j', 1), ('S', 1)))
    m15 = block((('E', -2), ('S', 1), ('j', 1)))
    m16 = block((('E', -2), ('S', 1), ('S', 1)))
    m17 = block((('j', -1), ('j', -1), ('E', 2)))
    m18 = block((('S', -1), ('j', -1), ('E', 2)))
    m19 = block((('j', -1), ('S', -1), ('E', 2)))
    m20 = block((('S', -1), ('S', -1), ('E', 2)))
    m21 = (
        m13
        - m14
        - m15
        + m16
        + m17
        - m18
        - m19
        + m20
    )
    m22 = (
        0.5 * (m12 @ m21)
        + 0.5 * (m21 @ m12)
    )
    return m22


KERNELS = (
    ('p_D', 'constant', Operator('hund_a', angular_0)),
    ('q_D', 'constant', Operator('hund_a', angular_1)),
)


def prepare(context: Evaluator | runtime.ChannelContext) -> tuple:
    """Precompute angular factors on one symmetry block."""
    return runtime.prepare(context, KERNELS)


def evaluate(prepared: tuple, parameters: Mapping[str, Any], *, R=None, indices=None, unit="au", v=None, device=None) -> Any:
    """Return Hartree matrices in [bra, ket] or [R, bra, ket] order. R is in bohr."""
    return runtime.evaluate(KERNELS, prepared, parameters, R=R, indices=indices, unit=unit, v=v, device=device)
