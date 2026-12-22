"""Angular matrices in bra/ket order. See derivation.md for the numbered factors."""

from collections.abc import Mapping
from typing import Any

from pyticc.plugins import runtime
from pyticc.tensor import Operator
from pyticc.tensor.blocks import Evaluator, Matrix


def angular_0(block: Evaluator) -> Matrix:
    """Dimensionless matrix in PyTICC bra/ket order."""
    m0 = block('L', 'Y.spin')
    m1 = (
        m0
    )
    return m1


KERNELS = (
    ('xi', 'radial', Operator('atom_diatom_fs', angular_0)),
)


def prepare(context: Evaluator | runtime.ChannelContext) -> tuple:
    """Precompute angular factors on one symmetry block."""
    return runtime.prepare(context, KERNELS)


def evaluate(prepared: tuple, parameters: Mapping[str, Any], *, R=None, indices=None, unit="au", v=None, device=None) -> Any:
    """Return Hartree matrices in [bra, ket] or [R, bra, ket] order. R is in bohr."""
    return runtime.evaluate(KERNELS, prepared, parameters, R=R, indices=indices, unit=unit, v=v, device=device)
