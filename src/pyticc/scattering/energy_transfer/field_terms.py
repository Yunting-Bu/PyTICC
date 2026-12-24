"""Rotational scalars evaluated in the field-free channels of an axial field calculation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import numpy as np
from numpy.typing import NDArray

from pyticc.plugins import runtime
from pyticc.spin.channel import SpinChannel, SpinChannelBasis
from pyticc.spin.electric_shared import SharedCoupledPlan
from pyticc.tensor.compiler import TensorTerm

if TYPE_CHECKING:
    from pyticc._typing import JaxDevice
    from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature


@dataclass(frozen=True)
class _Block:
    angular: tuple[NDArray[np.float64] | runtime.Projection, ...]
    transform: NDArray[np.float64] | None

    def evaluate(self, weights, device):
        if self.transform is None:
            return runtime.contract(self.angular, weights, device=device)
        result = None
        for angular, weight in zip(self.angular, weights, strict=True):
            value = runtime.contract((angular,), (weight,), device=device)
            if isinstance(angular, runtime.Projection):
                t = self.transform if device is None else jax.device_put(self.transform, device)
                value = t.T @ value @ t
            result = value if result is None else result + value
        return result


class FieldInteractions:
    r"""Field-independent scalar contributions for a union of field-dressed bases.

    Formula:
        V_c(J,P;R) = sum_i w_i(R) T^t A_i(J,P) T, with R in bohr and
        w_i in Hartree. Rows of T are normalized parity-adapted BF channels
        (a,K), columns are coupled SF channels (a,L). For a grid coefficient
        the projection of w_i onto the BF channels precedes this transform.
        U^t V_c U is applied separately at each field strength.

    Members:
        terms: ordered radial or grid interaction kernels
        blocks: precomputed angular factors in shared (J,P) order
    """

    def __init__(self, plan: SharedCoupledPlan, quad: AngularQuadrature, terms: tuple[TensorTerm, ...]) -> None:
        self.terms = terms
        kernels = tuple(("", "quadrature" if t.grid else "radial", t.operator) for t in terms)
        self.blocks = []
        for block in plan.jp_blocks:
            rows = {}
            for kt in block.k_terms:
                for idx in kt.a_indices:
                    rows.setdefault((kt.two_K, int(idx)), len(rows))
            t = np.zeros((len(rows), block.n_coupled))
            for kt in block.k_terms:
                indices = [rows[kt.two_K, int(i)] for i in kt.a_indices]
                t[indices, kt.local_rows] = kt.t_values
            channels = []
            for k, i in rows:
                a = plan.a_labels[i]
                x, y = a.beta_X, a.beta_Y
                channels.append(SpinChannel(x.block, x.tau, y.block, y.tau, a.two_fXY, k, 0.0))
            basis = SpinChannelBasis(tuple(channels), plan.monomer_X, plan.monomer_Y, block.two_J, block.parity)
            angular = runtime.prepare(runtime.ChannelContext(basis, quad), kernels)
            projected = tuple(a if isinstance(a, runtime.Projection) else t.T @ a @ t for a in angular)
            self.blocks.append(_Block(projected, t if any(term.grid for term in terms) else None))

    def add(self, vc: tuple, points: NDArray[np.float64], device: JaxDevice | None = None) -> tuple:
        """Sample coefficients once per radial window and add all coupled blocks."""
        weights = runtime.sample(self.terms, self.blocks[0].angular, points)
        return tuple(original + block.evaluate(weights, device) for original, block in zip(vc, self.blocks, strict=True))
