"""Numeric runtime shared by exported tensor kernels and spin-resolved scattering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from pyticc.constants import ENERGY_TO_AU, EnergyUnit
from pyticc.matrix.interaction.projection import project_amplitudes
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
from pyticc.matrix.interaction.spin_kernels import SpinVBasis, prepare_spin_vbasis
from pyticc.spin.channel import SpinChannelBasis
from pyticc.tensor.blocks import Evaluator, Matrix, channel_block
from pyticc.tensor.compiler import Operator, TensorTerm

if TYPE_CHECKING:
    from pyticc._typing import JaxDevice

Kernel = tuple[str, str, Operator]


@dataclass(frozen=True)
class Projection:
    r"""A local diagonal surface in the normalized field-free channel basis.

    Formula:
        V_ij(R)=delta(K_i,K_j) sum_{a,g} A*_{iag} w_a xi(R,r_g,theta_g) A_{jag}.
        Electronic label a includes signed Lambda and Sigma. A includes quadrature weights.

    Members:
        basis: prepared channel amplitudes [channel][electronic label][grid].
        r, theta: flattened internal nodes in bohr and radians.
        weights: dimensionless diagonal factors indexed by (2 Lambda, 2 Sigma).
    """

    basis: SpinVBasis
    r: Matrix
    theta: Matrix
    weights: dict[tuple[int, int], float]

    def project(self, values: Matrix, indices: tuple[int, ...], device: JaxDevice | None) -> Matrix | jax.Array:
        """Contract [R,grid] Hartree values to [R,bra,ket] in the selected channel order."""

        def terms(keys):
            for key in keys:
                yield key, key, 0, None, self.weights[key[2:4]]

        return project_amplitudes(self.basis.amplitudes, self.basis.two_K, indices, values[..., None], 1.0, terms, device, real=True)


@dataclass(frozen=True)
class ChannelContext:
    """Inputs for field-free interaction preparation.

    Members:
        basis: parity-adapted FS or HFS channels for two ordered monomers.
        quadrature: angular nodes and weights in radians.
        amplitudes: optional reusable projection of channels on the grid.
    """

    basis: SpinChannelBasis
    quadrature: AngularQuadrature
    amplitudes: SpinVBasis | None = None


def _projection(op: Operator, basis: SpinVBasis, quad: AngularQuadrature) -> Projection:
    mon = basis.basis.monomer_Y
    labels = [(a, s) for a in mon.two_orbital_projections for s in range(-mon.two_S, mon.two_S + 1, 2)]

    def local(name: str, kind: str) -> Matrix:
        if name != "local" or kind not in ("identity", "lambda_sigma"):
            raise ValueError("Expected a diagonal molecular operator")
        return np.diag([1.0 if kind == "identity" else a * s / 4 for a, s in labels])

    weights = op.matrix(Evaluator("atom_diatom_fs", local)).diagonal()
    if quad.theta_Y is None:
        raise ValueError("A molecular angle grid is required")
    r, theta = np.meshgrid(mon.vib.grids, quad.theta_Y, indexing="ij")
    return Projection(basis, r.ravel(), theta.ravel(), dict(zip(labels, weights, strict=True)))


def prepare(context: Evaluator | ChannelContext, kernels: Sequence[Kernel]) -> tuple[Matrix | Projection, ...]:
    """Prepare parameter-independent angular factors once for an existing PyTICC block.

    Inputs:
        context: monomer evaluator, channel evaluator, or channels with quadrature.
        kernels: ordered triples of parameter, dependence and numerical operator.

    Returns:
        Dimensionless angular matrices or local projection factors in kernel order.
    """
    grid = None
    if isinstance(context, ChannelContext):
        grid = context.amplitudes
        if grid is not None and grid.basis is not context.basis:
            raise ValueError("Channel basis and quadrature amplitudes do not match")
        block = channel_block(context.basis, context.quadrature, grid)
    else:
        block = context
    result = []
    for _, kind, op in kernels:
        if kind == "quadrature":
            if not isinstance(context, ChannelContext):
                raise ValueError("Use ChannelContext for a grid operator")
            if grid is None:
                grid = prepare_spin_vbasis(context.basis, context.quadrature)
            result.append(_projection(op, grid, context.quadrature))
        else:
            result.append(op.matrix(block))
    return tuple(result)


def bind(kernels: Sequence[Kernel], parameters: Mapping[str, Any], unit: EnergyUnit = "au") -> tuple[TensorTerm, ...]:
    """Bind constants in the stated energy unit or real functions of bohr/radians.

    Inputs:
        kernels: exported numerical definitions.
        parameters: names mapped to constants, per-v tables or callables.
        unit: common energy unit.

    Returns:
        Contributions suitable for fs_terms, hfs_terms or interaction_terms.
    """
    expected = {name for name, _, _ in kernels if name}
    if set(parameters) != expected:
        raise ValueError(f"Expected tensor parameters {sorted(expected)}, got {sorted(parameters)}")
    terms = []
    for name, kind, op in kernels:
        value = parameters[name] if name else 1.0
        if kind not in ("constant", "radial", "quadrature") or (kind != "constant") != callable(value):
            raise ValueError(f"Parameter {name} must be {kind}")
        if isinstance(value, bool) or not isinstance(value, (int, float, Mapping)) and not callable(value):
            raise ValueError(f"Invalid tensor parameter {name}")
        terms.append(TensorTerm(op, value, unit, grid=kind == "quadrature"))
    return tuple(terms)


def sample(
    terms: Sequence[TensorTerm], prepared: Sequence[Matrix | Projection], R: float | Matrix | None, v: int | None = None
) -> tuple[Matrix, ...]:
    """Sample coefficients in Hartree once per radial batch, retaining optional grid axes."""
    if R is None:
        return tuple(np.asarray(t.value(v=v)) for t in terms)
    points = np.asarray(R, dtype=float)
    if points.ndim > 1 or not np.all(np.isfinite(points)) or np.any(points <= 0):
        raise ValueError("Expected a scalar or 1D positive finite R in bohr")
    weights = []
    for term, angular in zip(terms, prepared, strict=True):
        if not callable(term.coefficient):
            raise ValueError("A monomer coefficient does not accept R")
        if isinstance(angular, Projection):
            values = np.empty((points.size, angular.r.size))
            for i, radius in enumerate(points.flat):
                grid = np.asarray(term.coefficient(float(radius), angular.r, angular.theta))
                if np.iscomplexobj(grid) or grid.shape not in ((), angular.r.shape):
                    raise ValueError("Expected one real coefficient per grid point")
                values[i] = grid * ENERGY_TO_AU[term.unit]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite grid coefficient")
            weights.append(values.reshape(*points.shape, angular.r.size))
        else:
            weights.append(np.array([term.value(float(r)) for r in points.flat]).reshape(*points.shape, 1, 1))
    return tuple(weights)


def contract(
    prepared: Sequence[Matrix | Projection], weights: Sequence[Matrix], indices: tuple[int, ...] | None = None, device: JaxDevice | None = None
) -> Matrix | jax.Array:
    r"""Combine the selected angular factors with sampled coefficients.

    Formula:
        H_{ij}(R)=sum_t w_t(R) A^t_{ij} for normalized channels i,j.
        Surface terms replace the product by Projection.project.

    Inputs:
        prepared, weights: angular factors and Hartree samples in identical order.
        indices, device: optional channel selection and target JAX device.

    Returns:
        Hartree matrix [bra,ket] or [R,bra,ket].
    """
    result = None
    for angular, weight in zip(prepared, weights, strict=True):
        if isinstance(angular, Projection):
            selection = tuple(range(angular.basis.n_channel)) if indices is None else indices
            value = angular.project(np.atleast_2d(weight), selection, device)
            if weight.ndim == 1:
                value = value[0]
        else:
            matrix = angular if indices is None else angular[np.ix_(indices, indices)]
            if device is not None:
                value = jax.device_put(weight, device) * jax.device_put(matrix, device)
            else:
                value = weight * matrix
        result = value if result is None else result + value
    if result is None:
        raise ValueError("Expected at least one kernel")
    return result


def evaluate(
    kernels: Sequence[Kernel],
    prepared: Sequence[Matrix | Projection],
    parameters: Mapping[str, Any],
    *,
    R: float | Matrix | None = None,
    indices: tuple[int, ...] | None = None,
    unit: EnergyUnit = "au",
    v: int | None = None,
    device: JaxDevice | None = None,
) -> Matrix | jax.Array:
    """Evaluate an exported kernel in Hartree, with optional R batch, channel selection and device."""
    terms = bind(kernels, parameters, unit)
    return contract(prepared, sample(terms, prepared, R, v), indices, device)
