"""Unified total-spin-resolved orbital interaction PES for X + Y (atom or diatom)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.pes.adiabatic import MonomerPES, PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.quantum import doubled

if TYPE_CHECKING:
    from pyticc.spin.monomer import Monomer

ElectronicValues: TypeAlias = NDArray[np.float64] | NDArray[np.complex128]
RadialInput: TypeAlias = float | Sequence[float] | NDArray[np.float64]


@dataclass(frozen=True, order=True)
class OrbitalState:
    """One signed orbital product state a = (a_X, a_Y) in units of hbar.

    For an atom a_i = lambda_i in {-L_i, ..., +L_i}; for a diatom a_i = Lambda_i in {-|Lambda_i|, +|Lambda_i|}.
    """

    a_X: int
    a_Y: int

    def __post_init__(self) -> None:
        for name in ("a_X", "a_Y"):
            object.__setattr__(self, name, doubled(getattr(self, name), name, signed=True, integer=True) // 2)

    @property
    def two_a_X(self) -> int:
        """Doubled X projection for internal angular algebra."""
        return 2 * self.a_X

    @property
    def two_a_Y(self) -> int:
        """Doubled Y projection for internal angular algebra."""
        return 2 * self.a_Y


def allowed_total_spins(S_X: float, S_Y: float) -> tuple[float, ...]:
    """Return allowed total electronic spins in ascending order, in units of hbar."""
    x, y = doubled(S_X, "S_X"), doubled(S_Y, "S_Y")
    return tuple(s / 2 for s in range(abs(x - y), x + y + 1, 2))


def orbital_product_states(
    monomer_X: Monomer | Sequence[int],
    monomer_Y: Monomer | Sequence[int],
) -> tuple[OrbitalState, ...]:
    """Return the canonical signed orbital product basis in X-major order."""
    proj_X = monomer_X.orbital_projections if hasattr(monomer_X, "orbital_projections") else tuple(monomer_X)  # type: ignore[union-attr]
    proj_Y = monomer_Y.orbital_projections if hasattr(monomer_Y, "orbital_projections") else tuple(monomer_Y)  # type: ignore[union-attr]
    return tuple(OrbitalState(ax, ay) for ax in proj_X for ay in proj_Y)


@dataclass(frozen=True)
class SpinResolvedPES:
    r"""Total-spin-resolved orbital PES for X + Y (0D atom-atom, 2D atom-diatom, or 5D diatom-diatom).

    Formula:
        V_PES(R, q) = sum_S P_S tensor W^(S)(R, q),
        W[..., s, a_bra, a_ket] = <a_bra|V_orb^(S_s)(R, q)|a_ket> in Hartree.

        For atom-atom (n_coord = 0):
            interaction(R) -> (n_spin, n_orb, n_orb)
            interaction_many(R_batch) -> (n_R, n_spin, n_orb, n_orb)
        For atom-diatom / diatom-atom (n_coord = 2, coordinates ordered (r, theta)):
            interaction(R, coords) -> (n_grid, n_spin, n_orb, n_orb)
            interaction_many(R_batch, coords) -> (n_R, n_grid, n_spin, n_orb, n_orb)
        For diatom-diatom (n_coord = 5, coordinates ordered (r_X, r_Y, theta_X, theta_Y, phi)):
            interaction(R, coords) -> (n_grid, n_spin, n_orb, n_orb)
            interaction_many(R_batch, coords) -> (n_R, n_grid, n_spin, n_orb, n_orb)
    """

    interaction: Callable[..., ElectronicValues]
    total_spins: tuple[float, ...] = ()
    orbital_states: tuple[OrbitalState, ...] = ()
    interaction_many: Callable[..., ElectronicValues] | None = None
    monomer_X: MonomerPES | None = None
    monomer_Y: MonomerPES | None = None
    _interaction_many_processes: Callable[..., ElectronicValues] | None = field(default=None, repr=False, compare=False)
    _close: Callable[[], None] | None = field(default=None, repr=False, compare=False)

    @property
    def two_total_spins(self) -> tuple[int, ...]:
        """Doubled spin order for internal angular algebra and grid storage."""
        return tuple(int(2 * s) for s in self.total_spins)

    def __post_init__(self) -> None:
        if bool(self.total_spins) != bool(self.orbital_states):
            raise ValueError("total_spins and orbital_states must either both be supplied or both be omitted for later binding")
        if not self.total_spins:
            return
        spins = tuple(doubled(s, "total_spins") / 2 for s in self.total_spins)
        if len(set(spins)) != len(spins):
            raise ValueError("total_spins must be unique")
        object.__setattr__(self, "total_spins", spins)
        if not self.orbital_states or len(set(self.orbital_states)) != len(self.orbital_states):
            raise ValueError("orbital_states must contain unique OrbitalState entries")

    def validate_monomers(self, monomer_X: Monomer, monomer_Y: Monomer) -> None:
        """Validate that total spins and orbital states match both monomers."""
        if not self.total_spins or not self.orbital_states:
            raise ValueError("SpinResolvedPES electronic ordering has not been bound")
        expected_spins = allowed_total_spins(monomer_X.S, monomer_Y.S)
        expected_orbitals = orbital_product_states(monomer_X, monomer_Y)
        if len(self.total_spins) != len(expected_spins) or set(self.total_spins) != set(expected_spins):
            raise ValueError(f"PES total spins {self.total_spins} do not match required {expected_spins}")
        if len(self.orbital_states) != len(expected_orbitals) or set(self.orbital_states) != set(expected_orbitals):
            raise ValueError("PES orbital_states do not match the two monomer orbital manifolds")

    def evaluate_0d(self, R: RadialInput) -> ElectronicValues:
        """Evaluate and validate an atom-atom (0D) spin-resolved PES at scalar or 1D R in bohr."""
        if not self.total_spins or not self.orbital_states:
            raise ValueError("SpinResolvedPES electronic ordering has not been bound")
        radial = np.asarray(R, dtype=np.float64)
        if radial.ndim > 1 or not np.all(np.isfinite(radial)) or np.any(radial <= 0):
            raise ValueError("R must be positive finite scalar or one-dimensional array")
        shape = (len(self.total_spins), len(self.orbital_states), len(self.orbital_states))
        if radial.ndim == 0:
            values = np.asarray(self.interaction(float(radial)))
            expected = shape
        else:
            expected = (radial.size, *shape)
            if not radial.size:
                return np.empty(expected, dtype=np.float64)
            values = np.asarray(self.interaction_many(radial)) if self.interaction_many else np.stack([self.interaction(float(r)) for r in radial])
        _validate_values(values, expected)
        # Field-free atom-atom conservation and simultaneous orbital reflection checks
        projection = np.array([s.two_a_X + s.two_a_Y for s in self.orbital_states])
        if np.any(np.abs(values[..., projection[:, None] != projection[None, :]]) > 1e-12):
            raise ValueError("Field-free atomic PES must conserve lambda_X + lambda_Y")
        lookup = {s: i for i, s in enumerate(self.orbital_states)}
        try:
            reflected = [lookup[OrbitalState(-s.a_X, -s.a_Y)] for s in self.orbital_states]
        except KeyError as error:
            raise ValueError("Orbital basis must contain simultaneous reflection partners") from error
        if not np.allclose(values, values[..., reflected, :][..., :, reflected], atol=1e-12, rtol=1e-10):
            raise ValueError("Atomic orbital PES violates BF reflection symmetry")
        return values

    def close(self) -> None:
        if self._close is not None:
            self._close()


def _validate_values(values: ElectronicValues, expected_shape: tuple[int, ...]) -> None:
    if values.shape != expected_shape:
        message = f"SpinResolvedPES returned shape {values.shape}, but expected {expected_shape}"
        logger.error(message)
        raise ValueError(message)
    if not np.all(np.isfinite(values)):
        raise ValueError("SpinResolvedPES returned non-finite values")
    if not np.allclose(values, np.swapaxes(np.conjugate(values), -1, -2), rtol=0.0, atol=1.0e-12):
        raise ValueError("Every spin-resolved orbital PES matrix must be Hermitian")


def get_spin_resolved_grid(
    pes: SpinResolvedPES,
    R: RadialInput,
    *axes: NDArray[np.float64],
    processes: int = 1,
) -> ElectronicValues:
    """Evaluate a SpinResolvedPES on a 0D, 2D (r, theta), or 5D (r_X, r_Y, theta_X, theta_Y, phi) grid."""
    if not axes:
        if processes != 1:
            raise ValueError("0D atomic PES evaluation requires processes=1; use interaction_many for batched evaluation")
        return pes.evaluate_0d(R)
    if not pes.total_spins or not pes.orbital_states:
        raise ValueError("SpinResolvedPES electronic ordering has not been bound")
    if not isinstance(processes, int) or isinstance(processes, bool) or processes < 1:
        raise ValueError(f"processes must be a positive integer, but got {processes!r}")
    axis_arrays = tuple(np.asarray(ax, dtype=np.float64) for ax in axes)
    if any(ax.ndim != 1 for ax in axis_arrays):
        raise ValueError("Grid coordinate axes must be one-dimensional arrays")
    grids = np.meshgrid(*axis_arrays, indexing="ij")
    grid_shape = grids[0].shape
    coordinates = np.asfortranarray(np.stack(tuple(grid.reshape(-1) for grid in grids)))

    radial_points = np.asarray(R, dtype=np.float64)
    electronic_shape = (len(pes.total_spins), len(pes.orbital_states), len(pes.orbital_states))
    if radial_points.ndim == 0:
        values = np.asarray(pes.interaction(float(radial_points), coordinates))
        expected_shape = (coordinates.shape[1], *electronic_shape)
        output_shape = (*grid_shape, *electronic_shape)
    elif radial_points.ndim == 1:
        if radial_points.size == 0:
            values = np.empty((0, coordinates.shape[1], *electronic_shape), dtype=np.complex128)
        elif pes._interaction_many_processes is not None:
            values = np.asarray(pes._interaction_many_processes(radial_points, coordinates, processes))
        elif pes.interaction_many is None:
            values = np.stack([pes.interaction(float(RR), coordinates) for RR in radial_points])
        else:
            values = np.asarray(pes.interaction_many(radial_points, coordinates))
        expected_shape = (radial_points.size, coordinates.shape[1], *electronic_shape)
        output_shape = (radial_points.size, *grid_shape, *electronic_shape)
    else:
        raise ValueError(f"R must be scalar or one-dimensional, but got shape {radial_points.shape}")
    _validate_values(values, expected_shape)
    return values.reshape(output_shape)


def as_spin_resolved_pes(
    pes: PESWrapper | LambdaPES,
    monomer_X: Monomer,
    monomer_Y: Monomer,
) -> SpinResolvedPES:
    """Promote a scalar PESWrapper or signed-Lambda LambdaPES into a unified SpinResolvedPES."""
    spins = allowed_total_spins(monomer_X.S, monomer_Y.S)
    orbitals = orbital_product_states(monomer_X, monomer_Y)

    if isinstance(pes, PESWrapper):
        identity = np.eye(len(orbitals), dtype=np.float64)

        def promote(values: NDArray[np.float64]) -> NDArray[np.float64]:
            return values[..., None, None, None] * np.broadcast_to(identity, (len(spins), *identity.shape))

        mon_X, mon_Y = pes.monomer_X, pes.monomer_Y
    elif isinstance(pes, LambdaPES):
        if len(spins) != 1 or len(orbitals) not in (1, 2):
            raise ValueError("LambdaPES promotion requires one structureless (L=0, S=0) atom and one diatomic manifold")

        def promote(values: NDArray[np.float64]) -> NDArray[np.float64]:
            v_sum = values[..., 0]
            if len(orbitals) == 1:
                return v_sum[..., None, None, None]
            v_dif = values[..., 1]
            out = np.empty((*v_sum.shape, 1, 2, 2), dtype=np.float64)
            out[..., 0, 0, 0] = v_sum
            out[..., 0, 1, 1] = v_sum
            out[..., 0, 0, 1] = v_dif
            out[..., 0, 1, 0] = v_dif
            return out

        mon_X, mon_Y = None, pes.monomer_Y
    else:
        raise TypeError("as_spin_resolved_pes requires a PESWrapper or LambdaPES")

    def interaction(R: float, coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        return promote(np.asarray(pes.interaction(R, coordinates), dtype=np.float64))

    interaction_many = None
    if pes.interaction_many is not None:
        source_many = pes.interaction_many

        def evaluate_many(R: NDArray[np.float64], coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
            return promote(np.asarray(source_many(R, coordinates), dtype=np.float64))

        interaction_many = evaluate_many

    interaction_many_processes = None
    if pes._interaction_many_processes is not None:
        source_many_proc = pes._interaction_many_processes

        def evaluate_many_processes(R: NDArray[np.float64], coordinates: NDArray[np.float64], processes: int) -> NDArray[np.float64]:
            return promote(np.asarray(source_many_proc(R, coordinates, processes), dtype=np.float64))

        interaction_many_processes = evaluate_many_processes

    return SpinResolvedPES(
        interaction=interaction,
        total_spins=spins,
        orbital_states=orbitals,
        interaction_many=interaction_many,
        monomer_X=mon_X,
        monomer_Y=mon_Y,
        _interaction_many_processes=interaction_many_processes,
        _close=pes.close,
    )
