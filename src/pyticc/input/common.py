from pathlib import Path
from typing import Any, cast

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.constants import CM2AU
from pyticc.energy import EnergyInput, get_Etot
from pyticc.monomers import prepare_diatom
from pyticc.pes.adiabatic import MonomerPES
from pyticc.propagation.config import Boundary, Propagation
from pyticc.spin.monomer import Monomer
from pyticc.system import Approx, element_masses_au, reduced_mass

TomlTable = dict[str, Any]


# ----------------------------------------------------------------------------------------
def required(table: TomlTable, key: str) -> Any:
    """Read a required TOML value."""
    try:
        return table[key]
    except KeyError as error:
        message = f"Missing required input {key!r}"
        logger.error(message)
        raise ValueError(message) from error


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def section(config: TomlTable, name: str) -> TomlTable:
    """Read and type-check one required TOML table."""
    value = required(config, name)
    if not isinstance(value, dict):
        message = f"Input section {name!r} must be a TOML table"
        logger.error(message)
        raise ValueError(message)
    return value


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def resolve_path(base: Path, value: str | Path) -> Path:
    """Resolve a user path relative to the input file."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def energies(value: Any, base: Path) -> NDArray[np.float64]:
    """Read total energies in cm-1 and convert them to atomic units."""
    source = resolve_path(base, value) if isinstance(value, str | Path) else value
    return get_Etot(cast(EnergyInput, source)) * CM2AU


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def k_cut(values: TomlTable) -> float | None:
    """Parse a non-negative helicity cutoff or the literal ``none``."""
    value = required(values, "K_cut")
    if value == "none":
        return None
    if isinstance(value, int | float) and not isinstance(value, bool) and value >= 0 and (2 * value) % 1 == 0:
        return value

    message = f"K_cut must be a non-negative integer, half-integer or 'none', but got {value!r}"
    logger.error(message)
    raise ValueError(message)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def approximation(config: TomlTable) -> tuple[Approx, int]:
    """Parse the exact, CS, or NNCC method and its neighboring-K range."""
    values = config.get("approximation", {"method": "exact"})
    if not isinstance(values, dict):
        message = "Input section 'approximation' must be a TOML table"
        logger.error(message)
        raise ValueError(message)

    method = required(values, "method")
    try:
        approx = Approx(str(method).lower())
    except ValueError as error:
        message = f"Approximation method must be 'exact', 'cs', or 'nncc', but got {method!r}"
        logger.error(message)
        raise ValueError(message) from error

    K_delta = int(values.get("K_delta", 1))
    if approx is Approx.NNCC and K_delta < 1:
        message = f"NNCC requires K_delta >= 1, but got K_delta={K_delta}"
        logger.error(message)
        raise ValueError(message)
    return approx, K_delta


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def propagation(config: TomlTable) -> Propagation:
    """Parse the propagation runtime settings."""
    values = section(config, "propagation")
    if "mode" in values or "inelastic_boundary" in values:
        raise ValueError("Use propagation.boundary = adiabatic or capture")
    if "memory_limit_mb" in values:
        raise ValueError("Use propagation.memory_mb instead of memory_limit_mb")
    return Propagation(
        boundary=cast(Boundary, values.get("boundary", "adiabatic")),
        memory_mb=float(values.get("memory_mb", 512.0)),
        device=values.get("device", "auto"),
        print_verbose=values.get("print_verbose", False),
    )


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def potential_grid_settings(config: TomlTable) -> tuple[tuple[float, ...], tuple[float, ...], int]:
    """Parse radial-grid boundaries, half-steps, and PES worker processes."""
    values = section(config, "potential_grid")
    if "radial_boundaries" in values or "radial_half_steps" in values:
        raise ValueError("Use potential_grid.boundaries and half_steps instead of radial_boundaries/radial_half_steps")
    boundaries = tuple(float(value) for value in required(values, "boundaries"))
    half_steps = tuple(float(value) for value in required(values, "half_steps"))
    return boundaries, half_steps, int(values.get("processes", 1))


# ----------------------------------------------------------------------------------------
def potential_storage_settings(config: TomlTable, base: Path) -> dict[str, object]:
    """Parse optional bounded-memory and single-file PES archive settings.

    Inputs:
        config: TomlTable - complete input configuration
        base: Path - directory containing the TOML input file

    Returns:
        settings: dict[str,object] - keyword arguments for ``prepare_potential``
    """
    values = section(config, "potential_grid")
    if "memory_limit_mb" in values:
        raise ValueError("Use potential_grid.memory_mb instead of memory_limit_mb")
    settings: dict[str, object] = {"memory_mb": float(values.get("memory_mb", 512.0))}
    if "file" in values:
        settings.update(
            storage=resolve_path(base, str(values["file"])),
            compression=str(values.get("compression", "fast")),
            overwrite=bool(values.get("overwrite", False)),
            reuse=bool(values.get("reuse", True)),
        )
    return settings


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def diatom_symbols(config: TomlTable, key: str) -> tuple[str, str]:
    """Read exactly two element symbols for one diatomic monomer."""
    symbols = tuple(str(symbol) for symbol in required(config, key))
    if len(symbols) != 2:
        message = f"{key} must contain two element symbols, but got {symbols}"
        logger.error(message)
        raise ValueError(message)
    return cast(tuple[str, str], symbols)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def state_int(values: TomlTable, key: str, n_state: int, default: int | None = None) -> int | tuple[int, ...]:
    """Read one integer shared by all electronic states or one per state."""
    value = values.get(key, default) if default is not None else required(values, key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if not isinstance(value, list) or len(value) != n_state or any(not isinstance(item, int) or isinstance(item, bool) for item in value):
        message = f"basis {key} must be an integer or {n_state} integers, but got {value!r}"
        logger.error(message)
        raise ValueError(message)
    return tuple(value)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def build_diatom(symbols: tuple[str, str], values: TomlTable, potential: MonomerPES) -> tuple[Monomer, float]:
    """Build an adiabatic diatomic basis and return its total mass."""
    interval = tuple(float(value) for value in required(values, "r"))
    if len(interval) != 2:
        message = f"basis r must contain the two DVR boundaries, but got {interval}"
        logger.error(message)
        raise ValueError(message)

    mass_1, mass_2 = element_masses_au(*symbols)
    total_mass = mass_1 + mass_2
    mass = reduced_mass(mass_1, mass_2)
    vmax = int(required(values, "vmax"))
    jmax = values.get("jmax")
    basis = prepare_diatom(
        potential,
        r=(interval[0], interval[1]),
        n_dvr=int(required(values, "n_dvr")),
        n_podvr=int(required(values, "n_podvr")),
        vmax=vmax,
        jmax=jmax,
        j_values=values.get("j_values"),
        vmin=values.get("vmin", 0),
        mass=mass,
    )
    return basis, total_mass


# ----------------------------------------------------------------------------------------
