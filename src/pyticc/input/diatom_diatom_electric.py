"""TOML input runner for the field-dressed diatom-diatom (AB+CD_electric) system."""

from pathlib import Path
from typing import Any, cast

from loguru import logger

from pyticc.basis.monomer.diatom_electric_fs import build_DiatomFSElectricBasis
from pyticc.constants import CM2AU
from pyticc.input.common import (
    TomlTable,
    diatom_symbols,
    energies,
    potential_grid_settings,
    potential_storage_settings,
    propagation,
    required,
    resolve_path,
    section,
)
from pyticc.input.spin_resolved import _bind_pes_order, _build_diatom
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES
from pyticc.result import CoupledStatesResult, ScatteringResult
from pyticc.scattering.potential import prepare_potential
from pyticc.scattering.solver import solve
from pyticc.system import ChannelSpec, build_ScattSystem, reduced_mass


def _integer(value: object, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    return value


def run(config: TomlTable, base: Path, pes: PESWrapper | LambdaPES | SpinResolvedPES) -> ScatteringResult | CoupledStatesResult:
    """Run an AB+CD_electric calculation from parsed TOML data."""
    if not isinstance(pes, PESWrapper | LambdaPES | SpinResolvedPES):
        raise TypeError("AB+CD_electric TOML input requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    mon_pot_X = getattr(pes, "monomer_X", None)
    mon_pot_Y = getattr(pes, "monomer_Y", None)
    if mon_pot_X is None or mon_pot_Y is None:
        raise ValueError("AB+CD_electric TOML input requires pes.monomer_X and pes.monomer_Y")
    spin_table = section(config, "spin") if "spin" in config else section(config, "fine_structure")
    if "diatom_X" not in spin_table or "diatom_Y" not in spin_table:
        raise ValueError("AB+CD_electric requires [spin.diatom_X] and [spin.diatom_Y] fine-structure sections")
    electric = section(config, "electric")
    strength = float(required(electric, "strength_au"))
    raw_resp_X = electric.get("response_X_csv")
    raw_resp_Y = electric.get("response_Y_csv")
    response_X = None if raw_resp_X is None else resolve_path(base, str(raw_resp_X))
    response_Y = None if raw_resp_Y is None else resolve_path(base, str(raw_resp_Y))

    symbols_X = diatom_symbols(config, "diatom_X")
    symbols_Y = diatom_symbols(config, "diatom_Y")
    basis_X_table = section(config, "basis_X")
    basis_Y_table = section(config, "basis_Y")
    spin_X_table = section(spin_table, "diatom_X")
    spin_Y_table = section(spin_table, "diatom_Y")
    two_M = _integer(required(config, "two_M"), "two_M")
    lmax = _integer(required(config, "lmax"), "lmax")
    molecule_exchange = _integer(config.get("molecule_exchange", 0), "molecule_exchange")
    reflection_symmetry = _integer(config.get("reflection_symmetry", 0), "reflection_symmetry")

    free_X, mass_X = _build_diatom(symbols_X, basis_X_table, spin_X_table, mon_pot_X, base)
    dressed_X = build_DiatomFSElectricBasis(free_X, response_X, electric_strength=strength)
    if molecule_exchange:
        if symbols_X != symbols_Y or basis_X_table != basis_Y_table or spin_X_table != spin_Y_table or response_X != response_Y:
            raise ValueError("AB+CD_electric molecule_exchange requires identical diatom_X and diatom_Y configurations and response tables")
        dressed_Y = dressed_X
        mass_Y = mass_X
    else:
        free_Y, mass_Y = _build_diatom(symbols_Y, basis_Y_table, spin_Y_table, mon_pot_Y, base)
        dressed_Y = build_DiatomFSElectricBasis(free_Y, response_Y, electric_strength=strength)

    potential = _bind_pes_order(spin_table, pes) if isinstance(pes, SpinResolvedPES) else pes
    channels = section(config, "channels")
    system = build_ScattSystem(
        dressed_X,
        dressed_Y,
        two_M=two_M,
        lmax=lmax,
        potential=potential,
        reduced_mass=reduced_mass(mass_X, mass_Y),
        molecule_exchange=molecule_exchange,
        reflection_symmetry=reflection_symmetry,
        channel=ChannelSpec(
            E_X_cut=float(channels.get("E_X_cut_cm", float("inf"))) * CM2AU,
            E_Y_cut=float(channels.get("E_Y_cut_cm", float("inf"))) * CM2AU,
        ),
    )
    quadrature = section(config, "quadrature")
    boundaries, half_steps, processes = potential_grid_settings(config)
    grid = prepare_potential(
        system,
        boundaries,
        half_steps,
        n_theta_X=int(required(quadrature, "n_theta_X")),
        n_theta_Y=int(required(quadrature, "n_theta_Y")),
        n_phi=int(required(quadrature, "n_phi")),
        processes=processes,
        **cast(dict[str, Any], potential_storage_settings(config, base)),
    )
    assert system.two_M is not None
    logger.info("AB+CD_electric channels: two_M={}, M={:g}, channels={}", system.two_M, system.two_M / 2.0, system.n_channel)
    return solve(system, energies(required(config, "energies_cm"), base), grid, propagation(config))
