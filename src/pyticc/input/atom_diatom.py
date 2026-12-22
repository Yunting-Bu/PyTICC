from pathlib import Path

from loguru import logger

from pyticc.constants import CM2AU
from pyticc.input.common import (
    TomlTable,
    approximation,
    build_diatom,
    diatom_symbols,
    energies,
    k_cut,
    potential_grid_settings,
    potential_storage_settings,
    propagation,
    required,
    section,
)
from pyticc.pes.adiabatic import PESWrapper
from pyticc.result import CoupledStatesResult, ScatteringResult
from pyticc.scattering.potential import prepare_potential
from pyticc.scattering.solver import solve
from pyticc.spin.monomer import prepare_atom
from pyticc.system import ChannelSpec, build_ScattSystem, element_masses_au, reduced_mass


# ----------------------------------------------------------------------------------------
def run(config: TomlTable, base: Path, pes: PESWrapper) -> ScatteringResult | CoupledStatesResult:
    """Run an atom-diatom calculation from parsed TOML data."""
    potential = pes.monomer_Y
    if potential is None:
        message = "Atom-diatom calculation requires the diatomic monomer potential as pes.monomer_Y"
        logger.error(message)
        raise ValueError(message)

    basis_values = section(config, "basis")
    quadrature = section(config, "quadrature")
    channels = section(config, "channels")
    diatom, diatom_mass = build_diatom(diatom_symbols(config, "diatom"), basis_values, potential)
    if "collision_energies_cm" in config:
        if "energies_cm" in config:
            raise ValueError("Specify only one of energies_cm and collision_energies_cm")
        v, j = required(config, "incident_v"), required(config, "incident_j")
        if not (0 <= v < diatom.Eint.shape[0] and 0 <= j < diatom.Eint.shape[1]):
            raise ValueError("Incident state outside diatom basis")
        total = energies(config["collision_energies_cm"], base) + diatom.Eint[v, j]
    else:
        total = energies(required(config, "energies_cm"), base)
    atom_mass = element_masses_au(str(required(config, "atom")))[0]
    approx, K_delta = approximation(config)
    system = build_ScattSystem(
        prepare_atom(),
        diatom,
        Jtot=int(required(config, "Jtot")),
        system_parity=int(required(config, "system_parity")),
        approx=approx,
        K_delta=K_delta,
        channel=ChannelSpec(
            vmin_Y=int(channels.get("vmin_Y", 0)),
            exchange_parity_Y=int(channels.get("exchange_parity_Y", 0)),
            E_Y_cut=float(required(channels, "E_Y_cut_cm")) * CM2AU,
            K_cut=k_cut(channels),
        ),
        potential=pes,
        reduced_mass=reduced_mass(atom_mass, diatom_mass),
    )
    boundaries, half_steps, processes = potential_grid_settings(config)
    potential_grid = prepare_potential(
        system,
        boundaries,
        half_steps,
        n_theta=int(required(quadrature, "n_theta")),
        processes=processes,
        **potential_storage_settings(config, base),
    )
    return solve(system, total, potential_grid, propagation(config))


# ----------------------------------------------------------------------------------------
