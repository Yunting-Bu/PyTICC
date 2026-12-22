"""TOML inputs for isolated triatoms, molecular collisions and Delves scattering."""

import runpy
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from pyticc.basis.monomer import prepare_Delves
from pyticc.basis.triatom import TriatomBasis, prepare_Triatom
from pyticc.constants import CM2AU, energy_to_au
from pyticc.input.common import (
    TomlTable,
    build_diatom,
    diatom_symbols,
    energies,
    k_cut,
    potential_grid_settings,
    potential_storage_settings,
    propagation,
    required,
    resolve_path,
    section,
)
from pyticc.pes import as_triatom_diatom_cartesian_pes, load_fortran_pes, load_fortran_total_pes
from pyticc.pes.radau import _triatom_cartesian
from pyticc.propagation.grid import build_radial_sectors
from pyticc.result import ReactiveScatteringResult, ScatteringResult
from pyticc.scattering import delves
from pyticc.scattering.potential import prepare_potential
from pyticc.scattering.solver import solve
from pyticc.spin.monomer import prepare_atom
from pyticc.system import ChannelSpec, build_ScattSystem, element_mass_au, element_masses_au, reduced_mass


def _masses(config: TomlTable) -> tuple[float, float, float]:
    symbols = required(config, "triatom")
    if not isinstance(symbols, list) or len(symbols) != 3:
        raise ValueError("triatom requires three element symbols in coordinate order")
    a, b, c = element_masses_au(*symbols)
    return a, b, c


def run(config: TomlTable, base: Path) -> TriatomBasis | ScatteringResult:
    """Build the triatom from a coordinate callback or a bond-distance PES."""
    values = section(config, "pes")
    masses = _masses(config)
    basis = dict(section(config, "triatom_basis"))
    basis["r"] = tuple(tuple(pair) for pair in required(basis, "r"))
    for key in ("n_dvr", "n_podvr", "vmax", "equilibrium"):
        basis[key] = tuple(required(basis, key))
    model = {}
    with ExitStack() as stack:
        if "model" in values:
            model = runpy.run_path(str(resolve_path(base, values["model"])))
            potential = model[required(values, "triatom")]
        else:
            path = resolve_path(base, required(values, "triatom_total"))
            total = stack.enter_context(closing(load_fortran_total_pes(sources=path)))

            def potential(q):
                a, b, c = _triatom_cartesian(q, masses, basis.get("embedding", "bisector_z"))
                return total(bonds=np.linalg.norm(np.stack((a - b, b - c, c - a)), axis=1))

        triatom = prepare_Triatom(potential=potential, masses=masses, **basis)
        if config["type"] == "ABC":
            return triatom

        channels = section(config, "channels")
        if config["type"] == "A+BCD":
            x, y = prepare_atom(), triatom
            other_mass = element_mass_au(symbol=required(config, "atom"))
            path = resolve_path(base, required(values, "path"))
            pes = stack.enter_context(closing(load_fortran_pes(sources=path)))
        else:
            symbols = diatom_symbols(config, "diatom")
            x = triatom
            y, other_mass = build_diatom(symbols, section(config, "basis"), model[required(values, "diatom")])
            pes = as_triatom_diatom_cartesian_pes(
                cartesian_interaction=model[required(values, "interaction")],
                masses=(*masses, *element_masses_au(*symbols)),
                embedding=triatom.embedding,
            )
        system = build_ScattSystem(
            monomer_X=x,
            monomer_Y=y,
            Jtot=required(config, "Jtot"),
            system_parity=required(config, "system_parity"),
            potential=pes,
            reduced_mass=reduced_mass(mass1=sum(masses), mass2=other_mass),
            channel=ChannelSpec(
                E_X_cut=channels.get("E_X_cut_cm", np.inf) * CM2AU,
                E_Y_cut=channels.get("E_Y_cut_cm", np.inf) * CM2AU,
                exchange_parity_Y=channels.get("exchange_parity_Y", 0),
            ),
        )
        boundaries, half_steps, processes = potential_grid_settings(config)
        grid = prepare_potential(
            system=system,
            boundaries=boundaries,
            half_steps=half_steps,
            processes=processes,
            **section(config, "quadrature"),
            **potential_storage_settings(config, base),
        )
        return solve(
            problem=system,
            Etot=energies(required(config, "energies_cm"), base),
            potential_grid=grid,
            propagation=propagation(config),
        )


def run_delves(config: TomlTable, base: Path) -> ReactiveScatteringResult:
    """Propagate from the lowest allowed hyperradius to rho_max."""
    values = section(config, "pes")
    path = resolve_path(base, required(values, "path"))
    channels = section(config, "channels")
    grid = section(config, "potential_grid")
    stop = float(required(grid, "rho_max"))
    count = int(required(grid, "n_sectors"))
    ev = energy_to_au(value=1.0, unit="eV")
    with closing(
        load_fortran_total_pes(
            sources=[resolve_path(path, source) for source in required(values, "sources")],
            wrapper=resolve_path(path, required(values, "wrapper")),
            workdir=path,
        )
    ) as pes:
        monomer = prepare_Delves(total_potential=pes, mass=_masses(config), energy_zero=required(config, "energy_zero"))
        system = build_ScattSystem(
            monomer_X=monomer,
            Jtot=required(config, "Jtot"),
            system_parity=required(config, "system_parity"),
            jmax=required(config, "jmax"),
            total_potential=pes,
            channel=ChannelSpec(
                exchange_parity_Y=required(channels, "exchange_parity_Y"),
                E_Y_cut=required(channels, "E_Y_cut_eV") * ev,
                K_cut=k_cut(channels),
            ),
        )
        problem = delves.build_hamiltonian(system=system)
        start = problem.basis.rho_min
        if stop <= start or count <= 0:
            raise ValueError("Delves propagation requires rho_max > rho_min and n_sectors > 0")
        sectors = build_radial_sectors(radial_boundaries=(start, stop), radial_half_steps=((stop - start) / (2 * count),))
        return solve(
            problem=problem,
            Etot=np.asarray(required(config, "energies_eV")) * ev,
            potential_grid=sectors,
            propagation=propagation(config),
        )
