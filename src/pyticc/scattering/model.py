from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

from loguru import logger

from pyticc.system import ScatteringType

if TYPE_CHECKING:
    from pyticc.scattering.hamiltonian import ScattHamiltonian
    from pyticc.scattering.potential import PotentialGrid


@dataclass(frozen=True, slots=True)
class _ScatteringModel:
    """Geometry-specific potential preparation and Hamiltonian construction."""

    prepare_potential: Callable[..., PotentialGrid]
    build_hamiltonian: Callable[..., ScattHamiltonian]


@cache
def _models() -> dict[ScatteringType, _ScatteringModel]:
    """Build the fixed-arrangement scattering-model registry once."""
    from pyticc.scattering.energy_transfer import (
        atom_diatom,
        atom_triatom,
        diabatic_atom_diatom,
        diatom_diatom,
        electric_bf,
        magnetic_bf,
        spin_resolved,
        triatom_diatom,
    )

    electric = _ScatteringModel(electric_bf.prepare_potential, electric_bf.build_hamiltonian)
    magnetic = _ScatteringModel(magnetic_bf.prepare_potential, magnetic_bf.build_hamiltonian)
    return {
        ScatteringType.ATOM_DIATOM: _ScatteringModel(atom_diatom.prepare_potential, atom_diatom.build_hamiltonian),
        ScatteringType.ATOM_DIATOM_ELECTRIC: electric,
        ScatteringType.ATOM_DIATOM_MAGNETIC: magnetic,
        ScatteringType.ATOM_DIATOM_DIABATIC: _ScatteringModel(
            diabatic_atom_diatom.prepare_potential,
            diabatic_atom_diatom.build_hamiltonian,
        ),
        ScatteringType.DIATOM_DIATOM: _ScatteringModel(diatom_diatom.prepare_potential, diatom_diatom.build_hamiltonian),
        ScatteringType.DIATOM_DIATOM_ELECTRIC: electric,
        ScatteringType.DIATOM_DIATOM_MAGNETIC: magnetic,
        ScatteringType.ATOM_TRIATOM: _ScatteringModel(atom_triatom.prepare_potential, atom_triatom.build_hamiltonian),
        ScatteringType.TRIATOM_DIATOM: _ScatteringModel(triatom_diatom.prepare_potential, triatom_diatom.build_hamiltonian),
        ScatteringType.SPIN_RESOLVED: _ScatteringModel(spin_resolved.prepare_potential, spin_resolved.build_hamiltonian),
    }


def get_scattering_model(scattering_type: ScatteringType) -> _ScatteringModel:
    model = _models().get(scattering_type)
    if model is None:
        message = f"{scattering_type.value} does not use a fixed-arrangement PotentialGrid"
        logger.error(message)
        raise TypeError(message)
    return model
