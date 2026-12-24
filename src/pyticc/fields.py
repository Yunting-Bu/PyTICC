"""Prepare monomer eigenstates in a static axial field."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.monomer import (
    Electric,
    Magnetic,
    PreparedDipoleOperator,
    build_atom_electric,
    build_diatom_electric,
    build_magnetic,
)
from pyticc.basis.monomer.axial import magnetic_input, prepare_axial
from pyticc.constants import ElectricFieldUnit, MagneticFieldUnit, electric_field_to_au
from pyticc.electric import ElectricResponseTable, ElectronicElectricResponseTable
from pyticc.magnetic.operators import MagneticConstantsInput, PreparedMagneticOperator
from pyticc.quantum import doubled
from pyticc.spin.monomer import Monomer
from pyticc.tensor.field import FieldTerm


def _projections(monomer: Monomer, values: Sequence[float] | None) -> tuple[int, ...] | None:
    if values is None:
        return None
    result = tuple(doubled(m, "m", signed=True) for m in values)
    if not result or len(set(result)) != len(result):
        raise ValueError("m_values must contain distinct projections")
    for projection in result:
        if not any(abs(projection) <= b.two_f and (b.two_f - projection) % 2 == 0 for b in monomer.blocks):
            raise ValueError(f"m={projection / 2:g} is unavailable for this monomer")
    return result


def prepare_electric(
    monomer: Monomer,
    response: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None = None,
    *,
    strength: float,
    field_terms: Sequence[FieldTerm] = (),
    unit: ElectricFieldUnit = "au",
    m_values: Sequence[float] | None = None,
    energy_zero: float | None = None,
    unit_dipoles: NDArray[np.float64] | None = None,
    dipole_operator: PreparedDipoleOperator | None = None,
) -> Electric:
    """Prepare a monomer in a static electric field.

    Inputs:
        monomer: field-free atom or diatom
        response: diatomic response table or CSV path
        field_terms: additional axial interactions bound with derive(...).bind(...)
        strength, unit: signed field along Z and its unit
        m_values: signed projections in units of hbar, default all
        energy_zero: reference in hartree, default the dressed ground level for a diatom
        unit_dipoles: dipoles in atomic units indexed by (v', v) or (v', j', v, j)
        dipole_operator: prepared response for this monomer, in place of response or unit_dipoles

    Returns:
        Blocks labelled by m. Atoms retain their field-free levels unless field_terms are supplied.
    """
    projections = _projections(monomer, m_values)
    axial = prepare_axial(monomer, "Electric", field_terms)
    if monomer.is_atom:
        if any(value is not None for value in (response, unit_dipoles, dipole_operator)):
            raise ValueError("Fixed-parity atoms do not take a diatomic electric response")
        field = electric_field_to_au(strength, unit)
        if not np.isfinite(field):
            raise ValueError("strength must be finite")
        return build_atom_electric(monomer, two_m_values=projections, energy_zero=energy_zero, electric_strength=field, axial=axial)
    return build_diatom_electric(
        monomer,
        response,
        electric_strength=strength,
        electric_strength_unit=unit,
        two_m_values=projections,
        energy_zero=energy_zero,
        unit_dipoles=unit_dipoles,
        dipole_operator=dipole_operator,
        axial=axial,
    )


def prepare_magnetic(
    monomer: Monomer,
    constants: MagneticConstantsInput | PreparedMagneticOperator | None = None,
    *,
    strength: float,
    field_terms: Sequence[FieldTerm] = (),
    unit: MagneticFieldUnit = "au",
    m_values: Sequence[float] | None = None,
    energy_zero: float | None = None,
) -> Magnetic:
    """Prepare a monomer in a static magnetic field.

    Inputs:
        monomer: field-free atom or diatom
        constants: Zeeman constants, table, CSV path or prepared magnetic operator
        field_terms: additional axial interactions bound with derive(...).bind(...)
        strength, unit: signed field along Z and its unit
        m_values: signed projections in units of hbar, default all
        energy_zero: reference in hartree, default the field-free monomer reference

    Returns:
        Blocks labelled by m and parity, including all allowed parities at each m.
    """
    return build_magnetic(
        monomer,
        magnetic_input(monomer, constants, field_terms),
        axial=prepare_axial(monomer, "Magnetic", field_terms),
        magnetic_strength=strength,
        magnetic_strength_unit=unit,
        two_m_values=_projections(monomer, m_values),
        energy_zero=energy_zero,
    )
