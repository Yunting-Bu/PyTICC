"""Mg(1S) + NH(X 3Sigma-) scattering in a static magnetic field."""

from pathlib import Path

import numpy as np

import pyticc as ticc

if __package__:
    from .pes.model import mg_nh_interaction, nh_potential
else:
    from pes.model import mg_nh_interaction, nh_potential

ROOT = Path(__file__).resolve().parent
COLLISION_ENERGIES_CM = np.array([6.9503480040e-4, 6.9503480040e-3, 6.9503480040e-2])


def run(
    field_gauss: float = 10.0,
    two_M: int = 0,
    system_parity: int = -1,
) -> ticc.ScatteringResult:
    """Return the fixed-(M, P) scattering result for Mg + NH(X 3Sigma-) in a static magnetic field."""
    # Load atomic masses in atomic units.
    m_Mg = ticc.element_mass_au(symbol="Mg")
    m_N = ticc.element_mass_au(symbol="N")
    m_H = ticc.element_mass_au(symbol="H")

    # Prepare the field-free monomers.
    Mg = ticc.prepare_atom()
    NH = ticc.prepare_diatom_monomer(
        potential=nh_potential,
        r=(1.4, 3.0),
        n_dvr=24,
        n_podvr=1,
        vmax=0,
        mass=ticc.reduced_mass(mass1=m_N, mass2=m_H),
        two_jmax=6,
        two_lambda_abs=0,
        two_S=2,
        reflection_parity=-1,
        constants=ticc.FSConstants.from_unit(unit="cm-1", B=16.343, gamma=-0.055, lambda_ss=0.92),
    )

    # Dress the monomers in the magnetic field.
    Mg_field = ticc.build_SpinMagneticMonomerBasis(
        monomer=Mg,
        constants_or_op=ticc.AtomZeemanConstants(),
        magnetic_strength=field_gauss,
        magnetic_strength_unit="G",
    )
    NH_field = ticc.build_SpinMagneticMonomerBasis(
        monomer=NH,
        constants_or_op=ticc.DiatomZeemanConstants(g_L=0.0, g_S=2.00231930436256, g_r=0.0),
        magnetic_strength=field_gauss,
        magnetic_strength_unit="G",
    )

    # Set up the interaction potential.
    pes = ticc.PESWrapper(interaction=mg_nh_interaction, monomer_Y=nh_potential)

    # Build the scattering system.
    system = ticc.build_ScattSystem(
        monomer_X=Mg_field,
        monomer_Y=NH_field,
        two_M=two_M,
        system_parity=system_parity,
        lmax=8,
        channel=ticc.ChannelSpec(E_Y_cut=150.0 * ticc.CM2AU),
        potential=pes,
        reduced_mass=ticc.reduced_mass(mass1=m_Mg, mass2=m_N + m_H),
    )

    # Evaluate the potential on the propagation grid.
    grid = ticc.prepare_potential(
        system=system,
        boundaries=(4.35, 9.45, 13.25),
        half_steps=(0.0375, 0.02),
        n_theta=16,
    )

    # Shift collision energies above the |N=0, J=1, M_J=+1> threshold.
    threshold = float(NH_field.block(2, -1).energies[0]) - system.basis.energy_zero
    energies = threshold + COLLISION_ENERGIES_CM * ticc.CM2AU

    # Propagate and match the scattering solutions.
    return ticc.solve(
        problem=system,
        Etot=energies,
        potential_grid=grid,
        propagation=ticc.Propagation(device="cpu", inelastic_boundary="adiabatic"),
    )


if __name__ == "__main__":
    result = run()

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    print(ticc.report.smatrix(result=result, energy_indices=0))
