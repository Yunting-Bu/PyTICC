"""Finite-field Ar-NO scattering on the Teplukhin-Kendrick surface."""

import csv
from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc

ROOT = Path(__file__).resolve().parent
ENERGY = np.array([10.0, 30.0])
FIELD = 50.0
# NIST CCCBDB ground-state dipole magnitude, converted from debye to e a0.
MU_00 = ticc.dipole_to_au(value=0.159, unit="D")


def run() -> ticc.ScatteringResult:
    """Return the open-channel S matrices for Ar + NO(X 2Pi) at M=1/2."""
    # Load the potential energy surface.
    with closing(thing=ticc.load_fortran_lambda_pes(sources=ROOT / "pes/pes.toml")) as pes:
        # Load atomic masses in atomic units.
        m_Ar = ticc.element_mass_au(symbol="Ar")
        m_N = ticc.element_mass_au(symbol="N")
        m_O = ticc.element_mass_au(symbol="O")

        # Prepare the monomers.
        Ar = ticc.prepare_atom()
        NO = ticc.prepare_diatom_monomer(
            potential=pes.monomer_Y,
            r=(1.7, 3.2),
            n_dvr=80,
            n_podvr=5,
            vmax=0,
            mass=ticc.reduced_mass(mass1=m_N, mass2=m_O),
            two_jmax=5,
            two_lambda_abs=2,
            two_S=1,
            constants=ROOT / "parameter/constant_2Pi_NO.csv",
        )

        # Dress the monomers in the electric field.
        NO_field = ticc.build_DiatomFSElectricBasis(
            monomer=NO,
            electric_strength=FIELD,
            electric_strength_unit="kV/cm",
            unit_dipoles=np.array([[MU_00]]),
        )

        # Build the scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=Ar,
            monomer_Y=NO_field,
            two_M=1,
            lmax=4,
            potential=pes,
            reduced_mass=ticc.reduced_mass(mass1=m_Ar, mass2=m_N + m_O),
        )

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(4.0, 7.0, 12.0, 40.0),
            half_steps=(0.003125, 0.00625, 0.015625),
            n_theta=20,
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            problem=system,
            Etot=ENERGY * ticc.CM2AU,
            potential_grid=grid,
            propagation=ticc.Propagation(device="cpu", inelastic_boundary="adiabatic"),
        )


if __name__ == "__main__":
    result = run()

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))

    (ROOT / "results").mkdir(exist_ok=True)
    # Save field-dressed quantum numbers with each complex amplitude.
    for s in result.Smat:
        np.testing.assert_allclose(s.conj().T @ s, np.eye(len(s)), atol=1e-10, rtol=0)
    with (ROOT / "results/smatrix.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        labels = [
            f"{side}_{key}"
            for side in ("in", "out")
            for key in ("alpha", "two_m", "L", "m_L", "threshold_cm")
        ]
        writer.writerow(["field_kV_cm", "energy_cm", "two_M", *labels, "S_re", "S_im"])
        for energy, opened, s in zip(ENERGY, result.open_channel_indices, result.Smat, strict=True):
            states = [
                (c.alpha_Y, c.two_m_Y, c.l, c.m_l, c.E_int * ticc.AU2CM)
                for c in (result.basis[i] for i in opened)
            ]
            for i, j in np.ndindex(s.shape):
                writer.writerow((FIELD, energy, 1, *states[j], *states[i], s[i, j].real, s[i, j].imag))
