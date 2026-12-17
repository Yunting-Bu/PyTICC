"""Finite-field Ar-NO scattering on the Teplukhin-Kendrick surface."""

import csv
from pathlib import Path

import numpy as np

import pyticc as ticc

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "ArNO_3D_2Pi"
ENERGY = np.array([10.0, 30.0])
FIELD = 50.0
# NIST CCCBDB ground-state dipole magnitude, converted from debye to e a0.
MU_00 = 0.159 / 2.541746


def main() -> None:
    """Write the open-channel S matrices for Ar + NO(X 2Pi) at M=1/2."""
    pes = ticc.load_fortran_lambda_pes(DATA / "pes/pes.toml")
    try:
        ar, n, o = ticc.element_masses_au("Ar", "N", "O")
        atom = ticc.prepare_structureless_atom()
        no = ticc.prepare_diatom_monomer(
            pes.monomer_Y,
            r=(1.7, 3.2),
            n_dvr=80,
            n_podvr=5,
            vmax=0,
            mass=ticc.reduced_mass(n, o),
            two_jmax=5,
            two_lambda_abs=2,
            two_S=1,
            constants=DATA / "constant_2Pi_NO.csv",
        )
        dressed = ticc.build_DiatomFSElectricBasis(no, electric_strength=FIELD, electric_strength_unit="kV/cm", unit_dipoles=np.array([[MU_00]]))
        system = ticc.build_ScattSystem(atom, dressed, two_M=1, lmax=4, potential=pes, reduced_mass=ticc.reduced_mass(ar, n + o))
        grid = ticc.prepare_potential(system, (4.0, 7.0, 12.0, 40.0), (0.003125, 0.00625, 0.015625), n_theta=20)
        result = ticc.solve(system, ENERGY * ticc.CM2AU, grid, ticc.Propagation(device="cpu", inelastic_boundary="adiabatic"))
    finally:
        pes.close()

    for s in result.Smat:
        np.testing.assert_allclose(s.conj().T @ s, np.eye(len(s)), atol=1e-10, rtol=0)
    with (ROOT / "smatrix.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        labels = [f"{side}_{key}" for side in ("in", "out") for key in ("alpha", "two_m", "L", "m_L", "threshold_cm")]
        writer.writerow(["field_kV_cm", "energy_cm", "two_M", *labels, "S_re", "S_im"])
        for energy, opened, s in zip(ENERGY, result.open_channel_indices, result.Smat, strict=True):
            states = [(c.alpha_Y, c.two_m_Y, c.l, c.m_l, c.E_int * ticc.AU2CM) for c in (system.basis[i] for i in opened)]
            for i, j in np.ndindex(s.shape):
                writer.writerow((FIELD, energy, 1, *states[j], *states[i], s[i, j].real, s[i, j].imag))


if __name__ == "__main__":
    main()
