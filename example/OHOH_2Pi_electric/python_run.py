"""Stretched OH + OH, M=4, 0–10 kV/cm, collision energy 100 microkelvin."""

from pathlib import Path

import numpy as np

import pyticc as ticc

if __package__:
    from .pes.model import pes
else:
    from pes.model import pes

ROOT = Path(__file__).resolve().parent
# Use 0.1 kV/cm spacing, resolve the narrow first peak and retain the other extrema.
FIELDS = np.sort(np.r_[0:1001:10, 117:138:2, 255, 385, 605]) / 100


def entrance(basis):
    """Select the upper stretched OH pair with incoming L = 0."""
    return next(i for i, c in enumerate(basis) if c.l == 0 and c.two_m_X == c.two_m_Y == 4 and c.alpha_X == c.alpha_Y == 1)


def run_field_scan(fields_kv_cm=FIELDS, collision_energy_K: float = 1e-4) -> ticc.FieldScanResult:
    """Scan the symmetric M = 4 block at fixed collision energy."""
    # Prepare the field-free OH monomer once for both molecules.
    m_O, m_H = ticc.element_masses_au("O", "H")
    OH = ticc.prepare_diatom_monomer(
        potential=pes.monomer_X,
        r=(1.6, 2.06),
        n_dvr=15,
        n_podvr=1,
        vmax=0,
        mass=ticc.reduced_mass(mass1=m_O, mass2=m_H),
        two_j_values=(3,),
        two_lambda_abs=2,
        two_S=1,
        constants=ticc.FSConstants.from_unit(unit="MHz", A=-4168639.13, B=555660.97, gamma=-3574.88, P=7053.09846, Q=-1159.99165),
        nuclear=ticc.NuclearSpinSpec((0, 1)),
        hfs_constants=ticc.HFSConstants.from_unit(
            unit="MHz",
            orbital=(0, 86.1116),
            fermi=(0, -73.2537),
            spin_dipole=(0, 43.547),
            spin_dipole_offdiag=(0, 56.6838),
            spin_rotation=(0, -0.09971),
        ),
    )

    # Track the same entrance threshold as the electric field changes.
    response = ROOT / "parameter/oh_ele.csv"
    return ticc.scan_fields(
        monomer_X=OH,
        monomer_Y=OH,
        response_X=response,
        response_Y=response,
        strengths=fields_kv_cm,
        electric_strength_unit="kV/cm",
        incident_channel=entrance,
        energies=[collision_energy_K * ticc.K2AU],
        two_M=8,
        lmax=2,
        molecule_exchange=1,
        potential=pes,
        reduced_mass=(m_O + m_H) / 2,
        channel=ticc.ChannelSpec(E_X_cut=ticc.CM2AU, E_Y_cut=ticc.CM2AU),
        boundaries=(25, 50, 100, 200, 500, 1000, 3000, 10000, 60000),
        half_steps=(0.08, 0.2, 0.5, 1, 2, 4, 10, 20),
        n_theta_X=4,
        n_theta_Y=4,
        n_phi=10,
        propagation=ticc.Propagation(mode="capture", memory_mb=256, device="cpu"),
    )


if __name__ == "__main__":
    scan = run_field_scan()
    initial = {"m_X": 2, "alpha_X": 1, "m_Y": 2, "alpha_Y": 1}
    elastic = ticc.postprocess.ics(scan, initial=initial, final=initial, unit="A2")
    output = ROOT / "results/ics.csv"
    output.parent.mkdir(exist_ok=True)
    np.savetxt(
        output,
        np.column_stack((FIELDS, elastic.values[:, 0, 0] * 1e-16)),
        delimiter=",",
        header="field_kV_cm,elastic_M4_cm2",
        comments="",
        fmt=("%.2f", "%.12e"),
    )
