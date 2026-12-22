"""Ar + HF scattering in a static electric field."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc

ROOT = Path(__file__).resolve().parent
PES = ROOT / "pes"


def run(field_kv_cm: float = 50.0, energy_cm: float = 300.0) -> ticc.ScatteringResult:
    """Return the M = 0 scattering result at one field and total energy."""
    # Load atomic masses in atomic units.
    m_Ar = ticc.element_mass_au(symbol="Ar")
    m_H = ticc.element_mass_au(symbol="H")
    m_F = ticc.element_mass_au(symbol="F")

    # Load the Ar + HF potential energy surface.
    with closing(thing=ticc.load_fortran_pes(sources=PES / "pes.toml")) as pes:
        # Prepare the Ar and field-free HF monomers.
        Ar = ticc.prepare_atom()
        HF = ticc.prepare_diatom_monomer(
            potential=pes.monomer_Y,
            r=(1.5, 4.5),
            n_dvr=100,
            n_podvr=5,
            vmax=0,
            mass=ticc.reduced_mass(mass1=m_H, mass2=m_F),
            two_jmax=6,
            two_lambda_abs=0,
            two_S=0,
            constants=ticc.FSConstants.from_unit(unit="cm-1", B=20.559),
        )

        # Dress HF in the static electric field.
        HF_field = ticc.build_DiatomFSElectricBasis(
            monomer=HF,
            response=ROOT / "parameter/HF_ele.csv",
            electric_strength=field_kv_cm,
            electric_strength_unit="kV/cm",
        )

        # Build the M = 0 scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=Ar,
            monomer_Y=HF_field,
            two_M=0,
            lmax=2,
            potential=pes,
            reduced_mass=ticc.reduced_mass(mass1=m_Ar, mass2=m_H + m_F),
            channel=ticc.ChannelSpec(E_Y_cut=2000.0 * ticc.CM2AU),
        )

        # Evaluate the potential on the radial and angular grids.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(4.5, 6.5, 8.0, 12.0),
            half_steps=(0.05, 0.08, 0.10),
            n_theta=16,
        )

        # Propagate and match at the requested total energy.
        return ticc.solve(
            problem=system,
            Etot=[energy_cm * ticc.CM2AU],
            potential_grid=grid,
            propagation=ticc.Propagation(),
        )


def run_field_scan(
    fields_kv_cm: tuple[float, ...] = (0.0, 25.0, 50.0),
    energy_cm: float = 300.0,
) -> ticc.FieldScanResult:
    """Scan M = 0 scattering across multiple static electric fields."""
    m_Ar = ticc.element_mass_au(symbol="Ar")
    m_H = ticc.element_mass_au(symbol="H")
    m_F = ticc.element_mass_au(symbol="F")
    with closing(thing=ticc.load_fortran_pes(sources=PES / "pes.toml")) as pes:
        Ar = ticc.prepare_atom()
        HF = ticc.prepare_diatom_monomer(
            potential=pes.monomer_Y,
            r=(1.5, 4.5),
            n_dvr=100,
            n_podvr=5,
            vmax=0,
            mass=ticc.reduced_mass(mass1=m_H, mass2=m_F),
            two_jmax=6,
            two_lambda_abs=0,
            two_S=0,
            constants=ticc.FSConstants.from_unit(unit="cm-1", B=20.559),
        )
        return ticc.scan_fields(
            monomer_X=Ar,
            monomer_Y=HF,
            response_X=None,
            response_Y=ROOT / "parameter/HF_ele.csv",
            strengths=fields_kv_cm,
            energies=[energy_cm * ticc.CM2AU],
            two_M=0,
            lmax=2,
            potential=pes,
            reduced_mass=ticc.reduced_mass(mass1=m_Ar, mass2=m_H + m_F),
            channel=ticc.ChannelSpec(E_Y_cut=2000.0 * ticc.CM2AU),
            boundaries=(4.5, 6.5, 8.0, 12.0),
            half_steps=(0.05, 0.08, 0.10),
            n_theta=16,
            electric_strength_unit="kV/cm",
        )


if __name__ == "__main__":
    pp = ticc.postprocess
    result = run(field_kv_cm=50.0, energy_cm=300.0)

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))

    # Save the S matrix with outgoing rows and incoming columns.
    S = result.Smat[0]
    output = ROOT / "results/smatrix.csv"
    output.parent.mkdir(exist_ok=True)
    ids = result.open_channel_indices[0]
    row, col = np.indices(dimensions=S.shape)
    np.savetxt(
        fname=output,
        X=np.column_stack(tup=(ids[row.ravel()], ids[col.ravel()], S.real.ravel(), S.imag.ravel())),
        delimiter=",",
        header="out_channel,in_channel,S_re,S_im",
        comments="",
        fmt=("%d", "%d", "%.16e", "%.16e"),
    )
    print(f"{ids.size} open channels. Saved {output}")

    # Save a pickle-free S-matrix archive for offline post-processing.
    archive_path = ROOT / "results/smatrix.ptsm"
    pp.save_smatrix(archive_path, result)
    print(f"Saved archive {archive_path}")

    # Post-processing at 50 kV/cm (M = 0).
    initial = {"m_Y": 0, "alpha_Y": 0}
    prob = pp.probability(result, initial=initial, kind="transition")
    ics_iso = pp.ics(result, initial=initial, unit="A2")
    ics_beam = pp.ics(result, initial=initial, incident_angle=(0.0, 0.0), unit="A2")
    theta = np.linspace(0.0, np.pi, 37)
    dcs_res = pp.dcs(
        result,
        initial=initial,
        theta=theta,
        incident_angle=(0.0, 0.0),
        azimuthal_average=True,
        unit="A2/sr",
    )
    k_coll = pp.collision_rate(ics_iso, unit="cm3/s")
    print("\n--- Post-processing (50 kV/cm, 300 cm^-1, M=0) ---")
    print(f"Unitarity sum(P) = {float(np.sum(prob.values[0, :, 0])):.12f}")
    print(f"Total isotropic ICS = {float(ics_iso.total()[0]):.4e} A^2, beam-aligned ICS = {float(ics_beam.total()[0]):.4e} A^2")
    print(f"Elastic DCS(theta=0, 90, 180 deg) = {dcs_res.for_state(initial)[0, [0, 18, -1]]} A^2/sr")
    print(f"Total collision rate K(E) = {float(np.sum(k_coll.values[:, 0])):.4e} cm^3/s")

    # Multi-field scan with pre-computation electric-field filtering.
    scan = run_field_scan()
    ics_scan = pp.ics(scan, initial=initial, field_range=(20.0, 60.0), field_unit="kV/cm", unit="A2")
    print(f"Filtered field scan (20..60 kV/cm): strengths={ics_scan.strengths('kV/cm')} kV/cm, total ICS={ics_scan.total()[:, 0]} A^2")
