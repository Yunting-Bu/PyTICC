from pathlib import Path

import numpy as np

import pyticc as ticc


def main() -> None:
    pes_dir = Path(__file__).with_name("pes")
    pes = ticc.load_fortran_pes(
        [pes_dir / "interaction-PES.f"],
        pes_dir / "pyticc_wrapper.f90",
        workdir=pes_dir,
    )

    monomer_HF = pes.monomer_Y

    mass_Ar, mass_H, mass_F = ticc.element_masses_au("Ar", "H", "F")
    mass_HF = mass_H + mass_F
    reduced_mass_HF = ticc.reduced_mass(mass_H, mass_F)
    reduced_mass_ArHF = ticc.reduced_mass(mass_Ar, mass_HF)

    diatom_HF = ticc.prepare_Diatom(
        monomer_HF,
        r=(1.5, 4.5),
        n_dvr=100,
        n_podvr=5,
        vmax=4,
        jmax=40,
        mass=reduced_mass_HF,
    )
    total_energies = np.array([14272.6580, 14372.6580, 14472.6580]) * ticc.CM2AU

    system = ticc.build_ScattSystem(
        ticc.AtomSpec(),
        diatom_HF,
        Jtot=0,
        system_parity=1,
        channel=ticc.ChannelSpec(E_Y_cut=20000000.0 * ticc.CM2AU, K_cut=None),
        potential=pes,
        reduced_mass=reduced_mass_ArHF,
    )
    potential_grid = ticc.prepare_potential(
        system,
        (4.5, 6.5, 10.0, 25.0),
        (0.005, 0.01, 0.05),
        n_theta=45,
        processes=8,
    )
    result = ticc.solve(
        system,
        total_energies,
        potential_grid,
        ticc.Propagation(),
    )
    print("\nChannels:")
    print(ticc.report.channels(result.basis))
    print("\nOpen/closed channels: ")
    print(ticc.report.open_closed(result.basis, result.Etot))
    print("\nEvj: ")
    print(ticc.report.rovib_levels(diatom_HF))
    print("\nS-matrix: ")
    # print(ticc.report.smatrix(result))


if __name__ == "__main__":
    main()
