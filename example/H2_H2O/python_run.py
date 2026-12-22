"""H2O + H2 scattering with a Cartesian five-atom model potential."""

from pathlib import Path

import numpy as np

import pyticc as ticc

if __package__:
    from .pes.model import hydrogen, interaction, water
else:
    from pes.model import hydrogen, interaction, water


def run(energy_cm: float = 300.0) -> ticc.ScatteringResult:
    """Return the J = 0, positive-parity scattering block."""
    # Load atomic masses in atomic units.
    m_H = ticc.element_mass_au(symbol="H")
    m_O = ticc.element_mass_au(symbol="O")
    masses = (m_H, m_O, m_H)

    # Prepare the triatomic rovibrational basis.
    H2O = ticc.prepare_Triatom(
        potential=water,
        r=((1.2, 2.8), (1.2, 2.8)),
        n_dvr=(24, 24),
        n_podvr=(2, 2),
        vmax=(0, 0),
        masses=masses,
        equilibrium=(1.8, 1.8, np.deg2rad(105.0)),
        embedding="bisector_z",
        n_theta=8,
        j1max=2,
        j2max=1,
        tmax=2,
        exchange_parity=1,
    )

    # Prepare the diatomic basis.
    H2 = ticc.prepare_Diatom(
        potential=hydrogen,
        r=(0.6, 3.2),
        n_dvr=48,
        n_podvr=2,
        vmax=0,
        jmax=2,
        mass=ticc.reduced_mass(mass1=m_H, mass2=m_H),
    )

    # Pass the same atom ordering and embedding to the Cartesian potential.
    pes = ticc.as_triatom_diatom_cartesian_pes(
        cartesian_interaction=interaction,
        masses=(*masses, m_H, m_H),
        embedding=H2O.embedding,
    )

    # Build the scattering system.
    system = ticc.build_ScattSystem(
        monomer_X=H2O,
        monomer_Y=H2,
        Jtot=0,
        system_parity=1,
        potential=pes,
        channel=ticc.ChannelSpec(exchange_parity_Y=1, E_X_cut=500 * ticc.CM2AU),
        reduced_mass=ticc.reduced_mass(mass1=sum(masses), mass2=2 * m_H),
    )

    # Evaluate the potential on the propagation grid.
    grid = ticc.prepare_potential(
        system=system,
        boundaries=(5.5, 8.0, 14.0),
        half_steps=(0.125, 0.3),
        n_beta_X=4,
        n_gamma_X=4,
        n_alpha_Y=4,
        n_beta_Y=4,
    )

    # Propagate and match the scattering solutions.
    return ticc.solve(
        problem=system, Etot=[energy_cm * ticc.CM2AU], potential_grid=grid, propagation=ticc.Propagation()
    )


if __name__ == "__main__":
    result = run()

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    print(ticc.report.smatrix(result=result, energy_indices=0))

    # Save each amplitude with its outgoing and incoming channel indices.
    S = result.Smat[0]
    ids = result.open_channel_indices[0]
    row, col = np.indices(dimensions=S.shape)
    output = Path(__file__).resolve().parent / "results/smatrix.csv"
    output.parent.mkdir(exist_ok=True)
    np.savetxt(
        fname=output,
        X=np.column_stack(tup=(ids[row.ravel()], ids[col.ravel()], S.real.ravel(), S.imag.ravel())),
        delimiter=",",
        header="out_channel,in_channel,S_re,S_im",
        comments="",
        fmt=("%d", "%d", "%.16e", "%.16e"),
    )
    print(f"{ids.size} open channels. Saved {output}")
