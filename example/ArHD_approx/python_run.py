"""Ar + HD coupling approximations."""

from contextlib import closing
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

import pyticc as ticc

INITIAL_STATE = (0, 5)
FINAL_STATE = (0, 2)
ENERGIES_CM = np.geomspace(0.1, 100.0, 31)
JTOT = 5
SYSTEM_PARITY = -1


def state_to_state_probability(
    result: ticc.ScatteringResult | ticc.CoupledStatesResult,
    initial: tuple[int, int],
    final: tuple[int, int],
) -> NDArray[np.float64]:
    r"""
    Sum one inelastic state-to-state probability over angular channels.

    Formula:
        P_fi^{J epsilon}(E) = sum_a sum_b |S_ba^{J epsilon}(E)|^2.

        For exact CC, a and b span the initial and final SF orbital-angular-
        momentum channels l and l'. For CS and NNCC, they span the K and K'
        channels supplied by the K block that owns each incoming channel. The
        ownership rule prevents overlapping NNCC blocks from being counted twice.

    Inputs:
        result: ScatteringResult | CoupledStatesResult - one fixed-J,
            fixed-parity calculation containing n_energy energies
        initial: tuple[int,int] - initial HD state (v,j)
        final: tuple[int,int] - final HD state (v',j') distinct from initial

    Returns:
        probability: NDArray[np.float64] - state-to-state probabilities with
            shape (n_energy,)
    """
    prob = ticc.postprocess.probability(
        result,
        initial={"v": initial[0], "j": initial[1]},
        final={"v": final[0], "j": final[1]},
        kind="transition",
        average_initial=False,
    )
    return prob.values[0, 0]


def run(
    show_report: bool = False,
    return_results: bool = False,
) -> dict[str, NDArray[np.float64]] | tuple[dict[str, NDArray[np.float64]], dict[str, ticc.ScatteringResult | ticc.CoupledStatesResult]]:
    """Compare exact CC, NNCC, and CS state-to-state probabilities for Ar+HD."""
    directory = Path(__file__).resolve().parent
    pes_dir = directory / "pes"

    # Load the potential energy surface.
    with closing(
        thing=ticc.load_fortran_pes(
            sources=[pes_dir / "interaction-PES.f"],
            wrapper=pes_dir / "pyticc_wrapper.f90",
            workdir=pes_dir,
        )
    ) as pes:
        # Load atomic masses in atomic units.
        m_Ar = ticc.element_mass_au(symbol="Ar")
        m_H = ticc.element_mass_au(symbol="H")
        m_D = ticc.element_mass_au(symbol="D")
        m_HD = m_H + m_D

        # Prepare the monomers.
        Ar = ticc.prepare_atom()
        HD = ticc.prepare_Diatom(
            potential=pes.monomer_Y,
            r=(1.5, 4.5),
            n_dvr=100,
            n_podvr=5,
            vmax=0,
            jmax=30,
            mass=ticc.reduced_mass(mass1=m_H, mass2=m_D),
        )
        collision_mass = ticc.reduced_mass(mass1=m_Ar, mass2=m_HD)
        channel = ticc.ChannelSpec(E_Y_cut=25000.0 * ticc.CM2AU)
        methods = (
            ("Exact CC", ticc.Approx.EXACT),
            (r"NNCC ($\Delta=1$)", ticc.Approx.NNCC),
            ("CS", ticc.Approx.CS),
        )
        # Build one system for each coupling approximation.
        systems = {
            label: ticc.build_ScattSystem(
                monomer_X=Ar,
                monomer_Y=HD,
                Jtot=JTOT,
                system_parity=SYSTEM_PARITY,
                channel=channel,
                approx=approx,
                K_delta=1,
                potential=pes,
                reduced_mass=collision_mass,
            )
            for label, approx in methods
        }

        initial_threshold = float(HD.Eint[INITIAL_STATE])
        total_energies = initial_threshold + ENERGIES_CM * ticc.CM2AU

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=next(iter(systems.values())),
            boundaries=(3.0, 6.0, 10.0, 50.0),
            half_steps=(0.01, 0.03, 0.05),
            n_theta=30,
            processes=4,
        )
        propagation = ticc.Propagation()

        probabilities: dict[str, NDArray[np.float64]] = {}
        raw_results: dict[str, ticc.ScatteringResult | ticc.CoupledStatesResult] = {}
        for label, system in systems.items():
            # Propagate and match the scattering solutions.
            result = ticc.solve(problem=system, Etot=total_energies, potential_grid=grid, propagation=propagation)
            if show_report:
                print(label)
                if isinstance(result, ticc.CoupledStatesResult):
                    print(ticc.report.k_blocks(blocks=result.blocks))
                else:
                    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
            probabilities[label] = state_to_state_probability(result=result, initial=INITIAL_STATE, final=FINAL_STATE)
            raw_results[label] = result

        if return_results:
            return probabilities, raw_results
        return probabilities


if __name__ == "__main__":
    pp = ticc.postprocess
    result, raw_results = run(show_report=True, return_results=True)  # type: ignore[misc]

    # Post-processing summary (single J=5, P=-1 partial wave).
    init_sel = {"v": INITIAL_STATE[0], "j": INITIAL_STATE[1]}
    final_sel = {"v": FINAL_STATE[0], "j": FINAL_STATE[1]}
    print("\n--- Post-processing (collision energy 1..50 cm^-1, J=5, P=-1) ---")
    ics_by_method = {}
    for label, raw in raw_results.items():
        ics_res = pp.ics(
            raw,
            initial=init_sel,
            final=final_sel,
            energy_range=(1.0, 50.0),
            energy_unit="cm-1",
            energy_scope="collision",
            unit="A2",
        )
        ics_by_method[label] = ics_res
        print(f"{label}: {ics_res.collision_energies('cm-1').size} energies, ICS min={ics_res.values.min():.4e}, max={ics_res.values.max():.4e} A^2")

    # Exact CC DCS at one selected collision energy (CS/NNCC DCS is intentionally unsupported).
    exact_res = raw_results["Exact CC"]
    theta = np.linspace(0.0, np.pi, 37)
    dcs_res = pp.dcs(exact_res, initial=init_sel, final=final_sel, theta=theta, energy_indices=[15], unit="A2/sr")
    e_sel_cm = float(dcs_res.collision_energies("cm-1")[0])
    print(
        f"Exact CC DCS at E_col={e_sel_cm:.3f} cm^-1: "
        f"theta=0: {dcs_res.values[0, 0, 0]:.4e}, "
        f"90 deg: {dcs_res.values[0, 0, 18]:.4e}, "
        f"180 deg: {dcs_res.values[0, 0, -1]:.4e} A^2/sr"
    )

    # Collision rate K(E) and thermal rate k(T) from the J=5, P=-1 partial-wave ICS.
    ics_exact = ics_by_method["Exact CC"]
    k_coll = pp.collision_rate(ics_exact, unit="cm3/s")
    k_therm = pp.rate(ics_exact, temperatures=[10.0, 30.0, 50.0], unit="cm3/s")
    print(f"Exact CC K(E) range: [{k_coll.values.min():.4e}, {k_coll.values.max():.4e}] cm^3/s")
    for temp_K, rate_val in zip(k_therm.temperatures_K, k_therm.values[0], strict=True):
        print(f"  k(T={temp_K:.1f} K) = {rate_val:.4e} cm^3/s (single J=5, P=-1)")

    # Plot the three coupling methods on the same energy axis.
    figure, axes = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    for label, values in result.items():
        axes.plot(ENERGIES_CM, values, marker="o", label=label)
    axes.set_xscale("log")
    axes.set(xlabel=r"Collision energy / cm$^{-1}$", ylabel=rf"$P_{{{FINAL_STATE}\leftarrow{INITIAL_STATE}}}$")
    axes.set_title(r"Ar + HD: $J=5$, total parity $=-1$")
    axes.grid(alpha=0.25)
    axes.legend(frameon=False)
    (Path(__file__).resolve().parent / "results").mkdir(exist_ok=True)
    figure.savefig(Path(__file__).resolve().parent / "results/probability.png", dpi=300)
    plt.close(figure)
