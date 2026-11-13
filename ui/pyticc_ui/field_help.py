"""Input formats and meanings for the terminal forms."""

HELP: dict[str, dict[str, tuple[str, str]]] = {
    "project": {
        "name": ("e.g. ArNO_2Pi", "Optional display name. Blank shows 'new project'; this does not name an output directory."),
        "system": ("Choose a collision system", "Required. A/B/C/D denote atoms; AB/CD denote molecules. X is the first monomer and Y the second."),
        "workspace": ("/path/to/calculation", "Required base directory for project files. Enter a path without quotes; relative paths start here."),
    },
    "output": {
        "directory": ("results", "Required output folder, relative to Workspace or absolute. Each run gets its own subdirectory."),
    },
    "pes": {
        "loader": (
            "Choose a PES loader",
            "Required. sources: Fortran files + wrapper; manifest: PES TOML; python: a factory returning a PES object.",
        ),
        "directory": (
            "/path/to/pes",
            "Required folder containing the PES sources and data. Enter a directory, not a source file; relative to Workspace.",
        ),
        "sources": (
            "['surface.f', 'helper.f90']",
            "Required Python list of quoted source filenames. Paths are relative to PES directory; Add... appends a file.",
        ),
        "wrapper": ("pyticc_lambda_wrapper.f90", "Required PyTICC Fortran wrapper file. Path relative to PES directory or absolute; no quotes."),
        "manifest": (
            "pes.toml",
            "Required PES configuration file describing sources and wrapper. Path relative to PES directory or absolute; no quotes.",
        ),
        "workdir": (
            "Automatic: PES directory",
            "Folder where the PES reads its runtime data, e.g. parm-3d.in for ArNO. Blank or . uses PES directory; data selects its data/ subfolder.",
        ),
        "representation": (
            "Choose a PES representation",
            "Required. scalar: one surface; diabatic: electronic-state matrix; lambda: signed-Lambda surfaces; total: reactive three-atom PES.",
        ),
        "lapack": (
            "False (no extra request)",
            "True requests LAPACK linkage for PES linear-algebra routines. Blank/False adds no request; a manifest may also enable it.",
        ),
        "n_state": ("integer, e.g. 2", "Required positive number of diabatic electronic states; must match the PES matrix dimension."),
        "factory": (
            "model.py:make_pes",
            "Required module:function or file.py:function. File paths are relative to Workspace or absolute; no quotes.",
        ),
        "kwargs": (
            "{} or {'parameter': value}",
            "Optional Python dictionary passed to the PES factory. Blank means no extra arguments; quote dictionary keys.",
        ),
        "data_files": (
            "[] or ['data/coefficients.dat']",
            "Optional Python list of extra PES dependencies, relative to Workspace or absolute. Blank or [] means none.",
        ),
    },
    "monomer": {
        "label": ("e.g. NO", "Optional report label. Blank builds a name from Ordered elements; X/Y still identifies the collision partner."),
        "elements": (
            "Select each atom in order",
            "Required ordered atoms. For NO choose N then O; custom isotope labels need explicit masses in that order.",
        ),
        "masses_amu": (
            "Automatic from selected elements",
            "Optional list in amu, e.g. [14.003074, 15.994915]. Blank uses the built-in element masses.",
        ),
        "reuse_X": (
            "False (prepare Y separately)",
            "True reuses X's prepared basis for identical species. Ordered atoms and masses must match; blank means False.",
        ),
        "potential": (
            "Automatic from PES",
            "Blank uses this molecule's isolated potential from the PES. Override with pes.monomer_Y or module:function.",
        ),
        "r": ("(r_min, r_max)", "Required lower and upper bond-length bounds in bohr, e.g. (1.7, 3.2)."),
        "n_dvr": ("integer, e.g. 80", "Required positive number of primitive radial DVR points. Increase it to check radial-basis convergence."),
        "n_podvr": (
            "integer, e.g. 5",
            "Required positive number of contracted radial PODVR points; no larger than n_dvr. This is a count, not an index.",
        ),
        "vmax": ("integer, e.g. 0", "Required largest vibrational quantum number, starting at 0. 0 keeps v=0; vmax must be smaller than n_podvr."),
        "jmax": ("integer, e.g. 4", "Required largest rotational angular momentum j, in units of hbar. Includes allowed j=0 through jmax."),
        "two_jmax": ("integer, e.g. 5 for NO", "Required maximum 2j. For NO, 5 includes j=1/2, 3/2, 5/2; it must match the electronic-spin parity."),
        "two_lambda_abs": (
            "0: Sigma; 2: Pi; 4: Delta",
            "Required twice the absolute electronic orbital projection |Lambda|. Enter 2 for NO's Pi state.",
        ),
        "two_S": ("integer: 0, 1, 2, ...", "Required twice the electronic spin S. Singlet: 0; doublet such as NO: 1; triplet: 2."),
        "reflection_parity": ("+1 (Sigma+)", "Blank means +1. For Sigma states use +1 or -1; this parameter is ignored for Pi/Delta states."),
        "constants": (
            "constants.csv or {'unit': 'cm-1', 'B': 2.0}",
            "Required FS constants: CSV header v,constant,value,unit, or a Python dictionary. Paths use Workspace; dictionary unit defaults to cm-1.",
        ),
        "two_L": ("integer: 0, 2, 4, ...", "Required twice the atomic orbital angular momentum L. S term: 0; P term: 2; D term: 4."),
        "atom_parity": ("+1 or -1", "Required electronic inversion parity of the atom: +1 even or -1 odd. This is not the collision-system parity."),
        "two_j_levels": ("(0, 2, 4)", "Required tuple of retained atomic 2j values, e.g. (0, 2, 4) for a 3P term. A one-level tuple is (0,)."),
        "level_energies": (
            "(0.0, 100.0, 200.0)",
            "Required atomic energies in Level energy unit, in the same order as Retained 2j levels. One value per level.",
        ),
        "level_unit": ("cm-1, au or MHz", "Required unit for atomic level energies and a numeric atomic Energy zero. au means Hartree."),
        "n_state": ("integer, e.g. 2", "Required number of electronic states; must match the diabatic monomer and interaction PES."),
        "equilibrium": (
            "(r1_eq, r2_eq, theta_eq)",
            "Required equilibrium radial coordinates and bend angle, in bohr, bohr, radians; e.g. (1.8, 1.8, 1.82).",
        ),
        "n_theta": ("integer, e.g. 16", "Required number of bending-angle Gauss-Legendre points for the triatomic monomer."),
        "j1max": ("integer, e.g. 8", "Required maximum bending angular momentum j1 for the triatomic monomer, starting at 0."),
        "j2max": ("integer, e.g. 4", "Required maximum overall rotational angular momentum j2 of the triatomic monomer, starting at 0."),
        "tmax": (
            "integer, e.g. 5",
            "Required largest contracted triatomic state index t. 0 retains only the lowest state; indices run from 0 to tmax.",
        ),
        "parity_block_sign": (
            "+1 or -1",
            "Required triatomic basis block epsilon*(-1)^J. epsilon is the monomer inversion parity; this is not total system parity.",
        ),
        "exchange_parity": (
            "0, +1 or -1",
            "Required triatomic end-atom exchange symmetry. 0: distinct end atoms (ABC); +/-1: selected A2B exchange block.",
        ),
        "matching_tolerance": (
            "positive Hartree, e.g. 1e-8",
            "Required maximum energy mismatch when matching K=0 and K=1 triatomic contracted states, in Hartree.",
        ),
        "Kmax": (
            "None or integer >= 0",
            "Required: None keeps all available triatomic K; 0 builds a K=0-only basis. An integer sets the maximum retained K.",
        ),
        "response": (
            "electric_response.csv",
            "Required electric-response CSV: r,mu_z,alpha_xx,alpha_zz,beta_zzz,beta_xxz. All columns use atomic units; path uses Workspace.",
        ),
        "electric_strength": (
            "number in atomic units",
            "Required electric-field strength along the space-fixed axis, in atomic units. 0 gives the zero-field limit.",
        ),
        "M": ("integer, e.g. 0", "Required total space-fixed angular-momentum projection on the field axis. Use the same M in Channels."),
        "lmax": (
            "integer, e.g. 5",
            "Required maximum end-over-end orbital angular momentum l used to select dressed monomer projections. Match Channels.",
        ),
        "scaled_r_step": (
            "positive bohr, e.g. 0.01",
            "Required scan spacing in bohr for bracketing the optional Delves asymptotic minimum. Used only with energy zero minimum.",
        ),
        "scaled_r_scan_max": ("positive bohr, e.g. 10.0", "Required upper radial search boundary in bohr for the optional Delves minimum scan."),
        "nuclear_spins": (
            "(2*s1, 2*s2), e.g. (2, 0)",
            "Required twice each isotope's nuclear spin, in atom order. 14N16O: (2, 0); a spin-zero nucleus is 0.",
        ),
        "two_f_values": (
            "None or (1, 3, 5)",
            "Required: None keeps every allowed hyperfine f. Otherwise enter a tuple of retained 2f values; f couples j to total nuclear spin.",
        ),
        "nuclear_exchange": (
            "0, +1 or -1",
            "Required: 0 disables nuclear exchange selection. +/-1 selects epsilon*(-1)^(s1+s2-I); ground-state H2 uses -1.",
        ),
        "hfs_constants": (
            "hyperfine.csv",
            "Required CSV header v,nucleus,constant,value,unit. nucleus is 1, 2 or pair; path relative to Workspace or absolute.",
        ),
        "extra": (
            "{} or {'parameter': value}",
            "Optional Python dictionary of extra monomer API arguments. Blank means {}; dedicated fields take their own arguments.",
        ),
    },
    "channels": {
        "J": (
            "number, e.g. 0 or 0.5",
            "Required total collision angular momentum J in units of hbar. Fine/hyperfine systems allow half-integers; enter J, not 2J.",
        ),
        "system_parity": ("Choose +1 or -1", "Required total inversion parity of the collision system: +1 even or -1 odd."),
        "E_X_cut": ("Unlimited", "Blank keeps every prepared X level; a finite maximum is in cm-1 relative to X's monomer energy zero."),
        "E_Y_cut": ("Unlimited", "Blank keeps every prepared Y level; a finite maximum is in cm-1 relative to Y's monomer energy zero."),
        "K_cut": (
            "All allowed K",
            "Blank keeps all allowed helicities K. An integer >= 0 sets the maximum retained projection on the intermolecular axis.",
        ),
        "two_K_cut": ("All allowed K", "Blank keeps all allowed K. An integer >= 0 sets the maximum 2K; enter twice the physical helicity."),
        "vmin_X": (
            "0 or (0, 0)",
            "Required lowest retained vibrational v of X. 0 starts at the ground state; a tuple gives one value per diabatic state.",
        ),
        "vmin_Y": (
            "0 or (0, 0)",
            "Required lowest retained vibrational v of Y. 0 starts at the ground state; a tuple gives one value per diabatic state.",
        ),
        "exchange_parity_X": (
            "0, +1 or -1",
            "Required X rotational exchange selection: 0 all j, +1 even j, -1 odd j. A tuple sets one value per diabatic state.",
        ),
        "exchange_parity_Y": (
            "0, +1 or -1",
            "Required Y rotational exchange selection: 0 all j, +1 even j, -1 odd j. Delves uses this for arrangement diatom j.",
        ),
        "approx": (
            "Choose exact, cs or nncc",
            "Required. exact: full coupled channels; cs: independent K blocks; nncc: neighboring K blocks coupled within K_delta.",
        ),
        "K_delta": (
            "positive integer, e.g. 1",
            "Required NNCC neighbor range: retain couplings with |K-K'| <= K_delta. 1 includes adjacent K blocks.",
        ),
        "molecule_exchange": (
            "0, +1 or -1",
            "Required complete-molecule exchange block: 0 disables it; +/-1 selects a symmetry block and requires identical X/Y using one basis.",
        ),
        "magnetic_dipole_coefficient": (
            "0 or C_dd (Hartree bohr^3)",
            "Required electron-spin magnetic dipole coefficient C_dd in Hartree bohr^3. 0 disables this interaction.",
        ),
        "reduced_mass_amu": (
            "Automatic from monomer masses",
            "Optional collision reduced mass in amu, not individual atom masses. Blank or None calculates it from X/Y total masses.",
        ),
        "M": ("integer, e.g. 0", "Required conserved projection on the space-fixed electric-field axis. Must match M used to prepare the monomer."),
        "lmax": (
            "integer, e.g. 5",
            "Required maximum end-over-end orbital angular momentum l. Use the same cutoff as the electric monomer preparation.",
        ),
        "jmax": ("integer, e.g. 4", "Required largest arrangement-diatom rotational j for the Delves asymptotic basis."),
        "extra": (
            "{} or {'parameter': value}",
            "Optional Python dictionary of extra system API arguments. Blank means {}; do not duplicate dedicated field names.",
        ),
    },
    "grid": {
        "boundaries": (
            "(R_start, R_break, R_end)",
            "Required increasing boundaries in bohr, e.g. (4.0, 7.0, 40.0). N intervals require N+1 boundaries.",
        ),
        "half_steps": (
            "(h1, h2, ...)",
            "Required one positive half-step per radial interval, in bohr. Full sector width = 2*h; one interval uses (0.1,).",
        ),
        "source": (
            "Choose generate or read",
            "Required. generate evaluates the PES; read loads a saved grid compatible with the current PES, basis and quadrature.",
        ),
        "processes": (
            "positive integer, e.g. 1",
            "Required worker count for radial PES evaluation. 1 is serial; atomic fine-structure PESs currently require 1.",
        ),
        "directory": (
            "grid",
            "Required grid cache folder, relative to Workspace or absolute. For read, select the cache root or a saved generation folder.",
        ),
        "save": (
            "Choose True or False",
            "Required when generating: True writes the reusable potential grid to its directory; False keeps it only for this run.",
        ),
    },
    "quadrature": {
        "n_theta": (
            "positive integer, e.g. 20",
            "Required polar-angle quadrature order for the molecular axis relative to the separation axis. Check angular convergence.",
        ),
        "n_theta_X": ("positive integer, e.g. 15", "Required polar-angle quadrature order for monomer X relative to the intermolecular axis."),
        "n_theta_Y": ("positive integer, e.g. 15", "Required polar-angle quadrature order for monomer Y relative to the intermolecular axis."),
        "n_phi": ("positive integer, e.g. 12", "Required dihedral/relative-azimuth quadrature order for the monomer orientations."),
        "n_theta_1": (
            "None or positive integer",
            "Required: None reuses the triatomic monomer's bending quadrature. An integer supplies a new internal-bend quadrature order.",
        ),
        "n_theta_2": ("positive integer, e.g. 16", "Required external polar-angle quadrature order for the atom-triatom arrangement."),
        "n_theta_r": (
            "positive integer, e.g. 16",
            "Required molecular-axis polar-angle quadrature order relative to the space-fixed electric-field axis.",
        ),
        "n_theta_R": (
            "positive integer, e.g. 16",
            "Required intermolecular-axis polar-angle quadrature order relative to the space-fixed electric-field axis.",
        ),
        "n_delta": ("positive integer, e.g. 16", "Required quadrature order for the relative azimuth of the molecular and intermolecular axes."),
        "delta_symmetry": ("Choose True or False", "Required. True uses the paired half-interval azimuth rule; False uses the full periodic rule."),
    },
    "energy": {
        "kind": (
            "Choose collision or total",
            "Required. collision is kinetic energy above an entrance threshold; total uses the channel basis energy zero.",
        ),
        "unit": (
            "Choose an energy unit",
            "Required unit of every entered or generated energy. au = Hartree; cm-1 = wavenumber; frequency units are converted via h*nu.",
        ),
        "source": (
            "Choose values, python or file",
            "Required. values: enter a list; python: click Python... to generate many values; file: read a one-column TXT or NPY array.",
        ),
        "values": (
            "[10.0, 14.0, 18.0]",
            "Required nonempty Python list or tuple in Energy unit. Collision energies must be >= 0; all values must be finite.",
        ),
        "file": (
            "energies.txt or energies.npy",
            "Required path relative to Workspace or absolute. Text: one number per line; NPY: a one-dimensional numeric array in Energy unit.",
        ),
        "reference": (
            "Choose lowest or selected",
            "Required. lowest uses the lowest prepared monomer pair; selected uses Select entrance... after building channels.",
        ),
    },
    "propagation": {
        "mode": (
            "Choose inelastic or capture",
            "Required inner boundary: inelastic reflects flux for scattering; capture absorbs inward flux for capture probabilities.",
        ),
        "device": (
            "Choose auto, cpu or gpu",
            "Required device request. auto lets PyTICC choose; cpu uses the CPU; gpu requires a supported GPU backend.",
        ),
        "memory_mb": (
            "positive MiB, e.g. 512.0",
            "Required target transient-memory budget in MiB (1024^2 bytes). Controls propagation windows; this is not a total-process memory cap.",
        ),
    },
}

TRIATOM_HELP = {
    "n_dvr": ("(n1, n2), e.g. (24, 24)", "Required pair of primitive radial DVR point counts, one each for r1 and r2."),
    "n_podvr": ("(n1, n2), e.g. (2, 2)", "Required pair of contracted PODVR counts, one each for r1 and r2; each must not exceed its n_dvr."),
    "vmax": (
        "(v1_max, v2_max), e.g. (0, 0)",
        "Required pair of maximum reference vibrational indices for r1 and r2; each starts at 0 and is smaller than its n_podvr.",
    ),
}

DIABATIC_HELP = {
    "n_podvr": ("5 or (5, 5)", "Required contracted PODVR count: one integer for every electronic state, or a tuple with one count per state."),
    "vmax": (
        "0 or (0, 0)",
        "Required largest vibrational index: one integer for every electronic state, or a tuple with one maximum per state. 0 keeps v=0.",
    ),
}


def field_help(section: str, key: str, kind: str, system: str) -> tuple[str, str]:
    """Return the input-format placeholder and physical/file meaning for a field.

    Inputs:
        section, key: str - project field address.
        kind: str - selected monomer type, or empty outside monomer forms.
        system: str - collision-system identifier.
    Returns:
        placeholder, hint: tuple[str, str] - English input format and inline help.
    """
    if section.startswith("monomer_"):
        if kind == "Triatom" and key in TRIATOM_HELP:
            return TRIATOM_HELP[key]
        if kind == "Diabatic diatom" and key in DIABATIC_HELP:
            return DIABATIC_HELP[key]
        section = "monomer"
    if section == "grid" and key == "boundaries" and system == "A+BC_Delves":
        return (
            "('rho_min', rho_end)",
            "Required increasing hyperradial boundaries in bohr. Quoted 'rho_min' uses the prepared basis minimum; e.g. ('rho_min', 12.0).",
        )
    return HELP.get(section, {}).get(key, ("", ""))
