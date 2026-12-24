"""English tensor reference for notebooks and plain Python terminals."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from html import escape
from textwrap import wrap

from .registry import BASES, PAIRS

_MONOMERS = {
    "atom_fs": ("Atom", "Fine structure of a single (l,S) term", "|(l S) j m⟩", "A*dot(l,S)"),
    "hund_a": ("Diatom", "Fine structure in signed Hund case (a) states", "|v j Ω Λ S Σ⟩", "gamma*dot(N,S)"),
    "atom_hfs": ("Atom", "Hyperfine structure with one nucleus", "|(j I) f m⟩", "a*dot(I1,j)"),
    "diatom_hfs": ("Diatom", "Hyperfine structure of FS eigenstates", "|v τ j (I1 I2) I f m ε⟩", "b_F*dot(I2,S)"),
}

# A complete expression in every example lets users paste it into derive().
_EXAMPLES = {
    "atom_fs": [("Spin–orbit", "A*dot(l,S)"), ("Total angular momentum", "B*j**2")],
    "atom_hfs": [("Magnetic dipole", "a*dot(I1,j)"), ("Electric quadrupole tensor", "b*dot(T(2,l,l),Q1)")],
    "hund_a": [
        ("Rotation and distortion", "B*N**2 - D*N**4 + H*N**6"),
        ("Axial spin–orbit", "A*l[0]*S[0]"),
        ("Spin–rotation", "gamma*dot(N,S)"),
        ("Spin–spin", "2*sqrt(6)/3*lambda_ss*T(2,S,S)[0]"),
        ("Λ doubling, P distortion", "-p_D/2*anti(N**2,hc(E(-2)*T(2,N,S)[+2]))"),
    ],
    "diatom_hfs": [
        ("Fermi contact at nucleus 2", "b_F*dot(I2,S)"),
        ("Nuclear spin–rotation", "c*dot(N,I1)"),
        ("Electric quadrupole tensor", "eQ*dot(axis,Q1)"),
    ],
}


def examples(key: str) -> list[tuple[str, str]]:
    """Return named expressions for a registered basis, in display order."""
    if key not in PAIRS:
        return _EXAMPLES[key]
    x, y = PAIRS[key]
    rows = [("Electron spin coupling", "a(R)*dot(S_X,S_Y)"), ("Relative spin–orbit", "xi(R)*dot(L,S_Y)")]
    if (x, y) == ("atom", "diatom"):
        rows.reverse()
        rows.append(("Atomic orbital with molecular spin", "b(R)*dot(l_X,S_Y)"))
    if (x, y) == ("diatom", "diatom"):
        rows.append(("Axis correlation", "v(R)*dot(axis_X,axis_Y)"))
    if key.endswith("_hfs"):
        rows.insert(0, ("Total monomer angular momenta", "a(R)*dot(f_X,f_Y)"))
        rows.append(("Nuclear spin on X with electron spin on Y", "b(R)*dot(I1_X,S_Y)"))
    if key == "atom_diatom_fs":
        rows.append(("Local spin–orbit surface", "g(R,r,theta)*l_Y[0]*S_Y[0]"))
    if PAIRS[key] == ("diatom", "diatom"):
        rows.append(("Electric dipoles", "-sqrt(6)*d(R)*dot(C(2,R),T(2,mu_X,mu_Y))"))
    rows.append(("Electron magnetic dipoles", "-sqrt(6)*d(R)*dot(C(2,R),T(2,S_X,S_Y))"))
    return rows


@dataclass
class _Table:
    title: str
    headings: tuple[str, ...]
    rows: list[tuple[str, ...]]
    code: tuple[int, ...] = (0,)

    def html(self) -> str:
        style = "text-align:left;vertical-align:top;padding:0.4em 0.8em"
        heading = "".join(f'<th scope="col" style="{style}">{escape(label)}</th>' for label in self.headings)
        body = []
        for row in self.rows:
            cells = []
            for i, value in enumerate(row):
                value = escape(value)
                if i in self.code:
                    value = f'<code style="padding:0;margin:0">{value}</code>'
                cells.append(f'<td style="{style}">{value}</td>')
            body.append("<tr>" + "".join(cells) + "</tr>")
        return (
            f'<h4>{escape(self.title)}</h4><div style="overflow-x:auto"><table><thead><tr>{heading}</tr></thead>'
            f"<tbody>{''.join(body)}</tbody></table></div>"
        )

    def plain(self) -> str:
        values = [self.headings, *self.rows]
        widths = [min(max(map(len, col)), 48 if i in self.code else 36) for i, col in enumerate(zip(*values, strict=True))]
        lines = [self.title]
        for index, row in enumerate(values):
            cols = [wrap(text, width, break_on_hyphens=False) for text, width in zip(row, widths, strict=True)]
            for k in range(max(map(len, cols))):
                lines.append("  ".join((c[k] if k < len(c) else "").ljust(w) for c, w in zip(cols, widths, strict=True)).rstrip())
            if index == 0:
                lines.append("  ".join("-" * w for w in widths))
        return "\n".join(lines)


def _overview() -> list[str | _Table]:
    monomers = _Table("Monomer Hamiltonians", ("Basis", "System", "Use", "Example"), [], (0, 3))
    pairs = _Table("Field-free interactions", ("Basis", "X + Y", "Nuclear spin", "Example"), [], (0, 3))
    for public, key in BASES.items():
        if key in PAIRS:
            x, y = PAIRS[key]
            pairs.rows.append((public, f"{x} + {y}", "One or both" if key.endswith("_hfs") else "Neither", examples(key)[0][1]))
        else:
            system, use, _, example = _MONOMERS[key]
            monomers.rows.append((public, system, use, example))
    return [
        "Choose a monomer basis for an internal energy term or a pair basis for an interaction. "
        "FS means fine structure. HFS includes nuclear spin and hyperfine structure.",
        monomers,
        'Axial fields: derive("Electric", "-mu*E*C(1)") or derive("Magnetic", "g*B*Sz"). Pass bound terms as field_terms.',
        "X is the first collision partner and Y the second. S_Y acts on the electron spin of Y. L is the relative orbital angular momentum.",
        pairs,
        "Pair channels have fixed total J and parity. Use HFS even if only one partner includes nuclear spin. DiatomAtom uses the Python API.",
        'Inspect a basis with derive(basis="HundCaseA"). Browse syntax with derive(operators=True).',
        'Try derive(basis="HundCaseA", operator="gamma*dot(N,S)").',
    ]


def _symbols(key: str) -> list[tuple[str, ...]]:
    rows = []
    if key in PAIRS:
        rows.append(("L", "1", "Relative orbital angular momentum of the collision"))
        sides = zip(("_X", "_Y"), PAIRS[key], strict=True)
    else:
        sides = [("", _MONOMERS[key][0].lower())]
    for suffix, kind in sides:
        atom = kind == "atom"
        rows.extend(
            [
                ("S" + suffix, "1", "Electron spin"),
                ("j" + suffix, "1", "Total angular momentum excluding nuclear spin"),
                (
                    "l[0]" if key == "hund_a" else "l" + suffix,
                    "1",
                    "Electronic orbital angular momentum" if atom else "Orbital projection on the bond axis",
                ),
            ]
        )
        if not atom:
            rows.append(("N" + suffix, "1", "Molecular angular momentum excluding electron spin, N = j − S"))
        if key == "hund_a":
            rows.append(("E(d)", "shift", "Change signed Λ by integer d. Use Ω = Λ + Σ."))
        elif not atom:
            rows.append(("axis" + suffix, "2", "Molecular axis tensor"))
        elif key != "atom_fs":
            rows.append((f"T(2,l{suffix},l{suffix})", "2", "Coupled atomic orbital tensor"))
        if key.endswith("_hfs"):
            if suffix:
                rows.append(("f" + suffix, "1", "Total monomer angular momentum including nuclear spin"))
            for site in ("1",) if atom else ("1", "2"):
                rows.extend(
                    [(f"I{site}{suffix}", "1", f"Nuclear spin at site {site}"), (f"Q{site}{suffix}", "2", f"Rank-two spin tensor at site {site}")]
                )
    if key == "diatom_hfs":
        rows.extend(
            [
                ("spin_dipole", "1", "Electron spin dipole"),
                ("spin_dipole_offdiag", "1", "Spin dipole changing Λ"),
                ("quadrupole_offdiag", "2", "Quadrupole tensor changing Λ"),
            ]
        )
    return rows


def _detail(public: str) -> list[str | _Table]:
    key = BASES[public]
    if key in PAIRS:
        x, y = PAIRS[key]
        level = "HFS on one or both partners" if key.endswith("_hfs") else "FS on both partners, without nuclear spin"
        intro = f"X is the {x}, Y the {y}. Use {level}. Couple f_X + f_Y → F, then F + L → J. Use f = j on a partner without nuclear spin."
        limits = (
            "At fixed J and parity, contract equal ranks on X and Y, or L with a vector on either partner. "
            "Only use nuclear tensors on a partner with nuclear spin. Identical partners require exchange symmetry."
        )
        if key == "atom_diatom_fs":
            limits += " Local surfaces support g(R,r,theta) alone or multiplied by l_Y[0]*S_Y[0]."
        if (x, y) == ("diatom", "atom"):
            limits += " Use the Python API for this ordering."
        hook = "interaction_terms"
    else:
        _, use, state, _ = _MONOMERS[key]
        intro = f"{use}. Basis states are {state}."
        limits = {
            "atom_fs": "Hold l and S fixed. Scalar terms are diagonal in j and shift the input levels.",
            "hund_a": "Hold v, j, S and |Λ| fixed. Use signed components before parity adaptation. For orbital l, only l[0] is available.",
            "atom_hfs": "Couple j and I to f at fixed parity. Pair an electronic tensor with a nuclear tensor of equal rank.",
            "diatom_hfs": "Couple I1 and I2 to I, then j and I to f. Use a molecular tensor and a nuclear tensor of equal rank. "
            "Custom monomer HFS terms exclude nuclear exchange selection.",
        }[key]
        hook = "hfs_terms" if key.endswith("_hfs") else "fs_terms"
    labels = {
        "atom_fs": "m is the projection of j. Use l for orbital and S for spin angular momentum.",
        "atom_hfs": "I is the nuclear spin. The states have total angular momentum f and projection m.",
        "hund_a": "v labels vibration. Ω, Λ and Σ are the projections of j, l and S on the bond axis. Use lowercase j in expressions.",
        "diatom_hfs": "v labels vibration, τ labels the FS eigenstate and ε is parity. The projection of f is m.",
    }
    return [
        intro,
        labels.get(key, "A channel is |X f_X, Y f_Y, F K, J M P⟩. K and M are body-fixed and space-fixed projections. P denotes total parity."),
        limits,
        _Table("Available tensors", ("Symbol", "Rank", "Meaning"), _symbols(key)),
        _Table("Ready-to-use expressions", ("Contribution", "Operator"), list(examples(key)), (1,)),
        f'Use derive(basis="{public}", operator="{examples(key)[0][1]}"). Bind coefficients with result.bind(...) and pass the terms to {hook}.',
        f'For compatible operations use derive(basis="{public}", operators=True).',
    ]


def _operations(key: str | None) -> list[str | _Table]:
    rows = [
        ("+  -  *  /", "Scale and add terms. Divide by a nonzero number.", "All"),
        ("sqrt(x)", "Exact square root of a nonnegative number", "All"),
        ("dot(A,B)", "Scalar product of equal ranks", "All"),
        ("A @ B", "Ordered matrix product within the retained block", "All"),
        ("anti(A,B)", "A @ B + B @ A, without a factor of 1/2", "All"),
        ("comm(A,B)", "A @ B − B @ A. A single commutator may violate Hermiticity.", "All"),
        ("dagger(A)", "Hermitian adjoint with reversed factor order", "All"),
        ("hc(A)", "A + dagger(A), without a factor of 1/2", "All"),
    ]
    if key in (None, "atom_fs", "hund_a"):
        rows.append(("j**2, j**4, …", "Repeated vector square. Use a positive even integer up to 32.", "Monomer FS"))
    if key in (None, "hund_a"):
        rows += [
            ("V[q] or T(1,V)[q]", "Spherical component, e.g. S[0]", "HundCaseA"),
            ("T(k,A,B)[q]", "Couple to rank k and select projection q, e.g. T(2,S,S)[0]", "HundCaseA"),
            ("A * B", "Apply components from right to left before projection", "HundCaseA"),
            ("E(d)", "Shift Λ by d, e.g. E(-2)", "HundCaseA"),
        ]
    if key != "atom_fs":
        rows.append(("T(k,A,B) or couple(k,A,B)", "Coupled tensor inside a contraction. Use a supported rank and tensor pair.", "See basis symbols"))
    if key not in PAIRS:
        rows.append(("a", "Real constant or per-v coefficient for a diatom", "Monomers"))
    if key is None or key in PAIRS:
        rows.extend(
            [("a(R)", "Real radial energy coefficient, R in bohr", "Pairs"), ("C(2,R)", "Relative axis tensor in dot(C(2,R),T(2,S_X,S_Y))", "Pairs")]
        )
    if key in (None, "atom_diatom_fs"):
        rows.append(("l_Y[0]*S_Y[0]", "Multiply the local surface by ΛΣ before projection", "AtomDiatom_FS"))
        rows.append(("g(R,r,theta)", "Grid energy alone or times l_Y[0]*S_Y[0]. Lengths in bohr, angles in radians.", "AtomDiatom_FS"))
    return [
        "A and B are operators, V is a vector, k is the rank and q is the signed component. "
        "Use integers k and q with −k ≤ q ≤ k. Symbols are case-sensitive.",
        _Table("Operator notation", ("Input", "Meaning", "Scope"), rows),
        "Use at most one energy coefficient per term. Each independent angular matrix must be real and symmetric. "
        "Coupled ranks obey the triangle rule.",
    ]


def show_guide(public: str | None, operators: bool) -> None:
    """Display the requested reference as notebook tables or aligned terminal text."""
    key = BASES[public] if public else None
    sections = _operations(key) if operators else _overview() if public is None else _detail(public)
    title = public or ("PyTICC operator reference" if operators else "PyTICC tensor bases")
    if operators:
        if key:
            sections.append(_Table("Examples", ("Contribution", "Operator"), list(examples(key)), (1,)))
        else:
            sections.append(
                _Table(
                    "Worked expressions",
                    ("Basis", "Operation", "Operator"),
                    [
                        ("HundCaseA", "Component product", "A*l[0]*S[0]"),
                        ("HundCaseA", "Projected product", "D*(N**2 @ N**2)"),
                        ("HundCaseA", "Shift and adjoint", "-p*hc(E(-2)*T(2,N,S)[+2])"),
                        ("HundCaseA_HFS", "Nuclear quadrupole", "c*dot(axis,Q1)"),
                        ("AtomDiatom_FS", "Radial coupling", "xi(R)*dot(L,S_Y)"),
                        ("DiatomDiatom_HFS", "Total angular momenta", "a(R)*dot(f_X,f_Y)"),
                    ],
                    (0, 2),
                )
            )
            sections.append('Filter by basis with derive(basis="HundCaseA", operators=True).')
    ipython = sys.modules.get("IPython")
    if ipython and getattr(ipython.get_ipython(), "kernel", None) is not None:
        from IPython.display import HTML, display

        body = "".join(part.html() if isinstance(part, _Table) else f"<p>{escape(part)}</p>" for part in sections)
        display(HTML(f"<h3>{escape(title)}</h3>" + body))
    else:
        print(title + "\n\n" + "\n\n".join(part.plain() if isinstance(part, _Table) else part for part in sections))
