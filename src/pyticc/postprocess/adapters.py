"""Unified adapters mapping PyTICC live and archived scattering results to block views."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.channel import ChannelBasis
from pyticc.match.delves import DelvesAsymptoticBasis
from pyticc.postprocess.schema import BlockKey, StateFieldValue, StateKey
from pyticc.result import CoupledStatesResult, ReactiveScatteringResult, ScatteringResult
from pyticc.scattering.scan import FieldScanResult
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.spin.magnetic_channel import SpinMagneticChannelBasis

Representation = Literal["field_free_exact", "coupled_states", "electric_sf", "magnetic_sf", "delves"]
FIELD_SF_REPRESENTATIONS = frozenset(("electric_sf", "magnetic_sf"))


@dataclass(frozen=True)
class NormalizedChannel:
    """Representation-independent metadata for one scattering channel."""

    state: StateKey
    E_int: float
    two_fXY: int | None = None
    two_K: int | None = None
    monomer_parity: int | None = None
    l: int | None = None  # noqa: E741
    m_l: int | None = None
    arrangement: int | None = None
    j_rot: int | None = None


@dataclass(frozen=True)
class NormalizedKBlock:
    """Matched CS or NNCC propagation block in normalized form."""

    center_K: float
    K_values: tuple[float, ...]
    channel_indices: tuple[int, ...]
    owned_channel_indices: tuple[int, ...]
    open_channel_indices: tuple[NDArray[np.int64], ...]
    Smat_BF: tuple[NDArray[np.complex128], ...]


@dataclass(frozen=True)
class NormalizedBlock:
    """One conserved scattering block across any supported PyTICC system."""

    representation: Representation
    block_key: BlockKey
    channels: tuple[NormalizedChannel, ...]
    Etot: NDArray[np.float64]
    reduced_mass: float | None = None
    mass: tuple[float, float, float] | None = None
    L: NDArray[np.float64] | None = None
    asymptotic_transform: NDArray[np.float64] | None = None
    open_channel_indices: tuple[NDArray[np.int64], ...] = ()
    Smat: tuple[NDArray[np.complex128], ...] = ()
    approx: str | None = None
    k_blocks: tuple[NormalizedKBlock, ...] = ()
    reflection_source_channels: tuple[NormalizedChannel, ...] | None = None
    reflection_transform: NDArray[np.float64] | None = None
    energy_zero: float = 0.0

    @property
    def arrangement_reduced_masses(self) -> tuple[float, float, float] | None:
        if self.mass is None:
            return None
        mA, mB, mC = self.mass
        total = mA + mB + mC
        return (mA * (mB + mC) / total, mB * (mC + mA) / total, mC * (mA + mB) / total)

    def reduced_mass_for_state(self, state: StateKey) -> float | None:
        if self.representation == "delves":
            arr_masses = self.arrangement_reduced_masses
            if arr_masses is None:
                return None
            arrangement = int(state.get("a"))  # type: ignore[arg-type]
            return arr_masses[arrangement - 1]
        return self.reduced_mass


@dataclass(frozen=True)
class ArchivedFieldScan:
    """Lightweight archived multi-field scan loaded from disk without Y matrices."""

    strengths_au: tuple[float, ...]
    energies: NDArray[np.float64]
    blocks_by_field: tuple[tuple[NormalizedBlock, ...], ...]
    energy_mode: str = "total"
    energy_zeros: tuple[float, ...] = ()
    reduced_mass: float | None = None
    field_kind: str = "electric"
    field_unit: str = "au"


@dataclass(frozen=True)
class NormalizedDataset:
    """Normalized collection of scattering blocks or aligned field scans."""

    representation: Representation
    is_field_scan: bool
    blocks: tuple[NormalizedBlock, ...]
    strengths_au: NDArray[np.float64] | None = None
    blocks_by_field: tuple[tuple[NormalizedBlock, ...], ...] = ()
    energy_mode: str = "total"
    requested_energies: NDArray[np.float64] | None = None
    molecule_exchange: int = 0

    def all_states(self) -> tuple[StateKey, ...]:
        seen: dict[StateKey, None] = {}
        source = [b for group in self.blocks_by_field for b in group] if self.is_field_scan else self.blocks
        for block in source:
            for ch in block.channels:
                seen.setdefault(ch.state, None)
            if block.reflection_source_channels is not None:
                for ch in block.reflection_source_channels:
                    seen.setdefault(ch.state, None)
        return tuple(seen.keys())


def _closed_shell_state(basis: ChannelBasis, mis_X, mis_Y, threshold: float) -> StateKey:
    items: list[tuple[str, StateFieldValue]] = []
    if mis_X.electronic_state is not None:
        items.append(("electronic_state_X", int(mis_X.electronic_state)))
    if mis_X.v is not None:
        items.append(("v_X", int(mis_X.v)))
    if mis_X.t is not None:
        items.append(("t_X", int(mis_X.t)))
    items.append(("j_X", int(mis_X.j)))
    if mis_Y.electronic_state is not None:
        items.append(("electronic_state_Y", int(mis_Y.electronic_state)))
    if mis_Y.v is not None:
        items.append(("v_Y", int(mis_Y.v)))
    if mis_Y.t is not None:
        items.append(("t_Y", int(mis_Y.t)))
    items.append(("j_Y", int(mis_Y.j)))
    identical = False
    if basis.molecule_exchange:
        identical = (mis_X.electronic_state, mis_X.v, mis_X.t, mis_X.j) == (mis_Y.electronic_state, mis_Y.v, mis_Y.t, mis_Y.j)
    degeneracy = (2 * int(mis_X.j) + 1) * (2 * int(mis_Y.j) + 1)
    return StateKey(
        kind="closed_shell",
        fields=tuple(sorted(items)),
        degeneracy=degeneracy,
        threshold=float(threshold),
        identical_pair=identical,
    )


def _closed_shell_channels(basis: ChannelBasis) -> tuple[NormalizedChannel, ...]:
    channels: list[NormalizedChannel] = []
    for ch in basis.channels:
        state = _closed_shell_state(basis, ch.mis_X, ch.mis_Y, ch.E_int)
        monomer_parity = basis.state_parity(ch.mis_X) * basis.state_parity(ch.mis_Y)
        channels.append(
            NormalizedChannel(
                state=state,
                E_int=float(ch.E_int),
                two_fXY=2 * int(ch.j_couple),
                two_K=2 * int(ch.K),
                monomer_parity=int(monomer_parity),
            )
        )
    return tuple(channels)


def _spin_channels(basis: SpinChannelBasis) -> tuple[NormalizedChannel, ...]:
    channels: list[NormalizedChannel] = []
    for ch in basis.channels:
        blk_X = basis.monomer_X.blocks[ch.block_X]
        blk_Y = basis.monomer_Y.blocks[ch.block_Y]
        items: list[tuple[str, StateFieldValue]] = []
        if basis.monomer_X.is_diatom and blk_X.v is not None:
            items.append(("v_X", int(blk_X.v)))
        items.extend(
            [
                ("two_f_X", int(blk_X.two_f)),
                ("tau_X", int(ch.tau_X)),
                ("parity_X", int(blk_X.parity)),
            ]
        )
        if basis.monomer_Y.is_diatom and blk_Y.v is not None:
            items.append(("v_Y", int(blk_Y.v)))
        items.extend(
            [
                ("two_f_Y", int(blk_Y.two_f)),
                ("tau_Y", int(ch.tau_Y)),
                ("parity_Y", int(blk_Y.parity)),
            ]
        )
        identical = bool(basis.molecule_exchange and (ch.block_X, ch.tau_X) == (ch.block_Y, ch.tau_Y))
        degeneracy = (int(blk_X.two_f) + 1) * (int(blk_Y.two_f) + 1)
        state = StateKey(
            kind="spin",
            fields=tuple(sorted(items)),
            degeneracy=degeneracy,
            threshold=float(ch.E_int),
            identical_pair=identical,
        )
        channels.append(
            NormalizedChannel(
                state=state,
                E_int=float(ch.E_int),
                two_fXY=int(ch.two_fXY),
                two_K=int(ch.two_K),
                monomer_parity=int(blk_X.parity * blk_Y.parity),
            )
        )
    return tuple(channels)


def _electric_channels(basis: FSElectricChannelBasis) -> tuple[NormalizedChannel, ...]:
    channels: list[NormalizedChannel] = []
    eta = basis.molecule_exchange
    for ch in basis.channels:
        items: tuple[tuple[str, StateFieldValue], ...] = (
            ("alpha_X", int(ch.alpha_X)),
            ("alpha_Y", int(ch.alpha_Y)),
            ("two_m_X", int(ch.two_m_X)),
            ("two_m_Y", int(ch.two_m_Y)),
        )
        identical = bool(eta and (ch.two_m_X, ch.alpha_X) == (ch.two_m_Y, ch.alpha_Y))
        state = StateKey(
            kind="electric",
            fields=items,
            degeneracy=1,
            threshold=float(ch.E_int),
            identical_pair=identical,
        )
        channels.append(
            NormalizedChannel(
                state=state,
                E_int=float(ch.E_int),
                l=int(ch.l),
                m_l=int(ch.m_l),
            )
        )
    return tuple(channels)


def _magnetic_channels(basis: SpinMagneticChannelBasis) -> tuple[NormalizedChannel, ...]:
    channels: list[NormalizedChannel] = []
    eta = basis.molecule_exchange
    for ch in basis.channels:
        items: tuple[tuple[str, StateFieldValue], ...] = (
            ("alpha_X", int(ch.alpha_X)),
            ("alpha_Y", int(ch.alpha_Y)),
            ("parity_X", int(ch.parity_X)),
            ("parity_Y", int(ch.parity_Y)),
            ("two_m_X", int(ch.two_m_X)),
            ("two_m_Y", int(ch.two_m_Y)),
        )
        identical = bool(eta and (ch.two_m_X, ch.parity_X, ch.alpha_X) == (ch.two_m_Y, ch.parity_Y, ch.alpha_Y))
        state = StateKey(
            kind="magnetic",
            fields=items,
            degeneracy=1,
            threshold=float(ch.E_int),
            identical_pair=identical,
        )
        channels.append(
            NormalizedChannel(
                state=state,
                E_int=float(ch.E_int),
                l=int(ch.l),
                m_l=int(ch.m_l),
            )
        )
    return tuple(channels)


def _delves_channels(basis: DelvesAsymptoticBasis) -> tuple[NormalizedChannel, ...]:
    channels: list[NormalizedChannel] = []
    for (a, v, j, K), energy in zip(basis.qns, basis.energies, strict=True):
        state = StateKey(
            kind="delves",
            fields=(("a", int(a)), ("j", int(j)), ("v", int(v))),
            degeneracy=2 * int(j) + 1,
            threshold=float(energy),
        )
        channels.append(
            NormalizedChannel(
                state=state,
                E_int=float(energy),
                two_fXY=2 * int(j),
                two_K=2 * int(K),
                arrangement=int(a),
                j_rot=int(j),
            )
        )
    return tuple(channels)


def _adapt_single(
    obj: object,
    *,
    reduced_mass_override: float | None = None,
    mass_override: tuple[float, float, float] | None = None,
) -> NormalizedBlock:
    if isinstance(obj, NormalizedBlock):
        rm = reduced_mass_override if reduced_mass_override is not None else obj.reduced_mass
        mm = mass_override if mass_override is not None else obj.mass
        if rm != obj.reduced_mass or mm != obj.mass:
            return replace(obj, reduced_mass=rm, mass=mm)
        return obj

    if isinstance(obj, ScatteringResult):
        rm = float(reduced_mass_override) if reduced_mass_override is not None else obj.reduced_mass
        Etot = np.asarray(obj.Etot, dtype=np.float64)
        open_idx = tuple(np.asarray(idx, dtype=np.int64) for idx in obj.open_channel_indices)
        Smat = tuple(np.asarray(mat, dtype=np.complex128) for mat in obj.Smat)
        basis = obj.basis
        if isinstance(basis, FSElectricChannelBasis):
            channels = _electric_channels(basis)
            ref_src = None
            ref_mat = None
            if basis.reflection is not None:
                ref_src = _electric_channels(basis.reflection.source)
                ref_mat = np.asarray(basis.reflection.transform, dtype=np.float64)
            key = BlockKey(
                two_M=int(basis.two_M),
                molecule_exchange=int(basis.molecule_exchange),
                reflection_symmetry=int(basis.reflection_symmetry),
                electric_strength_au=float(basis.electric_strength),
            )
            return NormalizedBlock(
                representation="electric_sf",
                block_key=key,
                channels=channels,
                Etot=Etot,
                reduced_mass=rm,
                L=np.asarray(obj.L, dtype=np.float64),
                open_channel_indices=open_idx,
                Smat=Smat,
                reflection_source_channels=ref_src,
                reflection_transform=ref_mat,
                energy_zero=float(basis.energy_zero),
            )
        if isinstance(basis, SpinMagneticChannelBasis):
            key = BlockKey(
                two_M=int(basis.two_M),
                system_parity=int(basis.system_parity),
                molecule_exchange=int(basis.molecule_exchange),
                magnetic_strength_au=float(basis.magnetic_strength),
            )
            return NormalizedBlock(
                representation="magnetic_sf",
                block_key=key,
                channels=_magnetic_channels(basis),
                Etot=Etot,
                reduced_mass=rm,
                L=np.asarray(obj.L, dtype=np.float64),
                open_channel_indices=open_idx,
                Smat=Smat,
                energy_zero=float(basis.energy_zero),
            )
        if isinstance(basis, SpinChannelBasis):
            key = BlockKey(
                two_J=int(basis.two_J),
                system_parity=int(basis.system_parity),
                molecule_exchange=int(basis.molecule_exchange),
            )
            return NormalizedBlock(
                representation="field_free_exact",
                block_key=key,
                channels=_spin_channels(basis),
                Etot=Etot,
                reduced_mass=rm,
                L=np.asarray(obj.L, dtype=np.float64),
                asymptotic_transform=np.asarray(obj.asymptotic_transform, dtype=np.float64),
                open_channel_indices=open_idx,
                Smat=Smat,
            )
        if isinstance(basis, ChannelBasis):
            key = BlockKey(
                two_J=2 * int(basis.Jtot),
                system_parity=int(basis.system_parity),
                molecule_exchange=int(basis.molecule_exchange),
            )
            return NormalizedBlock(
                representation="field_free_exact",
                block_key=key,
                channels=_closed_shell_channels(basis),
                Etot=Etot,
                reduced_mass=rm,
                L=np.asarray(obj.L, dtype=np.float64),
                asymptotic_transform=np.asarray(obj.asymptotic_transform, dtype=np.float64),
                open_channel_indices=open_idx,
                Smat=Smat,
            )
        raise TypeError(f"Unsupported ScatteringResult basis type: {type(basis).__name__}")

    if isinstance(obj, CoupledStatesResult):
        rm = float(reduced_mass_override) if reduced_mass_override is not None else obj.reduced_mass
        basis = obj.basis
        if isinstance(basis, SpinChannelBasis):
            channels = _spin_channels(basis)
            two_J = int(basis.two_J)
        elif isinstance(basis, ChannelBasis):
            channels = _closed_shell_channels(basis)
            two_J = 2 * int(basis.Jtot)
        else:
            raise TypeError(f"Unsupported CoupledStatesResult basis type: {type(basis).__name__}")
        key = BlockKey(
            two_J=two_J,
            system_parity=int(basis.system_parity),
            molecule_exchange=int(basis.molecule_exchange),
        )
        k_blocks = tuple(
            NormalizedKBlock(
                center_K=float(kb.block.center_K),
                K_values=tuple(float(k) for k in kb.block.K_values),
                channel_indices=tuple(int(i) for i in kb.block.channel_indices),
                owned_channel_indices=tuple(int(i) for i in kb.block.owned_channel_indices),
                open_channel_indices=tuple(np.asarray(idx, dtype=np.int64) for idx in kb.open_channel_indices),
                Smat_BF=tuple(np.asarray(mat, dtype=np.complex128) for mat in kb.Smat_BF),
            )
            for kb in obj.blocks
        )
        return NormalizedBlock(
            representation="coupled_states",
            block_key=key,
            channels=channels,
            Etot=np.asarray(obj.Etot, dtype=np.float64),
            reduced_mass=rm,
            approx=obj.approx.value,
            k_blocks=k_blocks,
        )

    if isinstance(obj, ReactiveScatteringResult):
        mm = mass_override if mass_override is not None else obj.mass
        if obj.Jtot is None or obj.system_parity is None:
            raise ValueError("ReactiveScatteringResult is missing Jtot or system_parity; re-run with current PyTICC or archive metadata")
        key = BlockKey(
            two_J=2 * int(obj.Jtot),
            system_parity=int(obj.system_parity),
            exchange_parity=int(obj.exchange_parity),
        )
        return NormalizedBlock(
            representation="delves",
            block_key=key,
            channels=_delves_channels(obj.basis),
            Etot=np.asarray(obj.Etot, dtype=np.float64),
            mass=None if mm is None else (float(mm[0]), float(mm[1]), float(mm[2])),
            open_channel_indices=tuple(np.asarray(idx, dtype=np.int64) for idx in obj.open_channel_indices),
            Smat=tuple(np.asarray(mat, dtype=np.complex128) for mat in obj.Smat),
            energy_zero=float(obj.energy_zero),
        )

    raise TypeError(f"Unsupported scattering result type: {type(obj).__name__}")


def _unwrap_items(results: object) -> list[object]:
    if isinstance(
        results,
        ScatteringResult | CoupledStatesResult | ReactiveScatteringResult | FieldScanResult | NormalizedBlock | ArchivedFieldScan,
    ):
        return [results]
    if isinstance(results, Iterable) and not isinstance(results, str | bytes | dict):
        items = list(results)
        if not items:
            raise ValueError("No scattering results were provided")
        return items
    raise TypeError(f"Unsupported results container type: {type(results).__name__}")


def _validate_masses(blocks: Iterable[NormalizedBlock]) -> None:
    """Require consistent physical masses across partial waves and field strengths."""
    reference = None
    for block in blocks:
        reactive = block.representation == "delves"
        values = block.mass if reactive else block.reduced_mass
        if values is None:
            continue
        name = "atomic masses" if reactive else "reduced_mass"
        masses = np.asarray(values, dtype=float)
        if masses.shape != ((3,) if reactive else ()) or not np.all(np.isfinite(masses) & (masses > 0)):
            raise ValueError(f"Expected positive finite {name}, got {values!r}")
        if reference is None:
            reference = masses
        elif not np.allclose(masses, reference, rtol=1e-12, atol=0):
            raise ValueError(f"Inconsistent {name} across scattering blocks: {reference} and {masses}")


def _validate_unique_keys(blocks: tuple[NormalizedBlock, ...]) -> None:
    seen: set[BlockKey] = set()
    for block in blocks:
        if block.block_key in seen:
            raise ValueError(f"Duplicate scattering block provided: {block.block_key}")
        seen.add(block.block_key)


def _validate_energy_alignment(blocks: tuple[NormalizedBlock, ...]) -> None:
    if len(blocks) <= 1:
        return
    ref = blocks[0].Etot
    for block in blocks[1:]:
        if block.Etot.shape != ref.shape or not np.allclose(block.Etot, ref, rtol=1.0e-12, atol=1.0e-14):
            raise ValueError(f"Energy grid mismatch between blocks {blocks[0].block_key} and {block.block_key}")


def _resolve_molecule_exchange(blocks: Iterable[NormalizedBlock]) -> int:
    values = {block.block_key.molecule_exchange for block in blocks}
    if 0 in values and len(values) > 1:
        raise ValueError("Cannot mix molecule-exchange-adapted (eta=+/-1) and unadapted (eta=0) blocks")
    return 0 if 0 in values or not values else 1


def normalize_results(
    results: object,
    *,
    reduced_mass: float | None = None,
    mass: tuple[float, float, float] | None = None,
) -> NormalizedDataset:
    """Convert live or archived PyTICC results into one validated ``NormalizedDataset``."""
    items = _unwrap_items(results)
    scan_items = [item for item in items if isinstance(item, FieldScanResult | ArchivedFieldScan)]
    if scan_items:
        if len(scan_items) != len(items):
            raise ValueError("Cannot mix FieldScanResult objects with non-scan scattering results")
        ref_strengths = np.asarray(scan_items[0].strengths_au, dtype=np.float64)
        n_fields = ref_strengths.size
        energy_mode = scan_items[0].energy_mode
        req_energies = np.asarray(scan_items[0].energies, dtype=np.float64)
        grouped: list[list[NormalizedBlock]] = [[] for _ in range(n_fields)]

        scan_kind = scan_items[0].field_kind
        if scan_kind not in ("electric", "magnetic"):
            raise ValueError(f"Unknown field kind {scan_kind!r}")
        representation: Representation = "magnetic_sf" if scan_kind == "magnetic" else "electric_sf"
        for scan in scan_items:
            if scan.field_kind != scan_kind:
                raise ValueError("Cannot mix electric and magnetic field scans")
            strengths = np.asarray(scan.strengths_au, dtype=np.float64)
            if strengths.shape != ref_strengths.shape or not np.allclose(strengths, ref_strengths, rtol=1.0e-12, atol=1.0e-15):
                raise ValueError("FieldScanResult objects must share identical strengths_au grids")
            if scan.energy_mode != energy_mode:
                raise ValueError("Cannot mix FieldScanResult objects with different energy_mode values")
            if scan.energies.shape != req_energies.shape or not np.allclose(scan.energies, req_energies, rtol=1e-12, atol=1e-14):
                raise ValueError("Field scans must share the requested energy grid")
            field_groups = tuple((point.result,) for point in scan.points) if isinstance(scan, FieldScanResult) else scan.blocks_by_field
            if len(field_groups) != n_fields:
                raise ValueError("Field scan block count does not match strengths_au")
            for f_idx, field_blocks in enumerate(field_groups):
                for block in field_blocks:
                    # A scan's mass is a fallback, not permission to hide a conflicting block.
                    if reduced_mass is None and scan.reduced_mass is not None and block.reduced_mass is not None:
                        if not np.isclose(block.reduced_mass, scan.reduced_mass, rtol=1e-12, atol=0):
                            raise ValueError("Inconsistent reduced_mass between field scan and scattering block")
                    rm = reduced_mass if reduced_mass is not None else scan.reduced_mass
                    adapted = _adapt_single(block, reduced_mass_override=rm)
                    if adapted.representation != representation:
                        raise ValueError(f"Unexpected {adapted.representation} block in a {scan_kind} field scan")
                    grouped[f_idx].append(adapted)

        blocks_by_field = tuple(tuple(group) for group in grouped)
        all_blocks: list[NormalizedBlock] = []
        for group in blocks_by_field:
            _validate_unique_keys(group)
            _validate_energy_alignment(group)
            all_blocks.extend(group)
        if not all_blocks:
            raise ValueError("FieldScanResult contains no scattering blocks")
        _validate_masses(all_blocks)
        exch = _resolve_molecule_exchange(all_blocks)
        return NormalizedDataset(
            representation=representation,
            is_field_scan=True,
            blocks=(),
            strengths_au=ref_strengths,
            blocks_by_field=blocks_by_field,
            energy_mode=energy_mode,
            requested_energies=req_energies,
            molecule_exchange=exch,
        )

    blocks = tuple(_adapt_single(item, reduced_mass_override=reduced_mass, mass_override=mass) for item in items)
    reps = {block.representation for block in blocks}
    if len(reps) > 1:
        raise ValueError(f"Cannot mix incompatible scattering representations: {sorted(reps)}")
    _validate_masses(blocks)
    representation = blocks[0].representation
    if representation in FIELD_SF_REPRESENTATIONS and all(
        (b.block_key.electric_strength_au if representation == "electric_sf" else b.block_key.magnetic_strength_au) is not None for b in blocks
    ):
        strength_attr = "electric_strength_au" if representation == "electric_sf" else "magnetic_strength_au"
        clusters: list[tuple[float, list[NormalizedBlock]]] = []
        for block in blocks:
            strength = float(getattr(block.block_key, strength_attr))  # type: ignore[arg-type]
            matched_idx = next(
                (i for i, (rep_s, _) in enumerate(clusters) if np.isclose(strength, rep_s, rtol=1.0e-12, atol=1.0e-15)),
                None,
            )
            if matched_idx is None:
                clusters.append((strength, [block]))
            else:
                clusters[matched_idx][1].append(block)
        if len(clusters) > 1:
            clusters.sort(key=lambda item: item[0])
            strengths_arr = np.asarray([s for s, _ in clusters], dtype=np.float64)
            blocks_by_field = tuple(tuple(group) for _, group in clusters)
            for group in blocks_by_field:
                _validate_unique_keys(group)
                _validate_energy_alignment(group)
            exch = _resolve_molecule_exchange(blocks)
            return NormalizedDataset(
                representation=representation,
                is_field_scan=True,
                blocks=(),
                strengths_au=strengths_arr,
                blocks_by_field=blocks_by_field,
                energy_mode="total",
                molecule_exchange=exch,
            )
    _validate_unique_keys(blocks)
    _validate_energy_alignment(blocks)
    exch = _resolve_molecule_exchange(blocks)
    return NormalizedDataset(
        representation=representation,
        is_field_scan=False,
        blocks=blocks,
        molecule_exchange=exch,
    )


def slice_block_energies(block: NormalizedBlock, energy_indices: NDArray[np.int64]) -> NormalizedBlock:
    """Slice a ``NormalizedBlock`` down to selected energy indices prior to computation."""
    idx_list = [int(i) for i in energy_indices]
    Etot = block.Etot[energy_indices]
    if block.representation == "coupled_states":
        sliced_k = tuple(
            replace(
                kb,
                open_channel_indices=tuple(kb.open_channel_indices[i] for i in idx_list),
                Smat_BF=tuple(kb.Smat_BF[i] for i in idx_list),
            )
            for kb in block.k_blocks
        )
        return replace(block, Etot=Etot, k_blocks=sliced_k)
    return replace(
        block,
        Etot=Etot,
        open_channel_indices=tuple(block.open_channel_indices[i] for i in idx_list),
        Smat=tuple(block.Smat[i] for i in idx_list),
    )


def recombine_electric_reflection(
    blocks: tuple[NormalizedBlock, ...],
) -> tuple[tuple[NormalizedBlock, ...], tuple[str, ...]]:
    """Recombine M=0 reflection-symmetry blocks (sigma=+/-1) onto their unreflected basis."""
    if not blocks or blocks[0].representation != "electric_sf":
        return blocks, ()
    if not any(block.block_key.reflection_symmetry for block in blocks):
        return blocks, ()

    passthrough: list[NormalizedBlock] = []
    groups: dict[tuple[float | None, int | None, int], list[NormalizedBlock]] = {}
    for block in blocks:
        if block.block_key.reflection_symmetry == 0:
            passthrough.append(block)
        else:
            gkey = (block.block_key.electric_strength_au, block.block_key.two_M, block.block_key.molecule_exchange)
            groups.setdefault(gkey, []).append(block)

    warnings: list[str] = []
    recombined: list[NormalizedBlock] = list(passthrough)
    for (strength, two_M, eta), group in groups.items():
        sigmas = sorted(b.block_key.reflection_symmetry for b in group)
        if set(sigmas) != {-1, 1}:
            warnings.append(
                f"M={0 if two_M is None else two_M / 2:g} reflection recombination has only sigma={sigmas}; "
                "provide both sigma=+1 and sigma=-1 for complete M=0 scattering."
            )
        source_channels = next((b.reflection_source_channels for b in group if b.reflection_source_channels), ())
        Etot = group[0].Etot
        n_src = len(source_channels)
        src_E_int = np.asarray([ch.E_int for ch in source_channels], dtype=np.float64)
        src_L = np.asarray([0.0 if ch.l is None else float(ch.l) for ch in source_channels], dtype=np.float64)
        rm = next((b.reduced_mass for b in group if b.reduced_mass is not None), None)

        open_indices_list: list[NDArray[np.int64]] = []
        Smat_list: list[NDArray[np.complex128]] = []
        for e_idx, energy in enumerate(Etot):
            if n_src == 0:
                open_indices_list.append(np.empty(0, dtype=np.int64))
                Smat_list.append(np.empty((0, 0), dtype=np.complex128))
                continue
            src_open = np.asarray(np.flatnonzero(src_E_int < energy), dtype=np.int64)
            S_total = np.zeros((src_open.size, src_open.size), dtype=np.complex128)
            for block in group:
                if block.reflection_transform is None or block.reflection_transform.size == 0:
                    continue
                ad_open = block.open_channel_indices[e_idx]
                if ad_open.size == 0:
                    continue
                Q_open = block.reflection_transform[np.ix_(src_open, ad_open)]
                S_total += Q_open @ block.Smat[e_idx] @ Q_open.T
            open_indices_list.append(src_open)
            Smat_list.append(S_total)

        new_key = BlockKey(
            two_M=two_M,
            molecule_exchange=eta,
            reflection_symmetry=0,
            electric_strength_au=strength,
        )
        # Check for collision with an existing unreflected M=0 block
        if any(existing.block_key == new_key for existing in passthrough):
            raise ValueError(f"Cannot combine unreflected and reflection-adapted blocks for {new_key}")
        recombined.append(
            NormalizedBlock(
                representation="electric_sf",
                block_key=new_key,
                channels=source_channels,
                Etot=Etot,
                reduced_mass=rm,
                L=src_L,
                open_channel_indices=tuple(open_indices_list),
                Smat=tuple(Smat_list),
                energy_zero=group[0].energy_zero,
            )
        )

    return tuple(recombined), tuple(warnings)


def resolve_exchange_weights(
    blocks: tuple[NormalizedBlock, ...],
    exchange_weights: tuple[float, float] | None,
) -> tuple[dict[int, float], tuple[str, ...]]:
    """Resolve identical-molecule exchange weights (w_plus, w_minus)."""
    present = sorted({block.block_key.molecule_exchange for block in blocks})
    if present == [0] or not present:
        if exchange_weights is not None:
            raise ValueError("exchange_weights can only be specified for molecule-exchange-adapted (eta=+/-1) results")
        return {0: 1.0}, ()

    warnings: list[str] = []
    if exchange_weights is None:
        if set(present) == {-1, 1}:
            return {1: 0.5, -1: 0.5}, ()
        if present == [1]:
            return {1: 1.0}, ("Only molecule_exchange=+1 blocks supplied; using weight (1.0, 0.0).",)
        return {-1: 1.0}, ("Only molecule_exchange=-1 blocks supplied; using weight (0.0, 1.0).",)

    if len(exchange_weights) != 2:
        raise ValueError("exchange_weights must be a 2-tuple (w_plus, w_minus)")
    w_plus, w_minus = float(exchange_weights[0]), float(exchange_weights[1])
    if w_plus < 0.0 or w_minus < 0.0 or not (np.isfinite(w_plus) and np.isfinite(w_minus)):
        raise ValueError(f"exchange_weights must be finite and non-negative, got {exchange_weights!r}")
    if 1 not in present and w_plus > 0.0:
        warnings.append(f"exchange_weights specifies w_plus={w_plus:g}, but no molecule_exchange=+1 blocks were provided.")
    if -1 not in present and w_minus > 0.0:
        warnings.append(f"exchange_weights specifies w_minus={w_minus:g}, but no molecule_exchange=-1 blocks were provided.")
    return {1: w_plus, -1: w_minus}, tuple(warnings)


def check_parity_completeness(blocks: tuple[NormalizedBlock, ...]) -> tuple[str, ...]:
    """Warn if J>0 field-free blocks or magnetic_sf M blocks are missing a system_parity partner."""
    if not blocks:
        return ()
    rep = blocks[0].representation
    if rep == "magnetic_sf":
        by_m: dict[tuple[int, int], set[int]] = {}
        for block in blocks:
            if block.block_key.two_M is None or block.block_key.system_parity is None:
                continue
            by_m.setdefault((block.block_key.molecule_exchange, block.block_key.two_M), set()).add(block.block_key.system_parity)
        warnings: list[str] = []
        for (eta, two_M), parities in sorted(by_m.items()):
            if set(parities) != {-1, 1}:
                m_str = str(two_M // 2) if two_M % 2 == 0 else f"{two_M}/2"
                extra = f", eta={eta:+d}" if eta else ""
                warnings.append(
                    f"Magnetic block M={m_str}{extra} has only system_parity={sorted(parities)}; verify whether both parities are required."
                )
        return tuple(warnings)
    if rep not in ("field_free_exact", "coupled_states", "delves"):
        return ()
    by_key: dict[tuple[int, int, int], set[int]] = {}
    for block in blocks:
        if block.block_key.two_J is None or block.block_key.system_parity is None:
            continue
        key = (block.block_key.molecule_exchange, block.block_key.exchange_parity, block.block_key.two_J)
        by_key.setdefault(key, set()).add(block.block_key.system_parity)
    warnings = []
    for (eta, exch, two_J), parities in sorted(by_key.items()):
        if two_J > 0 and set(parities) != {-1, 1}:
            j_str = str(two_J // 2) if two_J % 2 == 0 else f"{two_J}/2"
            extra = f", eta={eta:+d}" if eta else (f", exch={exch:+d}" if exch else "")
            warnings.append(f"Partial wave J={j_str}{extra} has only system_parity={sorted(parities)}; verify whether both parities are required.")
    return tuple(warnings)
