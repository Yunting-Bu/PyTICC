"""Pickle-free ZIP archive persistence for scattering S-matrices and metadata."""

from __future__ import annotations

import glob
import io
import os
import tempfile
import tomllib
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tomli_w
from numpy.typing import NDArray

from pyticc.constants import EnergyUnit, FieldUnit
from pyticc.postprocess.adapters import (
    ArchivedFieldScan,
    NormalizedBlock,
    NormalizedChannel,
    NormalizedKBlock,
    normalize_results,
    slice_block_energies,
)
from pyticc.postprocess.schema import BlockKey, StateKey
from pyticc.postprocess.selection import IndexSelector, select_energy_indices, select_field_indices

ArchivedBlock = NormalizedBlock
CompressionMode = Literal["none", "fast", "small"]
_ARCHIVE_VERSION = 2


def _toml_metadata(value: Any) -> Any:
    """Omit absent optional keys and convert NumPy scalars to native TOML types."""
    if isinstance(value, dict):
        return {k: _toml_metadata(v) for k, v in value.items() if v is not None}
    if isinstance(value, list | tuple):
        return [_toml_metadata(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def _read_metadata(archive: zipfile.ZipFile) -> dict[str, Any]:
    if "metadata.toml" in archive.namelist():
        metadata = tomllib.loads(archive.read("metadata.toml").decode("utf-8"))
        version = _ARCHIVE_VERSION
    else:
        # Read-only support for archives created before the TOML migration.
        import json

        metadata = json.loads(archive.read("metadata.json"))
        version = 1
    if metadata.get("version") != version:
        raise ValueError(f"Unsupported S-matrix archive version {metadata.get('version')!r} in {archive.filename}")
    return metadata


def _zip_settings(compression: CompressionMode) -> tuple[int, int | None]:
    if compression == "none":
        return zipfile.ZIP_STORED, None
    if compression == "fast":
        return zipfile.ZIP_DEFLATED, 1
    if compression == "small":
        return zipfile.ZIP_DEFLATED, 6
    raise ValueError(f"compression must be 'none', 'fast', or 'small', got {compression!r}")


def _write_npy(archive: zipfile.ZipFile, member: str, values: object) -> None:
    payload = io.BytesIO()
    np.save(payload, np.asarray(values), allow_pickle=False)
    archive.writestr(member, payload.getbuffer())


def _read_npy(archive: zipfile.ZipFile, member: str) -> NDArray[Any]:
    values = np.load(io.BytesIO(archive.read(member)), allow_pickle=False)
    if values.dtype.kind not in "fciub":
        raise ValueError(f"Archive member {member} must be numeric")
    return np.asarray(values)


def _channel_to_dict(ch: NormalizedChannel) -> dict[str, Any]:
    return {
        "state": {
            "kind": ch.state.kind,
            "fields": [{"name": k, "value": v} for k, v in ch.state.fields],
            "degeneracy": ch.state.degeneracy,
            "threshold": ch.state.threshold,
            "identical_pair": ch.state.identical_pair,
        },
        "E_int": ch.E_int,
        "two_fXY": ch.two_fXY,
        "two_K": ch.two_K,
        "monomer_parity": ch.monomer_parity,
        "l": ch.l,
        "m_l": ch.m_l,
        "arrangement": ch.arrangement,
        "j_rot": ch.j_rot,
    }


def _channel_from_dict(data: dict[str, Any]) -> NormalizedChannel:
    st = data["state"]
    fields = []
    for item in st["fields"]:
        name, value = (item["name"], item.get("value")) if isinstance(item, dict) else item
        if name in ("two_m_X", "two_m_Y", "two_f_X", "two_f_Y"):
            name, value = name[4:], value / 2
        fields.append((name, value))
    state = StateKey(
        kind=st["kind"],
        fields=tuple(fields),
        degeneracy=int(st["degeneracy"]),
        threshold=float(st["threshold"]),
        identical_pair=bool(st.get("identical_pair", False)),
    )
    return NormalizedChannel(
        state=state,
        E_int=float(data["E_int"]),
        two_fXY=data.get("two_fXY"),
        two_K=data.get("two_K"),
        monomer_parity=data.get("monomer_parity"),
        l=data.get("l"),
        m_l=data.get("m_l"),
        arrangement=data.get("arrangement"),
        j_rot=data.get("j_rot"),
    )


def _block_key_to_dict(key: BlockKey) -> dict[str, Any]:
    return {
        "two_J": key.two_J,
        "system_parity": key.system_parity,
        "two_M": key.two_M,
        "molecule_exchange": key.molecule_exchange,
        "reflection_symmetry": key.reflection_symmetry,
        "exchange_parity": key.exchange_parity,
        "electric_strength_au": key.electric_strength_au,
        "magnetic_strength_au": key.magnetic_strength_au,
    }


def _block_key_from_dict(data: dict[str, Any]) -> BlockKey:
    return BlockKey(
        two_J=data.get("two_J"),
        system_parity=data.get("system_parity"),
        two_M=data.get("two_M"),
        molecule_exchange=int(data.get("molecule_exchange", 0)),
        reflection_symmetry=int(data.get("reflection_symmetry", 0)),
        exchange_parity=int(data.get("exchange_parity", 0)),
        electric_strength_au=data.get("electric_strength_au"),
        magnetic_strength_au=data.get("magnetic_strength_au"),
    )


def _write_block(archive: zipfile.ZipFile, prefix: str, block: NormalizedBlock) -> dict[str, Any]:
    _write_npy(archive, f"{prefix}/Etot.npy", block.Etot)
    meta: dict[str, Any] = {
        "prefix": prefix,
        "representation": block.representation,
        "block_key": _block_key_to_dict(block.block_key),
        "channels": [_channel_to_dict(ch) for ch in block.channels],
        "reduced_mass": block.reduced_mass,
        "masses": None if block.masses is None else list(block.masses),
        "energy_zero": block.energy_zero,
        "n_energy": int(block.Etot.size),
        "approx": block.approx,
        "has_L": block.L is not None,
        "has_B": block.asymptotic_transform is not None,
        "has_reflection_transform": block.reflection_transform is not None,
    }
    if block.L is not None:
        _write_npy(archive, f"{prefix}/L.npy", block.L)
    if block.asymptotic_transform is not None:
        _write_npy(archive, f"{prefix}/B.npy", block.asymptotic_transform)
    if block.reflection_source_channels is not None:
        meta["reflection_source_channels"] = [_channel_to_dict(ch) for ch in block.reflection_source_channels]
    if block.reflection_transform is not None:
        _write_npy(archive, f"{prefix}/reflection_transform.npy", block.reflection_transform)

    if block.representation == "coupled_states":
        k_meta: list[dict[str, Any]] = []
        for k_idx, kb in enumerate(block.k_blocks):
            k_prefix = f"{prefix}/k{k_idx}"
            for e_idx in range(block.Etot.size):
                _write_npy(archive, f"{k_prefix}/open_{e_idx}.npy", kb.open_channel_indices[e_idx])
                _write_npy(archive, f"{k_prefix}/S_bf_{e_idx}.npy", kb.Smat_BF[e_idx])
            k_meta.append(
                {
                    "prefix": k_prefix,
                    "center_K": kb.center_K,
                    "K_values": list(kb.K_values),
                    "channel_indices": list(kb.channel_indices),
                    "owned_channel_indices": list(kb.owned_channel_indices),
                }
            )
        meta["k_blocks"] = k_meta
    else:
        for e_idx in range(block.Etot.size):
            _write_npy(archive, f"{prefix}/open_{e_idx}.npy", block.open_channel_indices[e_idx])
            _write_npy(archive, f"{prefix}/S_{e_idx}.npy", block.Smat[e_idx])

    return meta


def _read_block(
    archive: zipfile.ZipFile,
    meta: dict[str, Any],
    *,
    energy_indices: IndexSelector | None = None,
    energy_range: tuple[float | None, float | None] | None = None,
    energies: float | Sequence[float] | NDArray[np.float64] | None = None,
    energy_unit: EnergyUnit = "au",
) -> NormalizedBlock:
    prefix = meta["prefix"]
    etot_full = np.asarray(_read_npy(archive, f"{prefix}/Etot.npy"), dtype=np.float64)
    selected_e = select_energy_indices(
        etot_full,
        energy_indices=energy_indices,
        energy_range=energy_range,
        energies=energies,
        energy_unit=energy_unit,
    )
    idx_list = [int(i) for i in selected_e]
    etot = etot_full[selected_e]
    channels = tuple(_channel_from_dict(ch) for ch in meta["channels"])
    rep = meta["representation"]
    L = np.asarray(_read_npy(archive, f"{prefix}/L.npy"), dtype=np.float64) if meta.get("has_L") else None
    B = np.asarray(_read_npy(archive, f"{prefix}/B.npy"), dtype=np.float64) if meta.get("has_B") else None
    ref_src = tuple(_channel_from_dict(ch) for ch in meta["reflection_source_channels"]) if "reflection_source_channels" in meta else None
    ref_mat = np.asarray(_read_npy(archive, f"{prefix}/reflection_transform.npy"), dtype=np.float64) if meta.get("has_reflection_transform") else None
    raw_masses = meta.get("masses", meta.get("mass"))
    masses = None if raw_masses is None else (float(raw_masses[0]), float(raw_masses[1]), float(raw_masses[2]))

    if rep == "coupled_states":
        k_blocks: list[NormalizedKBlock] = []
        for k_meta in meta["k_blocks"]:
            kp = k_meta["prefix"]
            open_list = tuple(np.asarray(_read_npy(archive, f"{kp}/open_{e_idx}.npy"), dtype=np.int64) for e_idx in idx_list)
            s_list = tuple(np.asarray(_read_npy(archive, f"{kp}/S_bf_{e_idx}.npy"), dtype=np.complex128) for e_idx in idx_list)
            k_blocks.append(
                NormalizedKBlock(
                    center_K=float(k_meta["center_K"]),
                    K_values=tuple(float(k) for k in k_meta["K_values"]),
                    channel_indices=tuple(int(i) for i in k_meta["channel_indices"]),
                    owned_channel_indices=tuple(int(i) for i in k_meta["owned_channel_indices"]),
                    open_channel_indices=open_list,
                    Smat_BF=s_list,
                )
            )
        return NormalizedBlock(
            representation=rep,
            block_key=_block_key_from_dict(meta["block_key"]),
            channels=channels,
            Etot=etot,
            reduced_mass=meta.get("reduced_mass"),
            masses=masses,
            approx=meta.get("approx"),
            k_blocks=tuple(k_blocks),
            energy_zero=float(meta.get("energy_zero", 0.0)),
        )

    open_list = tuple(np.asarray(_read_npy(archive, f"{prefix}/open_{e_idx}.npy"), dtype=np.int64) for e_idx in idx_list)
    s_list = tuple(np.asarray(_read_npy(archive, f"{prefix}/S_{e_idx}.npy"), dtype=np.complex128) for e_idx in idx_list)
    return NormalizedBlock(
        representation=rep,
        block_key=_block_key_from_dict(meta["block_key"]),
        channels=channels,
        Etot=etot,
        reduced_mass=meta.get("reduced_mass"),
        masses=masses,
        L=L,
        asymptotic_transform=B,
        open_channel_indices=open_list,
        Smat=s_list,
        reflection_source_channels=ref_src,
        reflection_transform=ref_mat,
        energy_zero=float(meta.get("energy_zero", 0.0)),
    )


def save_smatrix(
    path: str | Path,
    results: object,
    *,
    compression: CompressionMode = "fast",
    energy_indices: IndexSelector | None = None,
    energy_range: tuple[float | None, float | None] | None = None,
    energies: float | Sequence[float] | NDArray[np.float64] | None = None,
    energy_unit: EnergyUnit = "au",
    field_indices: IndexSelector | None = None,
    field_range: tuple[float | None, float | None] | None = None,
    fields: float | Sequence[float] | NDArray[np.float64] | None = None,
    field_unit: FieldUnit = "au",
    reduced_mass: float | None = None,
    masses: tuple[float, float, float] | None = None,
    overwrite: bool = True,
) -> Path:
    """Persist S-matrices and minimal channel metadata to a pickle-free ZIP archive."""
    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Archive already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    dataset = normalize_results(results, reduced_mass=reduced_mass, masses=masses)
    zip_compression, compresslevel = _zip_settings(compression)

    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".writing", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        options: dict[str, Any] = {"compression": zip_compression, "allowZip64": True}
        if compresslevel is not None:
            options["compresslevel"] = compresslevel
        with zipfile.ZipFile(temporary, mode="w", **options) as archive:
            if dataset.is_field_scan:
                assert dataset.strengths_au is not None
                selected_f = select_field_indices(
                    dataset.strengths_au,
                    field_indices=field_indices,
                    field_range=field_range,
                    fields=fields,
                    field_unit=field_unit,
                    field_kind="magnetic" if dataset.representation == "magnetic_sf" else "electric",
                )
                assert selected_f is not None
                strengths = dataset.strengths_au[selected_f]
                req_e = dataset.requested_energies if dataset.requested_energies is not None else np.empty(0, dtype=np.float64)
                has_e_filter = any(x is not None for x in (energy_indices, energy_range, energies))
                if dataset.energy_mode == "collision" and not req_e.size:
                    raise ValueError("Missing requested collision energies")
                selected_req = None
                if has_e_filter and req_e.size > 0:
                    selected_req = select_energy_indices(
                        req_e,
                        energy_indices=energy_indices,
                        energy_range=energy_range,
                        energies=energies,
                        energy_unit=energy_unit,
                    )

                fields_meta: list[dict[str, Any]] = []
                for out_f_idx, src_f_idx in enumerate(int(i) for i in selected_f):
                    group = dataset.blocks_by_field[src_f_idx]
                    block_metas: list[dict[str, Any]] = []
                    for b_idx, block in enumerate(group):
                        if req_e.size and block.Etot.shape != req_e.shape:
                            raise ValueError("Requested energy grid does not match field block length")
                        if has_e_filter:
                            sel_e = (
                                selected_req
                                if selected_req is not None
                                else select_energy_indices(
                                    block.Etot,
                                    energy_indices=energy_indices,
                                    energy_range=energy_range,
                                    energies=energies,
                                    energy_unit=energy_unit,
                                )
                            )
                            block = slice_block_energies(block, sel_e)
                        block_metas.append(_write_block(archive, f"f{out_f_idx}/b{b_idx}", block))
                    fields_meta.append({"blocks": block_metas})
                metadata: dict[str, Any] = {
                    "version": _ARCHIVE_VERSION,
                    "is_field_scan": True,
                    "field_kind": "magnetic" if dataset.representation == "magnetic_sf" else "electric",
                    "strengths_au": [float(s) for s in strengths],
                    "energy_mode": dataset.energy_mode,
                    "requested_energies": (req_e if selected_req is None else req_e[selected_req]).tolist(),
                    "fields": fields_meta,
                }
            else:
                if any(x is not None for x in (field_indices, field_range, fields)):
                    raise ValueError("Field filters require a FieldScanResult")
                has_e_filter = any(x is not None for x in (energy_indices, energy_range, energies))
                block_metas = []
                for b_idx, block in enumerate(dataset.blocks):
                    if has_e_filter:
                        sel_e = select_energy_indices(
                            block.Etot,
                            energy_indices=energy_indices,
                            energy_range=energy_range,
                            energies=energies,
                            energy_unit=energy_unit,
                        )
                        block = slice_block_energies(block, sel_e)
                    block_metas.append(_write_block(archive, f"b{b_idx}", block))
                metadata = {
                    "version": _ARCHIVE_VERSION,
                    "is_field_scan": False,
                    "blocks": block_metas,
                }
            archive.writestr("metadata.toml", tomli_w.dumps(_toml_metadata(metadata)))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _expand_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(paths, str | Path):
        raw_items = [paths]
    else:
        raw_items = list(paths)
    if not raw_items:
        raise ValueError("No archive paths provided")
    resolved: list[Path] = []
    for item in raw_items:
        text = str(item)
        if any(char in text for char in ("*", "?", "[")):
            matches = sorted(Path(p) for p in glob.glob(text))
            if not matches:
                raise FileNotFoundError(f"Archive glob pattern matched no files: {text}")
            resolved.extend(matches)
        else:
            path = Path(item)
            if not path.exists():
                raise FileNotFoundError(f"Archive file not found: {path}")
            resolved.append(path)
    return resolved


def load_smatrix(
    paths: str | Path | Sequence[str | Path],
    *,
    energy_indices: IndexSelector | None = None,
    energy_range: tuple[float | None, float | None] | None = None,
    energies: float | Sequence[float] | NDArray[np.float64] | None = None,
    energy_unit: EnergyUnit = "au",
    field_indices: IndexSelector | None = None,
    field_range: tuple[float | None, float | None] | None = None,
    fields: float | Sequence[float] | NDArray[np.float64] | None = None,
    field_unit: FieldUnit = "au",
) -> list[ArchivedBlock | ArchivedFieldScan]:
    """Load archived S-matrices with optional pre-read energy and field subsetting."""
    files = _expand_paths(paths)
    loaded: list[ArchivedBlock | ArchivedFieldScan] = []
    for file_path in files:
        with zipfile.ZipFile(file_path, mode="r") as archive:
            metadata = _read_metadata(archive)
            if metadata.get("is_field_scan"):
                all_strengths = np.asarray(metadata["strengths_au"], dtype=np.float64)
                selected_f = select_field_indices(
                    all_strengths,
                    field_kind=metadata.get("field_kind", "electric"),
                    field_indices=field_indices,
                    field_range=field_range,
                    fields=fields,
                    field_unit=field_unit,
                )
                assert selected_f is not None
                strengths = tuple(float(all_strengths[int(i)]) for i in selected_f)
                blocks_by_field: list[tuple[NormalizedBlock, ...]] = []
                energy_zeros: list[float] = []
                rm: float | None = None
                req_e = np.asarray(metadata.get("requested_energies", ()), dtype=np.float64)
                # Collision energies share an index grid, but each field has its own threshold.
                collision = metadata.get("energy_mode") == "collision"
                if collision:
                    if not req_e.size:
                        raise ValueError("Missing requested collision energies")
                    selected_req = select_energy_indices(
                        req_e,
                        energy_indices=energy_indices,
                        energy_range=energy_range,
                        energies=energies,
                        energy_unit=energy_unit,
                    )
                for src_f_idx in (int(i) for i in selected_f):
                    group_meta = metadata["fields"][src_f_idx]["blocks"]
                    if collision and any(bm["n_energy"] != req_e.size for bm in group_meta):
                        raise ValueError("Requested collision energy grid does not match archived field block length")
                    group = tuple(
                        _read_block(
                            archive,
                            bm,
                            energy_indices=selected_req if collision else energy_indices,
                            energy_range=None if collision else energy_range,
                            energies=None if collision else energies,
                            energy_unit=energy_unit,
                        )
                        for bm in group_meta
                    )
                    blocks_by_field.append(group)
                    energy_zeros.append(group[0].energy_zero if group else 0.0)
                    if rm is None:
                        rm = next((b.reduced_mass for b in group if b.reduced_mass is not None), None)
                if collision:
                    req_e = req_e[selected_req]
                elif blocks_by_field and blocks_by_field[0]:
                    req_e = blocks_by_field[0][0].Etot.copy()
                loaded.append(
                    ArchivedFieldScan(
                        strengths_au=strengths,
                        energies=req_e,
                        blocks_by_field=tuple(blocks_by_field),
                        energy_mode=str(metadata.get("energy_mode", "total")),
                        energy_zeros=tuple(energy_zeros),
                        reduced_mass=rm,
                        field_kind=str(metadata.get("field_kind", "electric")),
                    )
                )
            else:
                if any(x is not None for x in (field_indices, field_range, fields)):
                    raise ValueError(f"Field filters cannot be applied to non-scan archive {file_path}")
                for bm in metadata["blocks"]:
                    loaded.append(
                        _read_block(
                            archive,
                            bm,
                            energy_indices=energy_indices,
                            energy_range=energy_range,
                            energies=energies,
                            energy_unit=energy_unit,
                        )
                    )
    return loaded
