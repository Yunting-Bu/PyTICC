"""Backward-compatible imports for electric-field calculations."""

from pyticc.spin.field_transform import (
    ALabel,
    BFChannel,
    BFVKMatrices,
    FieldTransformBasis,
    FieldTransformDevice,
    JPBlockTransform,
    KTerm,
    LBlock,
    SFCoupledChannel,
    adapt_field_transform,
    assemble_dressed_potential,
    assemble_dressed_potential_device,
    assemble_potential,
    build_field_transform,
    build_magnetic_transform,
    device_field_transform,
    reflection_eigenbasis,
    reflection_matrix,
)

ElectricTransformBasis = FieldTransformBasis
ElectricTransformDevice = FieldTransformDevice
build_electric_transform = build_field_transform
device_electric_transform = device_field_transform
adapt_electric_transform = adapt_field_transform

__all__ = [
    "ALabel",
    "BFChannel",
    "BFVKMatrices",
    "ElectricTransformBasis",
    "ElectricTransformDevice",
    "FieldTransformBasis",
    "FieldTransformDevice",
    "JPBlockTransform",
    "KTerm",
    "LBlock",
    "SFCoupledChannel",
    "adapt_electric_transform",
    "adapt_field_transform",
    "assemble_dressed_potential",
    "assemble_dressed_potential_device",
    "assemble_potential",
    "build_electric_transform",
    "build_field_transform",
    "build_magnetic_transform",
    "device_electric_transform",
    "device_field_transform",
    "reflection_eigenbasis",
    "reflection_matrix",
]
