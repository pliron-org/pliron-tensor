// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-tensor contributors

//! Tensor attributes and related functionality.

use pliron::derive::pliron_attr;

/// Signedness information for element-wise casts. Integer types in Pliron are
/// signless, so conversions involving integers need this semantic information
/// to select the appropriate LLVM operation.
#[pliron_attr(name = "tensor.cast_signedness", format, verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Copy, Debug, Default, Hash)]
pub struct CastSignednessAttr {
    pub input_is_signed: bool,
    pub result_is_signed: bool,
}

/// [WindowOpInterface](super::op_interfaces::WindowOpInterface) parameters.
#[pliron_attr(
    name = "tensor.window_params",
    format = "`strides [` vec($strides, CharSpace(`,`)) `] dilations [` vec($dilations, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct WindowParamsAttr {
    /// For each spatial dimension: the distance between the start positions of consecutive windows.
    pub strides: Vec<usize>,
    /// For each spatial dimension: the distance between consecutive elements within one window.
    pub dilations: Vec<usize>,
}

/// [ConvOp](super::ops::ConvOp) parameters, in addition to its [window parameters](WindowParamsAttr).
#[pliron_attr(
    name = "tensor.conv_params",
    format = "`group ` $group",
    verifier = "succ"
)]
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ConvParamsAttr {
    /// Number of channel groups.
    pub group: usize,
}

/// [PoolOp](super::ops::PoolOp) parameters, in addition to its [window parameters](WindowParamsAttr).
#[pliron_attr(
    name = "tensor.pool_params",
    format = "`window [` vec($window, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PoolParamsAttr {
    /// For each spatial dimension: the number of elements in each window.
    pub window: Vec<usize>,
}

// These attributes live in the memref dialect since they are shared between
// memref and tensor ops
pub use crate::memref::attributes::{
    DenseElementsAttr, DenseElementsErr, PermutationAttr, ReductionDimsAttr, ReductionKindAttr,
    SliceParamAttr, SliceParamsAttr,
};
