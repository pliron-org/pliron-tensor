// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-tensor contributors

//! Materialize values into IR.

use pliron::{
    builtin::op_interfaces::OneResultInterface, context::Context, irbuild::inserter::Inserter,
    value::Value,
};
use pliron_common_dialects::index::ops::{IndexConstantOp, IndexMulOp};

use crate::memref::{
    op_interfaces::dynamic_dim_size,
    ops::{DimOp, SliceParam},
    type_interfaces::{Dimension, expect_shaped_type},
};

/// Materialize `param` as an index value.
pub(crate) fn materialize_slice_param(
    ctx: &mut Context,
    inserter: &mut dyn Inserter,
    param: &SliceParam,
) -> Value {
    match param {
        SliceParam::Static(val) => {
            let op = IndexConstantOp::new(ctx, *val);
            inserter.append_op(ctx, &op);
            op.get_result(ctx)
        }
        SliceParam::Dynamic(value) => *value,
    }
}

/// Materialize all `params` as index values.
pub(crate) fn materialize_slice_params(
    ctx: &mut Context,
    inserter: &mut dyn Inserter,
    params: &[SliceParam],
) -> Vec<Value> {
    params
        .iter()
        .map(|param| materialize_slice_param(ctx, inserter, param))
        .collect()
}

/// Materialize the product of `sizes`.
/// Returns [SliceParam::Static] when all `sizes` are static.
pub(crate) fn materialize_slice_param_product(
    ctx: &mut Context,
    inserter: &mut dyn Inserter,
    sizes: &[SliceParam],
) -> SliceParam {
    let static_sizes: Option<Vec<usize>> = sizes
        .iter()
        .map(|size| match size {
            SliceParam::Static(size) => Some(*size),
            SliceParam::Dynamic(_) => None,
        })
        .collect();
    if let Some(static_sizes) = static_sizes {
        return SliceParam::Static(static_sizes.iter().product());
    }
    let sizes = materialize_slice_params(ctx, inserter, sizes);
    let mut product = sizes[0];
    for size in &sizes[1..] {
        let mul = IndexMulOp::new(ctx, product, *size);
        inserter.append_op(ctx, &mul);
        product = mul.get_result(ctx);
    }
    SliceParam::Dynamic(product)
}

/// Materialize the size of `value`'s dynamic dimension `dim`:
/// - from `value`'s defining op, if it implements [DynamicDimensionOperandsOp],
/// - from a new `memref.dim` on `value` otherwise.
///
/// [DynamicDimensionOperandsOp]: crate::memref::op_interfaces::DynamicDimensionOperandsOp
pub(crate) fn materialize_dynamic_dim_size(
    ctx: &mut Context,
    inserter: &mut dyn Inserter,
    value: Value,
    dim: usize,
) -> Value {
    if let Some(size) = dynamic_dim_size(ctx, value, dim) {
        return size;
    }
    let index = IndexConstantOp::new(ctx, dim);
    inserter.append_op(ctx, &index);
    let dim_op = DimOp::new(ctx, value, index.get_result(ctx));
    inserter.append_op(ctx, &dim_op);
    dim_op.get_result(ctx)
}

/// Materialize the sizes of all of `value`'s dynamic dimensions,
/// each with [materialize_dynamic_dim_size].
pub(crate) fn materialize_dynamic_dim_sizes(
    ctx: &mut Context,
    inserter: &mut dyn Inserter,
    value: Value,
) -> Vec<Value> {
    let shape = expect_shaped_type(ctx, value).shape().clone();
    shape
        .iter()
        .enumerate()
        .filter(|(_, dimension)| matches!(dimension, Dimension::Dynamic))
        .map(|(dim, _)| materialize_dynamic_dim_size(ctx, inserter, value, dim))
        .collect()
}

/// Materialize the size of `value`'s dimension `dim`:
/// - as an index constant, if it is static,
/// - with [materialize_dynamic_dim_size] otherwise.
pub(crate) fn materialize_dim_size(
    ctx: &mut Context,
    inserter: &mut dyn Inserter,
    value: Value,
    dim: usize,
) -> Value {
    let size = expect_shaped_type(ctx, value).shape()[dim].clone();
    match size {
        Dimension::Static(size) => {
            let constant = IndexConstantOp::new(ctx, size);
            inserter.append_op(ctx, &constant);
            constant.get_result(ctx)
        }
        Dimension::Dynamic => materialize_dynamic_dim_size(ctx, inserter, value, dim),
    }
}

/// Materialize the size of `value`'s dimension `dim` as a [SliceParam].
/// A dynamic size is materialized with [materialize_dynamic_dim_size].
pub(crate) fn materialize_dim_size_as_slice_param(
    ctx: &mut Context,
    inserter: &mut dyn Inserter,
    value: Value,
    dim: usize,
) -> SliceParam {
    let size = expect_shaped_type(ctx, value).shape()[dim].clone();
    match size {
        Dimension::Static(size) => SliceParam::Static(size),
        Dimension::Dynamic => {
            SliceParam::Dynamic(materialize_dynamic_dim_size(ctx, inserter, value, dim))
        }
    }
}
