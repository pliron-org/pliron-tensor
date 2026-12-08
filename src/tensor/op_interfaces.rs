// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-tensor contributors

//! Tensor op interfaces

use pliron::{
    builtin::op_interfaces::{
        AllOperandsOfType, AllResultsOfType, NOpdsInterface, OneOpdInterface, OneResultInterface,
        ResultNOfType,
    },
    context::Context,
    derive::op_interface,
    dict_key,
    op::{Op, op_cast},
    operation::Operation,
    printable::Printable,
    result::Result,
    r#type::Typed,
    value::{Use, Value},
    verify_err,
};

use crate::memref::{
    op_interfaces::CompatibleShapesOp,
    type_interfaces::{Dimension, expect_shaped_type},
};

use super::{
    attributes::WindowParamsAttr,
    ops::{window_count, window_counts},
    types::RankedTensorType,
};

/// Error for element-wise binary arithmetic tensor ops verification.
#[derive(thiserror::Error, Debug)]
pub enum ElementWiseBinaryTensorOpErr {
    #[error("Element-wise binary tensor op must have exactly 2 operands")]
    InvalidNumOperands,
    #[error("Element-wise binary tensor op result type must be a RankedTensorType")]
    InvalidResult,
}

/// Interface for element-wise binary arithmetic tensor ops.
#[op_interface]
pub trait ElementWiseBinaryTensorOpInterface:
    OneResultInterface
    + AllResultsOfType<RankedTensorType>
    + AllOperandsOfType<RankedTensorType>
    + NOpdsInterface<2>
    + CompatibleShapesOp<RankedTensorType>
{
    fn verify(_op: &dyn Op, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }

    fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self
    where
        Self: Sized,
    {
        use pliron::r#type::Typed;
        let operands = vec![lhs, rhs];
        let result_types = vec![lhs.get_type(ctx)];
        Operation::new_op::<Self>(ctx, result_types, operands, vec![], 0)
    }
}

/// Interface for element-wise unary tensor ops.
#[op_interface]
pub trait ElementWiseUnaryTensorOpInterface:
    OneResultInterface
    + AllResultsOfType<RankedTensorType>
    + AllOperandsOfType<RankedTensorType>
    + OneOpdInterface
    + CompatibleShapesOp<RankedTensorType>
{
    fn verify(_op: &dyn Op, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }

    fn new(ctx: &mut Context, input: Value) -> Self
    where
        Self: Sized,
    {
        use pliron::r#type::Typed;
        let result_types = vec![input.get_type(ctx)];
        Operation::new_op::<Self>(ctx, result_types, vec![input], vec![], 0)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum WindowOpVerifyErr {
    #[error("{op}: expected {operand} of rank at least 3, but found rank {rank}")]
    RankTooSmall {
        op: String,
        operand: &'static str,
        rank: usize,
    },
    #[error(
        "{op}: expected {operand} of rank {input_rank} (the input rank), but found rank {rank}"
    )]
    RankMismatch {
        op: String,
        operand: &'static str,
        rank: usize,
        input_rank: usize,
    },
    #[error(
        "{op}: expected {spatial_rank} element(s) in {param}, one per spatial dimension, but found {len}"
    )]
    ParamLength {
        op: String,
        param: &'static str,
        len: usize,
        spatial_rank: usize,
    },
    #[error("{op}: {param} must not contain 0")]
    ZeroParam { op: String, param: &'static str },
    #[error("{op}: operands must have the same element type")]
    ElementTypeMismatch { op: String },
    #[error("{op}: expected result type {accum} (the accumulator type), but found {result}")]
    ResultTypeMismatch {
        op: String,
        result: String,
        accum: String,
    },
    #[error("{op}: expected {what} to be {expected}, but found {got}")]
    DimMismatch {
        op: String,
        what: String,
        got: usize,
        expected: usize,
    },
    #[error("{op}: {channels} output channels cannot be split into {group} groups")]
    ChannelsNotDivisible {
        op: String,
        channels: usize,
        group: usize,
    },
    #[error("{op}: the window does not fit in spatial input dimension {dim}")]
    WindowTooLarge { op: String, dim: usize },
    #[error("{op}: missing {attr}")]
    MissingAttr { op: String, attr: &'static str },
}

dict_key!(
    /// Attribute key for the window parameters of a [WindowOpInterface] op.
    ATTR_KEY_WINDOW_PARAMS,
    "tensor_window_params"
);

/// Window ops slide a window over `input`'s spatial dimensions
/// and combine each window into an element of `accum`.
///
/// - `input` shape: `[N, C, x...]`.
/// - `accum` and the result shape: `[N, C', y...]`.
///
/// where:
/// - `N`: batch size.
/// - `C`: number of input channels.
/// - `C'`: number of output channels, defined by the op.
/// - `x...`: sizes of one or more spatial dimensions.
/// - `y[i]`: [window_count] of `x[i]`.
///
/// ### Attribute(s):
/// | Name | Static Name Identifier | Type |
/// |------|------------------------| -----|
/// | tensor_window_params | [ATTR_KEY_WINDOW_PARAMS] | [WindowParamsAttr] |
#[op_interface]
pub trait WindowOpInterface<const NUM_OPDS: usize>:
    OneResultInterface
    + ResultNOfType<0, RankedTensorType>
    + AllOperandsOfType<RankedTensorType>
    + NOpdsInterface<NUM_OPDS>
{
    /// Get the input operand.
    fn input_opd(&self, ctx: &Context) -> Use<Value>;

    /// Get the accumulator operand.
    fn accum_opd(&self, ctx: &Context) -> Use<Value>;

    /// Verify [Self::window_shape], ensuring that it doesn't panic.
    ///
    /// This exists so that `<Self as WindowOpInterface>::verify`
    /// can call [Self::window_shape] without a panic.
    fn verify_window_shape(&self, ctx: &Context) -> Result<()>;

    /// Get the window sizes of all spatial dimensions.
    fn window_shape(&self, ctx: &Context) -> Vec<Dimension>;

    /// Get the window parameters.
    fn window_params(&self, ctx: &Context) -> WindowParamsAttr {
        self.get_operation()
            .deref(ctx)
            .attributes
            .get::<WindowParamsAttr>(&ATTR_KEY_WINDOW_PARAMS)
            .expect("A window op must have window parameters")
            .clone()
    }

    /// Set the window parameters.
    fn set_window_params(&self, ctx: &mut Context, params: WindowParamsAttr) {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .set(ATTR_KEY_WINDOW_PARAMS.clone(), params);
    }

    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        /// Check that each of `params` has:
        /// 1. `spatial_rank` elements, and
        /// 2. only non-zero elements.
        fn verify_params<T: PartialEq>(
            op: &dyn Op,
            ctx: &Context,
            spatial_rank: usize,
            params: &[(&'static str, &[T])],
            zero: T,
        ) -> Result<()> {
            for (param, values) in params {
                if values.len() != spatial_rank {
                    return verify_err!(
                        op.loc(ctx),
                        WindowOpVerifyErr::ParamLength {
                            op: op.get_opid().to_string(),
                            param,
                            len: values.len(),
                            spatial_rank,
                        }
                    );
                }
                if values.contains(&zero) {
                    return verify_err!(
                        op.loc(ctx),
                        WindowOpVerifyErr::ZeroParam {
                            op: op.get_opid().to_string(),
                            param
                        }
                    );
                }
            }
            Ok(())
        }

        let loc = op.loc(ctx);
        let op = op_cast::<dyn WindowOpInterface<NUM_OPDS>>(op)
            .expect("Operation does not implement WindowOpInterface");
        let op_name = op.get_opid().to_string();
        let accum = op.accum_opd(ctx).get_def(ctx);
        let input_ty = expect_shaped_type(ctx, op.input_opd(ctx).get_def(ctx));
        let accum_ty = expect_shaped_type(ctx, accum);
        if input_ty.rank() < 3 {
            return verify_err!(
                loc,
                WindowOpVerifyErr::RankTooSmall {
                    op: op_name,
                    operand: "input",
                    rank: input_ty.rank(),
                }
            );
        }
        if accum_ty.rank() != input_ty.rank() {
            return verify_err!(
                loc,
                WindowOpVerifyErr::RankMismatch {
                    op: op_name,
                    operand: "accum",
                    rank: accum_ty.rank(),
                    input_rank: input_ty.rank(),
                }
            );
        }
        if input_ty.element_type() != accum_ty.element_type() {
            return verify_err!(loc, WindowOpVerifyErr::ElementTypeMismatch { op: op_name });
        }
        let result_ty = op.result_type(ctx);
        let accum_handle = accum.get_type(ctx);
        if result_ty != accum_handle {
            return verify_err!(
                loc,
                WindowOpVerifyErr::ResultTypeMismatch {
                    op: op_name,
                    result: result_ty.disp(ctx).to_string(),
                    accum: accum_handle.disp(ctx).to_string(),
                }
            );
        }
        let Some(params) = op
            .get_operation()
            .deref(ctx)
            .attributes
            .get::<WindowParamsAttr>(&ATTR_KEY_WINDOW_PARAMS)
            .cloned()
        else {
            return verify_err!(
                loc,
                WindowOpVerifyErr::MissingAttr {
                    op: op_name,
                    attr: "window parameters",
                }
            );
        };
        let spatial_rank = input_ty.rank() - 2;
        verify_params(
            op,
            ctx,
            spatial_rank,
            &[
                ("strides", &params.strides),
                ("dilations", &params.dilations),
            ],
            0,
        )?;
        op.verify_window_shape(ctx)?;
        let window_shape = op.window_shape(ctx);
        verify_params(
            op,
            ctx,
            spatial_rank,
            &[("window", &window_shape)],
            Dimension::Static(0),
        )?;
        // The spatial dimensions.
        let input_shape = &input_ty.shape()[2..];
        for (dim, dims) in input_shape.iter().zip(&window_shape).enumerate() {
            if let (Dimension::Static(input_size), Dimension::Static(window_size)) = dims
                && window_count(
                    *input_size,
                    *window_size,
                    params.strides[dim],
                    params.dilations[dim],
                )
                .is_none()
            {
                return verify_err!(loc, WindowOpVerifyErr::WindowTooLarge { op: op_name, dim });
            }
        }
        let expected = window_counts(
            input_shape,
            &window_shape,
            &params.strides,
            &params.dilations,
        )
        .expect("The lengths and sizes are checked");
        for (dim, dims) in accum_ty.shape()[2..].iter().zip(&expected).enumerate() {
            if let (Dimension::Static(got), Dimension::Static(expected)) = dims
                && got != expected
            {
                return verify_err!(
                    loc,
                    WindowOpVerifyErr::DimMismatch {
                        op: op_name,
                        what: format!("accum dimension {}", dim + 2),
                        got: *got,
                        expected: *expected,
                    }
                );
            }
        }
        // The batch dimension.
        if let (Dimension::Static(got), Dimension::Static(expected)) =
            (&accum_ty.shape()[0], &input_ty.shape()[0])
            && got != expected
        {
            return verify_err!(
                loc,
                WindowOpVerifyErr::DimMismatch {
                    op: op_name,
                    what: "accum dimension 0".to_string(),
                    got: *got,
                    expected: *expected,
                }
            );
        }
        Ok(())
    }
}
