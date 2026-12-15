// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-tensor contributors

//! Tensor ops and related functionality.

use std::cell::Ref;

use pliron::{
    builtin::{
        op_interfaces::{
            AllOperandsOfType, AllResultsOfType, AtLeastNOpdsInterface, NOpdsInterface,
            NRegionsInterface, NResultsInterface, OneOpdInterface, OneRegionInterface,
            OneResultInterface, OperandNOfType, OperandsMNOfType, ResultNImplsTy, ResultNOfType,
            SingleBlockRegionInterface,
        },
        type_interfaces::FloatTypeInterface,
    },
    combine::{
        Parser,
        parser::char::{self, spaces},
    },
    common_traits::Verify,
    context::Context,
    derive::{op_interface_impl, pliron_op},
    ident,
    identifier::Identifier,
    irbuild::{
        inserter::{BlockInsertionPoint, IRInserter, Inserter, OpInsertionPoint},
        listener::DummyListener,
    },
    irfmt::{
        parsers::{
            delimited_list_parser, process_parsed_ssa_defs, spaced, ssa_opd_parser, type_parser,
        },
        printers::{iter_with_sep, list_with_sep},
    },
    location::Location,
    op::{Op, OpObj},
    operation::Operation,
    parsable::{self, IntoParseResult, Parsable},
    printable::{self, ListSeparator, Printable},
    result::Result,
    r#type::{TypeHandle, Typed, TypedHandle},
    value::{Use, Value},
    verify_err, verify_error,
};

use pliron_common_dialects::{cf::op_interfaces::YieldingRegions, index::types::IndexType};

use crate::memref::{
    attributes::ShapedTypeHandle,
    layout::permute,
    op_interfaces::{
        AllOperandsElementImplsTy, CompatibleShapesOp, DynamicDimensionOperandsOp,
        GenerateOpInterface, ReductionOpInterface, ReshapeOpInterface, TransposeOpInterface,
    },
    ops::{SliceParam, YieldOp},
    type_interfaces::{Dimension, MultiDimensionalType, ShapedType, expect_shaped_type},
};

use super::{
    attributes::{
        CastSignednessAttr, ConvParamsAttr, DenseElementsAttr, PermutationAttr, PoolParamsAttr,
        ReductionDimsAttr, ReductionKindAttr, SliceParamAttr, SliceParamsAttr, WindowParamsAttr,
    },
    op_interfaces::{
        ElementWiseBinaryTensorOpInterface, ElementWiseUnaryTensorOpInterface, WindowOpInterface,
        WindowOpVerifyErr,
    },
    types::{RankedTensorType, can_broadcast_to},
};

/// Op to define a constant tensor.
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The constant tensor. |
#[pliron_op(
    name = "tensor.constant",
    format = "attr($tensor_constant_value, $DenseElementsAttr) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<0>,
        OneResultInterface,
        NResultsInterface<1>,
        AllResultsOfType<RankedTensorType>,
    ],
    attributes = (tensor_constant_value: DenseElementsAttr),
)]
pub struct ConstantOp;

#[derive(thiserror::Error, Debug)]
pub enum ConstantOpVerifyErr {
    #[error("tensor.constant does not have a value attribute")]
    MissingValue,
    #[error("tensor.constant of type {result} has a value attribute of type {value}")]
    ValueTypeMismatch { result: String, value: String },
}

impl ConstantOp {
    /// Create a new [ConstantOp] with the value `value`.
    pub fn new(ctx: &mut Context, value: DenseElementsAttr) -> Self {
        let result_ty = value.ty();
        let op = Operation::new_op::<Self>(ctx, vec![result_ty.into()], vec![], vec![], 0);
        op.set_attr_tensor_constant_value(ctx, value);
        op
    }

    /// Get the value attribute of this constant.
    /// The [Ref] is a borrow of the containing [Operation] object.
    ///
    /// Use [pliron::dyn_clone::clone_box] to clone the value if required.
    pub fn value<'a>(&self, ctx: &'a Context) -> Ref<'a, DenseElementsAttr> {
        self.get_attr_tensor_constant_value(ctx)
            .expect("tensor.constant must have a value attribute")
    }

    /// Move the value attribute out of this constant.
    ///
    /// **WARNING**: `self` will fail to verify after this operation.
    pub fn take_value(&self, ctx: &Context) -> DenseElementsAttr {
        *self
            .get_operation()
            .deref_mut(ctx)
            .attributes
            .0
            .remove(&constant_op_attr_names::ATTR_KEY_TENSOR_CONSTANT_VALUE)
            .expect("tensor.constant must have a value attribute")
            .downcast::<DenseElementsAttr>()
            .expect("the value of tensor.constant must be a DenseElementsAttr")
    }
}

impl Verify for ConstantOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(value) = self.get_attr_tensor_constant_value(ctx) else {
            return verify_err!(loc, ConstantOpVerifyErr::MissingValue);
        };
        // Result type and attribute type must match.
        let value_ty = TypeHandle::from(value.ty());
        let result_ty = self.result_type(ctx);
        if value_ty != result_ty {
            return verify_err!(
                loc,
                ConstantOpVerifyErr::ValueTypeMismatch {
                    result: result_ty.disp(ctx).to_string(),
                    value: value_ty.disp(ctx).to_string(),
                }
            );
        }
        Ok(())
    }
}

/// Broadcast a ranked tensor to a compatible result shape.
///
/// - The source and result must have the same element type.
/// - Source dimensions are aligned with trailing result dimensions.
/// - A missing leading source dimension, or a source dimension of static size one,
///   is replicated across the corresponding result dimension.
/// - Any other source dimension (including a dynamic dimension) is not replicated.
///   Its runtime size must equal the size of the corresponding result dimension.
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `source` | The ranked tensor to broadcast. |
/// | `dynamic_dimensions` | One [Index](IndexType) operand per dynamic result dimension. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | A ranked tensor containing the broadcasted source values. |
#[pliron_op(
    name = "tensor.broadcast",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ResultNOfType<0, RankedTensorType>,
        OperandNOfType<0, RankedTensorType>,
        ResultNImplsTy<0, dyn ShapedType>,
    ],
)]
pub struct BroadcastOp;

#[op_interface_impl]
impl DynamicDimensionOperandsOp for BroadcastOp {
    fn get_dynamic_dimensions(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(1).collect()
    }
}

#[derive(thiserror::Error, Debug)]
pub enum BroadcastOpVerifyErr {
    #[error("tensor.broadcast source and result element types differ")]
    ElementTypeMismatch,
    #[error("source shape cannot be broadcast to the result shape")]
    IncompatibleShape,
}

impl BroadcastOp {
    /// Create a broadcast from `source` to `result_type`, using
    /// `dynamic_dimensions` as the runtime sizes of the result's dynamic dimensions.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        dynamic_dimensions: Vec<Value>,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let mut operands = vec![source];
        operands.extend(dynamic_dimensions);
        Operation::new_op::<Self>(ctx, vec![result_type.into()], operands, vec![], 0)
    }

    /// Get the source tensor.
    pub fn source(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }
}

impl Verify for BroadcastOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let source_ty = expect_shaped_type(ctx, self.source(ctx));
        let result_ty = expect_shaped_type(ctx, self.get_result(ctx));
        if source_ty.element_type() != result_ty.element_type() {
            return verify_err!(loc, BroadcastOpVerifyErr::ElementTypeMismatch);
        }
        if !can_broadcast_to(source_ty.shape(), result_ty.shape()) {
            return verify_err!(loc, BroadcastOpVerifyErr::IncompatibleShape);
        }
        Ok(())
    }
}

/// Create a ranked tensor with unspecified elements.
/// See MLIR's [EmptyOp](https://mlir.llvm.org/docs/Dialects/TensorOps/#tensorempty-tensoremptyop).
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `dynamic_dimensions` | One [Index](IndexType) operand per dynamic result dimension. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | A ranked tensor with unspecified elements. |
#[pliron_op(
    name = "tensor.empty",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ResultNOfType<0, RankedTensorType>,
        AllOperandsOfType<IndexType>,
        ResultNImplsTy<0, dyn ShapedType>,
    ],
    verifier = "succ",
)]
pub struct EmptyOp;

#[op_interface_impl]
impl DynamicDimensionOperandsOp for EmptyOp {
    fn get_dynamic_dimensions(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().collect()
    }
}

impl EmptyOp {
    /// Create a tensor of `result_type` with unspecified elements, using
    /// `dynamic_dimensions` as the runtime sizes of its dynamic dimensions.
    pub fn new(
        ctx: &mut Context,
        dynamic_dimensions: Vec<Value>,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        Operation::new_op::<Self>(ctx, vec![result_type.into()], dynamic_dimensions, vec![], 0)
    }
}

/// Fill every element of a ranked tensor with the same scalar value.
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `value` | The scalar value to replicate. Its type must equal the result element type. |
/// | `dynamic_dimensions` | One [Index](IndexType) operand per dynamic result dimension. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | A ranked tensor whose elements are all equal to `value`. |
#[pliron_op(
    name = "tensor.splat",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ResultNOfType<0, RankedTensorType>,
        AtLeastNOpdsInterface<1>,
        ResultNImplsTy<0, dyn ShapedType>,
    ],
)]
pub struct SplatOp;

#[op_interface_impl]
impl DynamicDimensionOperandsOp for SplatOp {
    fn get_dynamic_dimensions(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(1).collect()
    }
}

impl SplatOp {
    /// Create a splat tensor of `result_type` filled with `value`, using
    /// `dynamic_dimensions` as the runtime sizes of its dynamic dimensions.
    pub fn new(
        ctx: &mut Context,
        value: Value,
        dynamic_dimensions: Vec<Value>,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let mut operands = vec![value];
        operands.extend(dynamic_dimensions);
        Operation::new_op::<Self>(ctx, vec![result_type.into()], operands, vec![], 0)
    }
    /// Get the scalar value that is replicated.
    pub fn value(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }
}

#[derive(thiserror::Error, Debug)]
pub enum SplatOpVerifyErr {
    #[error("tensor.splat value type must match its result element type")]
    ValueTypeMismatch,
}

impl Verify for SplatOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        if self.value(ctx).get_type(ctx)
            != expect_shaped_type(ctx, self.get_result(ctx)).element_type()
        {
            return verify_err!(loc, SplatOpVerifyErr::ValueTypeMismatch);
        }
        Ok(())
    }
}

/// Cast every element of a ranked tensor while preserving its shape.
///
/// Pliron integer types are signless. The `tensor_cast_signedness` attribute
/// records the source and destination signedness needed to choose signed or
/// unsigned conversions when either element type is an integer. Signedness is
/// ignored for floating-point-only conversions.
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `input` | The ranked tensor whose elements are converted. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | A ranked tensor with the same shape as `input` and the requested element type. |
#[pliron_op(
    name = "tensor.elementwise_cast",
    format = "$0 ` : ` type($0) ` ` attr($tensor_cast_signedness, $CastSignednessAttr)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        ResultNOfType<0, RankedTensorType>
    ],
    attributes = (tensor_cast_signedness: CastSignednessAttr),
)]
pub struct ElementwiseCastOp;

impl ElementwiseCastOp {
    /// Create an element-wise cast to `result_type`.
    pub fn new(
        ctx: &mut Context,
        input: Value,
        result_type: TypedHandle<RankedTensorType>,
        signedness: CastSignednessAttr,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![input], vec![], 0);
        op.set_attr_tensor_cast_signedness(ctx, signedness);
        op
    }
    /// Get the semantic signedness used for integer conversions.
    pub fn signedness(&self, ctx: &Context) -> CastSignednessAttr {
        *self.get_attr_tensor_cast_signedness(ctx).unwrap()
    }
}

impl Verify for ElementwiseCastOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let input_ty = expect_shaped_type(ctx, self.get_operand(ctx));
        let result_ty = expect_shaped_type(ctx, self.get_result(ctx));
        if input_ty.shape() != result_ty.shape() {
            return verify_err!(self.loc(ctx), "tensor.elementwise_cast must preserve shape");
        }
        Ok(())
    }
}

/// Op to generate a tensor by applying a function to generate the value at each index.
/// See MLIR's [GenerateOp](https://mlir.llvm.org/docs/Dialects/TensorOps/#tensorgenerate-tensorgenerateop).
///
/// ### Operands(s)
/// | operand | description |
/// |-----|-------|
/// | `dynamic_dimensions` | One [Index](IndexType) operand per dynamic dimension, to indicate the size of that dimension |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The generated tensor of the specified type. |
///
/// ### Regions
///   - A single region containing the body that computes the values of the tensor.
///   The region takes as many arguments as the rank of the result tensor type,
///   each representing an index along the corresponding dimension. The body should
///   yield a single value that matches the element type of the tensor.
#[pliron_op(
    name = "tensor.generate",
    format = "operands(CharSpace(`,`)) ` : ` type($0) region($0)",
    interfaces = [
        SingleBlockRegionInterface,
        OneRegionInterface,
        NRegionsInterface<1>,
        OneResultInterface,
        NResultsInterface<1>,
        YieldingRegions<YieldOp>,
        AllResultsOfType<RankedTensorType>,
        AllOperandsOfType<IndexType>,
        ResultNImplsTy<0, dyn ShapedType>,
    ],
    verifier = "succ"
)]
pub struct GenerateOp;

#[op_interface_impl]
impl DynamicDimensionOperandsOp for GenerateOp {
    fn get_dynamic_dimensions(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().collect()
    }
}

impl GenerateOpInterface for GenerateOp {
    fn get_generated_shape(&self, ctx: &Context) -> ShapedTypeHandle {
        ShapedTypeHandle::from_handle(self.result_type(ctx), ctx)
            .expect("The result type must be a shaped type")
    }
}

impl GenerateOp {
    /// Creates a new dynamically sized tensor.
    /// The `body_builder` function is called to populate the body of the region.
    /// It is provided with, as arguments, the current index values and an inserter
    /// (set to the end of the entry block). It must return the value yielded at that index.
    /// A [YieldOp] is automatically added at end of the body, taking this value as operand.
    pub fn new<State>(
        ctx: &mut Context,
        dynamic_dimensions: Vec<Value>,
        result_type: TypedHandle<RankedTensorType>,
        body_builder: fn(
            ctx: &mut Context,
            state: State,
            inserter: &mut dyn Inserter,
            indices: Vec<Value>,
        ) -> Value,
        body_builder_state: State,
    ) -> Self {
        let opop =
            Operation::new_op::<Self>(ctx, vec![result_type.into()], dynamic_dimensions, vec![], 1);
        let rank = result_type.deref(ctx).rank();

        // Create the initializer region.
        let index_ty = IndexType::get(ctx);
        let region = opop.get_region(ctx);
        let op_inserter = &mut IRInserter::<DummyListener>::default();
        let entry_block = op_inserter.create_block(
            ctx,
            BlockInsertionPoint::AtRegionStart(region),
            Some(ident!("entry")),
            vec![index_ty.into(); rank],
        );
        // Build the body.
        let indices = entry_block.deref(ctx).arguments().collect();
        let yield_value = body_builder(ctx, body_builder_state, op_inserter, indices);
        let yield_op = YieldOp::new(ctx, yield_value);
        op_inserter.set_insertion_point(OpInsertionPoint::AtBlockEnd(opop.get_exit(ctx, 0)));
        op_inserter.append_op(ctx, &yield_op);

        opop
    }

    /// Get the dynamic dimension operands of this op.
    pub fn dynamic_dimensions(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().collect()
    }
}

/// Extract an element from a tensor at the given indices.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `tensor` | The tensor to extract from. |
/// | `indices` | One [Index](IndexType) operand per dimension, indicating the index to extract along that dimension. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The extracted element, with the same type as the element type of the operand tensor. |
#[pliron_op(
    name = "tensor.extract",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        OperandNOfType<0, RankedTensorType>,
        OperandsMNOfType<1, {-1}, IndexType>,
    ],
)]
pub struct ExtractOp;

impl Printable for ExtractOp {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        let tensor = self.get_tensor_operand(ctx);
        let indices = self.get_index_operands(ctx);
        write!(
            f,
            "{} = {} {}[{}] : {}",
            self.get_result(ctx).print(ctx, state),
            Self::get_opid_static(),
            tensor.print(ctx, state),
            iter_with_sep(
                indices.iter(),
                pliron::printable::ListSeparator::CharSpace(',')
            )
            .print(ctx, state),
            self.result_type(ctx).print(ctx, state)
        )
    }
}

impl Parsable for ExtractOp {
    type Arg = Vec<(Identifier, Location)>;
    type Parsed = OpObj;

    fn parse<'a>(
        state_stream: &mut parsable::StateStream<'a>,
        results: Self::Arg,
    ) -> parsable::ParseResult<'a, Self::Parsed> {
        let (memref, indices, res_ty) = (
            ssa_opd_parser().skip(spaces()),
            delimited_list_parser('[', ']', ',', ssa_opd_parser()),
            spaced(char::string(":")).with(type_parser()),
        );

        let ((memref, indices, res_ty), _) = (memref, indices, res_ty)
            .parse_stream(state_stream)
            .into_result()?;

        let op = ExtractOp::new(state_stream.state.ctx, res_ty, memref, indices);

        process_parsed_ssa_defs(state_stream, &results, op.get_operation())?;
        Ok(OpObj::new(op)).into_parse_result()
    }
}

impl ExtractOp {
    /// Create a new ExtractOp with the given operand and result type.
    pub fn new(ctx: &mut Context, res_ty: TypeHandle, tensor: Value, indices: Vec<Value>) -> Self {
        let mut operands = vec![tensor];
        operands.extend(indices);
        Operation::new_op::<Self>(ctx, vec![res_ty], operands, vec![], 0)
    }

    /// Get the operand representing the tensor to extract from.
    pub fn get_tensor_operand(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the operands representing the indices to extract at.
    pub fn get_index_operands(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(1).collect()
    }

    /// Get the number of index operands.
    pub fn get_num_index_operands(&self, ctx: &Context) -> u32 {
        (self.get_operation().deref(ctx).get_num_operands() - 1) as u32
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ExtractOpVerifyErr {
    #[error("The result type of ExtractOp must match the element type of the operand tensor")]
    ResultTypeMismatch,
    #[error("The number of operands must match the rank of the operand tensor")]
    NumOperandsMismatch { expected: usize, got: usize },
}

impl Verify for ExtractOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let tensor_ty = expect_shaped_type(ctx, self.get_tensor_operand(ctx));
        let result_ty = self.result_type(ctx);
        if result_ty != tensor_ty.element_type() {
            return verify_err!(loc, ExtractOpVerifyErr::ResultTypeMismatch);
        }
        let expected_num_indices = tensor_ty.rank();
        let indices = self.get_index_operands(ctx);
        if indices.len() != expected_num_indices {
            return verify_err!(
                loc,
                ExtractOpVerifyErr::NumOperandsMismatch {
                    expected: expected_num_indices,
                    got: indices.len()
                }
            );
        }
        Ok(())
    }
}

/// Op to query the runtime size of a tensor dimension.
///
/// An index out of the range of the tensor's rank is undefined behavior.
///
/// ## Operand(s)
/// | operand | description | type |
/// |-----|-------|----|
/// | `tensor` | The tensor to query | [RankedTensorType] |
/// | `index` | The dimension index to query | [Index](IndexType) |
///
/// ## Result(s)
/// | result | description | type |
/// |-----|-------|----|
/// | `size` | The size of the queried dimension | [Index](IndexType) |
#[pliron_op(
    name = "tensor.dim",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        ResultNOfType<0, IndexType>,
        NOpdsInterface<2>,
        OperandNOfType<0, RankedTensorType>,
        OperandNOfType<1, IndexType>,
    ],
    format = "$0 `, ` $1 ` : ` type($0)",
    verifier = "succ"
)]
pub struct DimOp;

impl DimOp {
    /// Create a new `DimOp` that gets the size of dimension `dim_index` of `tensor`.
    pub fn new(ctx: &mut Context, tensor: Value, dim_index: Value) -> Self {
        Operation::new_op::<Self>(
            ctx,
            vec![IndexType::get(ctx).into()],
            vec![tensor, dim_index],
            vec![],
            0,
        )
    }

    /// Get the tensor operand.
    pub fn get_source_tensor(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the dimension index operand.
    pub fn get_dimension_index(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }
}

/// Add two tensors.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `lhs` | The left-hand side tensor. |
/// | `rhs` | The right-hand side tensor. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The resulting tensor, with the same shape as the operands. |
#[pliron_op(
    name = "tensor.add",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ElementWiseBinaryTensorOpInterface,
        NResultsInterface<1>,
        NOpdsInterface<2>,
        AllResultsOfType<RankedTensorType>,
        AllOperandsOfType<RankedTensorType>,
        CompatibleShapesOp<RankedTensorType>,
    ],
    verifier = "succ"
)]
pub struct AddOp;

impl AddOp {
    /// Create a new AddOp with the given operands and result type.
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self {
        Operation::new_op::<Self>(ctx, vec![lhs.get_type(ctx)], vec![lhs, rhs], vec![], 0)
    }
}

/// Subtract two tensors.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `lhs` | The left-hand side tensor. |
/// | `rhs` | The right-hand side tensor. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The resulting tensor, with the same shape as the operands. |
#[pliron_op(
    name = "tensor.sub",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ElementWiseBinaryTensorOpInterface,
        NResultsInterface<1>,
        NOpdsInterface<2>,
        AllResultsOfType<RankedTensorType>,
        AllOperandsOfType<RankedTensorType>,
        CompatibleShapesOp<RankedTensorType>,
    ],
    verifier = "succ"
)]
pub struct SubOp;

impl SubOp {
    /// Create a new SubOp with the given operands and result type.
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self {
        Operation::new_op::<Self>(ctx, vec![lhs.get_type(ctx)], vec![lhs, rhs], vec![], 0)
    }
}

/// Multiply two tensors.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `lhs` | The left-hand side tensor. |
/// | `rhs` | The right-hand side tensor. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The resulting tensor, with the same shape as the operands. |
#[pliron_op(
    name = "tensor.mul",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ElementWiseBinaryTensorOpInterface,
        NResultsInterface<1>,
        NOpdsInterface<2>,
        AllResultsOfType<RankedTensorType>,
        AllOperandsOfType<RankedTensorType>,
        CompatibleShapesOp<RankedTensorType>,
    ],
    verifier = "succ"
)]
pub struct MulOp;

impl MulOp {
    /// Create a new MulOp with the given operands and result type.
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self {
        Operation::new_op::<Self>(ctx, vec![lhs.get_type(ctx)], vec![lhs, rhs], vec![], 0)
    }
}

/// Divide two tensors.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `lhs` | The left-hand side tensor. |
/// | `rhs` | The right-hand side tensor. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The resulting tensor, with the same shape as the operands. |
#[pliron_op(
    name = "tensor.div",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ElementWiseBinaryTensorOpInterface,
        NResultsInterface<1>,
        NOpdsInterface<2>,
        AllResultsOfType<RankedTensorType>,
        AllOperandsOfType<RankedTensorType>,
        CompatibleShapesOp<RankedTensorType>,
    ],
    verifier = "succ"
)]
pub struct DivOp;

impl DivOp {
    /// Create a new DivOp with the given operands and result type.
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self {
        Operation::new_op::<Self>(ctx, vec![lhs.get_type(ctx)], vec![lhs, rhs], vec![], 0)
    }
}

/// Elementwise maximum of two tensors.
///
/// - Floats: a NaN operand gives NaN, and `-0.0` is less than `+0.0` (IEEE 754-2019 `maximum`).
/// - Unsigned integers: unsigned comparison.
/// - Signed and signless integers: signed comparison.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `lhs` | The left-hand side tensor. |
/// | `rhs` | The right-hand side tensor. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The resulting tensor, with the same shape as the operands. |
#[pliron_op(
    name = "tensor.max",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ElementWiseBinaryTensorOpInterface,
        NResultsInterface<1>,
        NOpdsInterface<2>,
        AllResultsOfType<RankedTensorType>,
        AllOperandsOfType<RankedTensorType>,
        CompatibleShapesOp<RankedTensorType>,
    ],
    verifier = "succ"
)]
pub struct MaxOp;

impl MaxOp {
    /// Create a new MaxOp with the given operands. The result type is set to `lhs`'s type.
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self {
        Operation::new_op::<Self>(ctx, vec![lhs.get_type(ctx)], vec![lhs, rhs], vec![], 0)
    }
}

/// Elementwise minimum of two tensors.
///
/// - Floats: a NaN operand gives NaN, and `-0.0` is less than `+0.0` (IEEE 754-2019 `minimum`).
/// - Unsigned integers: unsigned comparison.
/// - Signed and signless integers: signed comparison.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `lhs` | The left-hand side tensor. |
/// | `rhs` | The right-hand side tensor. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The resulting tensor, with the same shape as the operands. |
#[pliron_op(
    name = "tensor.min",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ElementWiseBinaryTensorOpInterface,
        NResultsInterface<1>,
        NOpdsInterface<2>,
        AllResultsOfType<RankedTensorType>,
        AllOperandsOfType<RankedTensorType>,
        CompatibleShapesOp<RankedTensorType>,
    ],
    verifier = "succ"
)]
pub struct MinOp;

impl MinOp {
    /// Create a new MinOp with the given operands. The result type is set to `lhs`'s type.
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self {
        Operation::new_op::<Self>(ctx, vec![lhs.get_type(ctx)], vec![lhs, rhs], vec![], 0)
    }
}

/// Define an elementwise unary tensor op on float element types.
macro_rules! float_unary_tensor_op {
    ($(#[$doc:meta])* $name:literal, $op:ident) => {
        $(#[$doc])*
        ///
        /// ## Operand(s)
        /// | operand | description |
        /// |-----|-------|
        /// | `input` | The input tensor. |
        ///
        /// ## Result(s)
        /// | result | description |
        /// |-----|-------|
        /// | `result` | The resulting tensor, with the same type as `input`. |
        #[pliron_op(
            name = $name,
            format = "$0 ` : ` type($0)",
            interfaces = [
                OneResultInterface,
                ElementWiseUnaryTensorOpInterface,
                NResultsInterface<1>,
                OneOpdInterface,
                AllResultsOfType<RankedTensorType>,
                AllOperandsOfType<RankedTensorType>,
                CompatibleShapesOp<RankedTensorType>,
                AllOperandsElementImplsTy<dyn FloatTypeInterface>,
            ],
            verifier = "succ"
        )]
        pub struct $op;
    };
}

float_unary_tensor_op!(
    /// Elementwise base-e exponential of a float tensor.
    "tensor.exp",
    ExpOp
);

float_unary_tensor_op!(
    /// Elementwise natural logarithm of a float tensor.
    "tensor.log",
    LogOp
);

float_unary_tensor_op!(
    /// Elementwise square root of a float tensor.
    "tensor.sqrt",
    SqrtOp
);

/// [Reduction](ReductionOpInterface) of a tensor into an accumulator tensor.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `input` | The tensor to reduce. |
/// | `accum` | The initial value of the accumulator. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The final value of the accumulator, with the same type as `accum`. |
#[pliron_op(
    name = "tensor.reduce",
    format = "`<` attr($memref_reduction_kind, $ReductionKindAttr) `> ` attr($memref_reduction_dims, $ReductionDimsAttr) ` ` $0 `, ` $1 ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        NOpdsInterface<2>,
        AllOperandsOfType<RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
        ReductionOpInterface<RankedTensorType>,
    ],
)]
pub struct ReduceOp;

#[derive(Debug, thiserror::Error)]
pub enum ReduceOpVerifyErr {
    #[error(
        "tensor.reduce: expected result type {accum} (the accumulator type), but found {result}"
    )]
    ResultTypeMismatch { result: String, accum: String },
}

impl Verify for ReduceOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let result_ty = self.result_type(ctx);
        let accum_ty = self.accum(ctx).get_type(ctx);
        if result_ty != accum_ty {
            return verify_err!(
                self.loc(ctx),
                ReduceOpVerifyErr::ResultTypeMismatch {
                    result: result_ty.disp(ctx).to_string(),
                    accum: accum_ty.disp(ctx).to_string(),
                }
            );
        }
        Ok(())
    }
}

impl ReduceOp {
    /// Create a new [ReduceOp] that reduces `reduced_dims` of `input` into `accum` with `kind`.
    /// The result type is set to `accum`'s type.
    pub fn new(
        ctx: &mut Context,
        kind: ReductionKindAttr,
        reduced_dims: Vec<usize>,
        input: Value,
        accum: Value,
    ) -> Self {
        let result_type = accum.get_type(ctx);
        let op = Operation::new_op::<Self>(ctx, vec![result_type], vec![input, accum], vec![], 0);
        op.set_reduction(ctx, kind, reduced_dims);
        op
    }
}

/// Matrix multiplication with accumulation for 2D tensors.
/// Computes `lhs * rhs + accum`.
/// `lhs` has shape [M, K], `rhs` has shape [K, N], `accum` has shape [M, N],
/// and the result has shape [M, N].
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `lhs` | Left-hand side 2D tensor of shape [M, K]. |
/// | `rhs` | Right-hand side 2D tensor of shape [K, N]. |
/// | `accum` | Accumulator 2D tensor of shape [M, N]. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The product tensor of shape [M, N]. |
#[pliron_op(
    name = "tensor.matmul",
    format = "$0 `, ` $1 `, ` $2 ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        NOpdsInterface<3>,
        AllResultsOfType<RankedTensorType>,
        AllOperandsOfType<RankedTensorType>,
    ],
)]
pub struct MatMulOp;

#[derive(Debug, thiserror::Error)]
pub enum MatMulOpVerifyErr {
    #[error("MatMulOp operands must be 2D ranked tensors")]
    OperandNot2DTensor,
    #[error("MatMulOp result must be a 2D ranked tensor")]
    ResultNot2DTensor,
    #[error("MatMulOp lhs inner dimension K ({lhs_k}) must match rhs outer dimension K ({rhs_k})")]
    InnerDimMismatch { lhs_k: usize, rhs_k: usize },
    #[error("MatMulOp result dimension {dim} (={result_d}) does not match expected {expected}")]
    ResultDimMismatch {
        dim: usize,
        result_d: usize,
        expected: usize,
    },
    #[error("MatMulOp operands and result must have the same element type")]
    ElementTypeMismatch,
}

impl Verify for MatMulOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        use crate::memref::type_interfaces::Dimension;
        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        let lhs = op_ref.get_operand(0);
        let rhs = op_ref.get_operand(1);
        let accum = op_ref.get_operand(2);
        let result = op_ref.get_result(0);

        let lhs_ty_deref = lhs.get_type(ctx);
        let rhs_ty_deref = rhs.get_type(ctx);
        let accum_ty_deref = accum.get_type(ctx);
        let result_ty_deref = result.get_type(ctx);

        let lhs_binding = lhs_ty_deref.deref(ctx);
        let lhs_ty = lhs_binding
            .downcast_ref::<RankedTensorType>()
            .ok_or_else(|| verify_error!(loc.clone(), MatMulOpVerifyErr::OperandNot2DTensor))?;
        let rhs_binding = rhs_ty_deref.deref(ctx);
        let rhs_ty = rhs_binding
            .downcast_ref::<RankedTensorType>()
            .ok_or_else(|| verify_error!(loc.clone(), MatMulOpVerifyErr::OperandNot2DTensor))?;
        let accum_binding = accum_ty_deref.deref(ctx);
        let accum_ty = accum_binding
            .downcast_ref::<RankedTensorType>()
            .ok_or_else(|| verify_error!(loc.clone(), MatMulOpVerifyErr::OperandNot2DTensor))?;
        let result_binding = result_ty_deref.deref(ctx);
        let result_ty = result_binding
            .downcast_ref::<RankedTensorType>()
            .ok_or_else(|| verify_error!(loc.clone(), MatMulOpVerifyErr::ResultNot2DTensor))?;

        if lhs_ty.rank() != 2 {
            return verify_err!(loc, MatMulOpVerifyErr::OperandNot2DTensor);
        }
        if rhs_ty.rank() != 2 {
            return verify_err!(loc, MatMulOpVerifyErr::OperandNot2DTensor);
        }
        if accum_ty.rank() != 2 {
            return verify_err!(loc, MatMulOpVerifyErr::OperandNot2DTensor);
        }
        if result_ty.rank() != 2 {
            return verify_err!(loc, MatMulOpVerifyErr::ResultNot2DTensor);
        }

        let elem_ty = lhs_ty.element_type();
        if rhs_ty.element_type() != elem_ty
            || accum_ty.element_type() != elem_ty
            || result_ty.element_type() != elem_ty
        {
            return verify_err!(loc, MatMulOpVerifyErr::ElementTypeMismatch);
        }

        let lhs_shape = lhs_ty.shape();
        let rhs_shape = rhs_ty.shape();
        let accum_shape = accum_ty.shape();
        let result_shape = result_ty.shape();

        // K: lhs[1] must match rhs[0]
        if let (Dimension::Static(lhs_k), Dimension::Static(rhs_k)) = (&lhs_shape[1], &rhs_shape[0])
            && lhs_k != rhs_k
        {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::InnerDimMismatch {
                    lhs_k: *lhs_k,
                    rhs_k: *rhs_k
                }
            );
        }
        // M: lhs[0] must match accum[0]
        if let (Dimension::Static(lhs_m), Dimension::Static(accum_m)) =
            (&lhs_shape[0], &accum_shape[0])
            && lhs_m != accum_m
        {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::ResultDimMismatch {
                    dim: 0,
                    result_d: *accum_m,
                    expected: *lhs_m
                }
            );
        }
        // N: rhs[1] must match accum[1]
        if let (Dimension::Static(rhs_n), Dimension::Static(accum_n)) =
            (&rhs_shape[1], &accum_shape[1])
            && rhs_n != accum_n
        {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::ResultDimMismatch {
                    dim: 1,
                    result_d: *accum_n,
                    expected: *rhs_n
                }
            );
        }

        // Result shape must match accum shape.
        if let (Dimension::Static(accum_m), Dimension::Static(result_m)) =
            (&accum_shape[0], &result_shape[0])
            && accum_m != result_m
        {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::ResultDimMismatch {
                    dim: 0,
                    result_d: *result_m,
                    expected: *accum_m
                }
            );
        }
        if let (Dimension::Static(accum_n), Dimension::Static(result_n)) =
            (&accum_shape[1], &result_shape[1])
            && accum_n != result_n
        {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::ResultDimMismatch {
                    dim: 1,
                    result_d: *result_n,
                    expected: *accum_n
                }
            );
        }

        // Kept for diagnostics consistency when result shape carries stricter static info.
        // M: lhs[0] must match result[0]
        if let (Dimension::Static(lhs_m), Dimension::Static(result_m)) =
            (&lhs_shape[0], &result_shape[0])
            && lhs_m != result_m
        {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::ResultDimMismatch {
                    dim: 0,
                    result_d: *result_m,
                    expected: *lhs_m
                }
            );
        }
        // N: rhs[1] must match result[1]
        if let (Dimension::Static(rhs_n), Dimension::Static(result_n)) =
            (&rhs_shape[1], &result_shape[1])
            && rhs_n != result_n
        {
            return verify_err!(
                loc,
                MatMulOpVerifyErr::ResultDimMismatch {
                    dim: 1,
                    result_d: *result_n,
                    expected: *rhs_n
                }
            );
        }

        Ok(())
    }
}

impl MatMulOp {
    /// Create a new [MatMulOp]
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, accum: Value) -> Self {
        Operation::new_op::<Self>(
            ctx,
            vec![accum.get_type(ctx)],
            vec![lhs, rhs, accum],
            vec![],
            0,
        )
    }
}

/// Batched matrix multiplication with accumulation over tensors of rank >= 2.
///
/// For operands of shape `[..., M, K]`, `[..., K, N]`, and `[..., M, N]`, this
/// computes batched matrix products for each batch index in `...`, producing
/// `lhs * rhs + accum` with result shape `[..., M, N]`.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `lhs` | Left-hand side ranked tensor of shape `[..., M, K]`. |
/// | `rhs` | Right-hand side ranked tensor of shape `[..., K, N]`. |
/// | `accum` | Accumulator ranked tensor of shape `[..., M, N]`. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | Ranked tensor with shape `[..., M, N]`. |
#[pliron_op(
    name = "tensor.batch_matmul",
    format = "$0 `, ` $1 `, ` $2 ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        NOpdsInterface<3>,
        AllResultsOfType<RankedTensorType>,
        AllOperandsOfType<RankedTensorType>,
    ],
)]
pub struct BatchMatMulOp;

#[derive(Debug, thiserror::Error)]
pub enum BatchMatMulOpVerifyErr {
    #[error("BatchMatMulOp operands and result must be ranked tensors with rank >= 2")]
    InvalidRank,
    #[error("BatchMatMulOp lhs and rhs must have the same rank")]
    OperandRankMismatch,
    #[error("BatchMatMulOp operands and result must have the same element type")]
    ElementTypeMismatch,
    #[error("BatchMatMulOp batch dim {dim} mismatch: lhs={lhs_d}, rhs={rhs_d}")]
    BatchDimMismatch {
        dim: usize,
        lhs_d: usize,
        rhs_d: usize,
    },
    #[error("BatchMatMulOp lhs K dim ({lhs_k}) must match rhs K dim ({rhs_k})")]
    InnerDimMismatch { lhs_k: usize, rhs_k: usize },
    #[error("BatchMatMulOp result dim {dim} (={result_d}) does not match expected {expected}")]
    ResultDimMismatch {
        dim: usize,
        result_d: usize,
        expected: usize,
    },
}

impl Verify for BatchMatMulOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        use crate::memref::type_interfaces::Dimension;

        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        let lhs = op_ref.get_operand(0);
        let rhs = op_ref.get_operand(1);
        let accum = op_ref.get_operand(2);
        let result = op_ref.get_result(0);

        let lhs_ty_deref = lhs.get_type(ctx);
        let rhs_ty_deref = rhs.get_type(ctx);
        let accum_ty_deref = accum.get_type(ctx);
        let result_ty_deref = result.get_type(ctx);

        let lhs_binding = lhs_ty_deref.deref(ctx);
        let lhs_ty = lhs_binding
            .downcast_ref::<RankedTensorType>()
            .ok_or_else(|| verify_error!(loc.clone(), BatchMatMulOpVerifyErr::InvalidRank))?;
        let rhs_binding = rhs_ty_deref.deref(ctx);
        let rhs_ty = rhs_binding
            .downcast_ref::<RankedTensorType>()
            .ok_or_else(|| verify_error!(loc.clone(), BatchMatMulOpVerifyErr::InvalidRank))?;
        let accum_binding = accum_ty_deref.deref(ctx);
        let accum_ty = accum_binding
            .downcast_ref::<RankedTensorType>()
            .ok_or_else(|| verify_error!(loc.clone(), BatchMatMulOpVerifyErr::InvalidRank))?;
        let result_binding = result_ty_deref.deref(ctx);
        let result_ty = result_binding
            .downcast_ref::<RankedTensorType>()
            .ok_or_else(|| verify_error!(loc.clone(), BatchMatMulOpVerifyErr::InvalidRank))?;

        if lhs_ty.rank() < 2 || rhs_ty.rank() < 2 || accum_ty.rank() < 2 || result_ty.rank() < 2 {
            return verify_err!(loc, BatchMatMulOpVerifyErr::InvalidRank);
        }
        if lhs_ty.rank() != rhs_ty.rank() {
            return verify_err!(loc, BatchMatMulOpVerifyErr::OperandRankMismatch);
        }
        if accum_ty.rank() != lhs_ty.rank() {
            return verify_err!(loc, BatchMatMulOpVerifyErr::OperandRankMismatch);
        }
        if result_ty.rank() != lhs_ty.rank() {
            return verify_err!(loc, BatchMatMulOpVerifyErr::InvalidRank);
        }

        let elem_ty = lhs_ty.element_type();
        if rhs_ty.element_type() != elem_ty
            || accum_ty.element_type() != elem_ty
            || result_ty.element_type() != elem_ty
        {
            return verify_err!(loc, BatchMatMulOpVerifyErr::ElementTypeMismatch);
        }

        let lhs_shape = lhs_ty.shape();
        let rhs_shape = rhs_ty.shape();
        let accum_shape = accum_ty.shape();
        let result_shape = result_ty.shape();
        let rank = lhs_ty.rank();

        for i in 0..(rank - 2) {
            if let (Dimension::Static(lhs_d), Dimension::Static(rhs_d)) =
                (&lhs_shape[i], &rhs_shape[i])
                && lhs_d != rhs_d
            {
                return verify_err!(
                    loc,
                    BatchMatMulOpVerifyErr::BatchDimMismatch {
                        dim: i,
                        lhs_d: *lhs_d,
                        rhs_d: *rhs_d
                    }
                );
            }
            if let (Dimension::Static(lhs_d), Dimension::Static(accum_d)) =
                (&lhs_shape[i], &accum_shape[i])
                && lhs_d != accum_d
            {
                return verify_err!(
                    loc,
                    BatchMatMulOpVerifyErr::ResultDimMismatch {
                        dim: i,
                        result_d: *accum_d,
                        expected: *lhs_d
                    }
                );
            }
            if let (Dimension::Static(lhs_d), Dimension::Static(res_d)) =
                (&lhs_shape[i], &result_shape[i])
                && lhs_d != res_d
            {
                return verify_err!(
                    loc,
                    BatchMatMulOpVerifyErr::ResultDimMismatch {
                        dim: i,
                        result_d: *res_d,
                        expected: *lhs_d
                    }
                );
            }
        }

        // K: lhs[-1] must match rhs[-2]
        if let (Dimension::Static(lhs_k), Dimension::Static(rhs_k)) =
            (&lhs_shape[rank - 1], &rhs_shape[rank - 2])
            && lhs_k != rhs_k
        {
            return verify_err!(
                loc,
                BatchMatMulOpVerifyErr::InnerDimMismatch {
                    lhs_k: *lhs_k,
                    rhs_k: *rhs_k
                }
            );
        }

        // M: lhs[-2] must match accum[-2]
        if let (Dimension::Static(lhs_m), Dimension::Static(accum_m)) =
            (&lhs_shape[rank - 2], &accum_shape[rank - 2])
            && lhs_m != accum_m
        {
            return verify_err!(
                loc,
                BatchMatMulOpVerifyErr::ResultDimMismatch {
                    dim: rank - 2,
                    result_d: *accum_m,
                    expected: *lhs_m
                }
            );
        }

        // N: rhs[-1] must match accum[-1]
        if let (Dimension::Static(rhs_n), Dimension::Static(accum_n)) =
            (&rhs_shape[rank - 1], &accum_shape[rank - 1])
            && rhs_n != accum_n
        {
            return verify_err!(
                loc,
                BatchMatMulOpVerifyErr::ResultDimMismatch {
                    dim: rank - 1,
                    result_d: *accum_n,
                    expected: *rhs_n
                }
            );
        }

        // Result shape must match accum shape.
        if let (Dimension::Static(accum_m), Dimension::Static(result_m)) =
            (&accum_shape[rank - 2], &result_shape[rank - 2])
            && accum_m != result_m
        {
            return verify_err!(
                loc,
                BatchMatMulOpVerifyErr::ResultDimMismatch {
                    dim: rank - 2,
                    result_d: *result_m,
                    expected: *accum_m
                }
            );
        }

        if let (Dimension::Static(accum_n), Dimension::Static(result_n)) =
            (&accum_shape[rank - 1], &result_shape[rank - 1])
            && accum_n != result_n
        {
            return verify_err!(
                loc,
                BatchMatMulOpVerifyErr::ResultDimMismatch {
                    dim: rank - 1,
                    result_d: *result_n,
                    expected: *accum_n
                }
            );
        }

        Ok(())
    }
}

impl BatchMatMulOp {
    /// Create a new [BatchMatMulOp]
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, accum: Value) -> Self {
        Operation::new_op::<Self>(
            ctx,
            vec![accum.get_type(ctx)],
            vec![lhs, rhs, accum],
            vec![],
            0,
        )
    }
}

/// Number of windows that fit in an input dimension of `input_size`.
///
/// - `window_size`: number of elements in each window.
/// - `stride`: distance between the start positions of consecutive windows.
/// - `dilation`: distance between consecutive elements within one window.
///
/// For example, with `input_size = 10`, `window_size = 3`, `dilation = 2` and `stride = 3`:
/// ```text
/// index:     0 1 2 3 4 5 6 7 8 9
/// window 0:  x   x   x
/// window 1:        x   x   x
/// ```
/// Each window spans `span = dilation * (window_size - 1) + 1 = 5` elements,
/// so `(input_size - span) / stride + 1 = (10 - 5) / 3 + 1 = 2` windows fit.
///
/// Returns `None` when a useful result cannot be computed.
pub fn window_count(
    input_size: usize,
    window_size: usize,
    stride: usize,
    dilation: usize,
) -> Option<usize> {
    if window_size == 0 || stride == 0 || dilation == 0 {
        return None;
    }
    let span = dilation.checked_mul(window_size - 1)?.checked_add(1)?;
    input_size.checked_sub(span).map(|rest| rest / stride + 1)
}

/// Calculates the spatial output shape of a windowed op (convolution or pooling).
///
/// Returns a [static](Dimension::Static) [window_count] per dimension, or
/// [dynamic](Dimension::Dynamic) if the input or window size of that dimension
/// is dynamic.
///
/// Returns `None` when a useful result cannot be computed.
pub fn window_counts(
    input_shape: &[Dimension],
    window_shape: &[Dimension],
    strides: &[usize],
    dilations: &[usize],
) -> Option<Vec<Dimension>> {
    let rank = input_shape.len();
    if window_shape.len() != rank || strides.len() != rank || dilations.len() != rank {
        return None;
    }
    (0..rank)
        .map(|i| match (&input_shape[i], &window_shape[i]) {
            (Dimension::Static(input_size), Dimension::Static(window_size)) => {
                window_count(*input_size, *window_size, strides[i], dilations[i])
                    .map(Dimension::Static)
            }
            _ => Some(Dimension::Dynamic),
        })
        .collect()
}

/// Computes `conv(input, filter) + accum`, a convolution over the spatial dimensions of `input`.
///
/// - `input` shape: `[N, C, x...]`.
/// - `filter` shape: `[M, C / G, k...]`.
/// - `accum` and the result shape: `[N, M, y...]`.
///
/// where:
/// - `N`: batch size.
/// - `C`: number of input channels.
/// - `M`: number of output channels.
/// - `G`: number of channel groups.
/// - `x...`: sizes of one or more spatial dimensions.
/// - `k...`: window sizes of the spatial dimensions.
/// - `s[i]`, `d[i]`: stride and dilation of spatial dimension `i`.
/// - `y[i]`: [window_count] of `x[i]`.
///
/// Output channel `m` belongs to group `g = m / (M / G)`, and reads the input channels
/// `g * (C / G)` to `(g + 1) * (C / G) - 1`:
///
/// ```text
/// result[n, m, o...] = accum[n, m, o...]
///     + sum over c, t... of input[n, g * (C / G) + c, o[i] * s[i] + t[i] * d[i]...]
///                         * filter[m, c, t...]
/// ```
///
/// Note:
/// - The input is not padded.
/// - A dynamic size that does not match the shapes above is undefined behavior.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `input` | Input tensor of shape `[N, C, x...]`. |
/// | `filter` | Filter tensor of shape `[M, C / G, k...]`. |
/// | `accum` | Accumulator tensor of shape `[N, M, y...]`. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | Tensor of shape `[N, M, y...]`. |
#[pliron_op(
    name = "tensor.conv",
    format = "`<` attr($tensor_window_params, $WindowParamsAttr) ` ` attr($tensor_conv_params, $ConvParamsAttr) `> ` $0 `, ` $1 `, ` $2 ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ResultNOfType<0, RankedTensorType>,
        NOpdsInterface<3>,
        AllOperandsOfType<RankedTensorType>,
    ],
    attributes = (tensor_conv_params: ConvParamsAttr),
)]
pub struct ConvOp;

impl ConvOp {
    /// Create a new [ConvOp]. The result type is set to `accum`'s type.
    pub fn new(
        ctx: &mut Context,
        window_params: WindowParamsAttr,
        params: ConvParamsAttr,
        input: Value,
        filter: Value,
        accum: Value,
    ) -> Self {
        let op = Operation::new_op::<Self>(
            ctx,
            vec![accum.get_type(ctx)],
            vec![input, filter, accum],
            vec![],
            0,
        );
        op.set_window_params(ctx, window_params);
        op.set_attr_tensor_conv_params(ctx, params);
        op
    }

    /// Get the filter operand.
    pub fn filter(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Get the convolution parameters.
    pub fn params(&self, ctx: &Context) -> ConvParamsAttr {
        self.get_attr_tensor_conv_params(ctx)
            .expect("tensor.conv must have convolution parameters")
            .clone()
    }
}

#[op_interface_impl]
impl WindowOpInterface<3> for ConvOp {
    fn input_opd(&self, ctx: &Context) -> Use<Value> {
        self.get_operation().deref(ctx).get_operand_as_use(0)
    }

    fn accum_opd(&self, ctx: &Context) -> Use<Value> {
        self.get_operation().deref(ctx).get_operand_as_use(2)
    }

    fn verify_window_shape(&self, ctx: &Context) -> Result<()> {
        let input_rank = expect_shaped_type(ctx, self.input_opd(ctx).get_def(ctx)).rank();
        let filter_rank = expect_shaped_type(ctx, self.filter(ctx)).rank();
        if filter_rank != input_rank {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::RankMismatch {
                    op: self.get_opid().to_string(),
                    operand: "filter",
                    rank: filter_rank,
                    input_rank,
                }
            );
        }
        Ok(())
    }

    fn window_shape(&self, ctx: &Context) -> Vec<Dimension> {
        expect_shaped_type(ctx, self.filter(ctx)).shape()[2..].to_vec()
    }
}

impl Verify for ConvOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let Some(params) = self.get_attr_tensor_conv_params(ctx).map(|p| p.clone()) else {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::MissingAttr {
                    op: self.get_opid().to_string(),
                    attr: "convolution parameters",
                }
            );
        };
        let op_name = self.get_opid().to_string();
        if params.group == 0 {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::ZeroParam {
                    op: op_name,
                    param: "group",
                }
            );
        }
        let input_ty = expect_shaped_type(ctx, self.input_opd(ctx).get_def(ctx));
        let accum_ty = expect_shaped_type(ctx, self.accum_opd(ctx).get_def(ctx));
        let filter_ty = expect_shaped_type(ctx, self.filter(ctx));
        let filter = filter_ty.shape();
        if filter_ty.element_type() != input_ty.element_type() {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::ElementTypeMismatch { op: op_name }
            );
        }

        // The output channels.
        if let (Dimension::Static(got), Dimension::Static(expected)) =
            (&accum_ty.shape()[1], &filter[0])
            && got != expected
        {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::DimMismatch {
                    op: op_name.clone(),
                    what: "accum dimension 1".to_string(),
                    got: *got,
                    expected: *expected,
                }
            );
        }
        if let Dimension::Static(channels) = filter[0]
            && channels % params.group != 0
        {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::ChannelsNotDivisible {
                    op: op_name,
                    channels,
                    group: params.group,
                }
            );
        }
        // The input channels.
        if let Dimension::Static(group_channels) = filter[1] {
            let expected = Dimension::Static(group_channels * params.group);
            if let (Dimension::Static(got), Dimension::Static(expected)) =
                (&input_ty.shape()[1], &expected)
                && got != expected
            {
                return verify_err!(
                    self.loc(ctx),
                    WindowOpVerifyErr::DimMismatch {
                        op: op_name,
                        what: "input dimension 1".to_string(),
                        got: *got,
                        expected: *expected,
                    }
                );
            }
        }
        Ok(())
    }
}

/// Combines each window of `input` into `accum`, pooling over the spatial dimensions of `input`.
/// Each result element is the [reduction](ReductionKindAttr) of its accumulator element
/// and the input elements of its window.
///
/// - `input` shape: `[N, C, x...]`.
/// - `accum` and the result shape: `[N, C, y...]`.
///
/// where:
/// - `N`: batch size.
/// - `C`: number of channels.
/// - `x...`: sizes of one or more spatial dimensions.
/// - `k[i]`, `s[i]`, `d[i]`: window size, stride and dilation of spatial dimension `i`.
/// - `y[i]`: [window_count] of `x[i]`.
///
/// ```text
/// result[n, c, o...] = combine(accum[n, c, o...],
///     input[n, c, o[i] * s[i] + t[i] * d[i]...] for each window element t...)
/// ```
///
/// Note:
/// - The input is not padded.
/// - A dynamic size that does not match the shapes above is undefined behavior.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `input` | Input tensor of shape `[N, C, x...]`. |
/// | `accum` | Accumulator tensor of shape `[N, C, y...]`. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | Tensor of shape `[N, C, y...]`. |
#[pliron_op(
    name = "tensor.pool",
    format = "`<` attr($tensor_pool_kind, $ReductionKindAttr) `, ` attr($tensor_pool_params, $PoolParamsAttr) ` ` attr($tensor_window_params, $WindowParamsAttr) `> ` $0 `, ` $1 ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        ResultNOfType<0, RankedTensorType>,
        NOpdsInterface<2>,
        AllOperandsOfType<RankedTensorType>,
    ],
    attributes = (tensor_pool_kind: ReductionKindAttr, tensor_pool_params: PoolParamsAttr),
)]
pub struct PoolOp;

impl PoolOp {
    /// Create a new [PoolOp]. The result type is set to `accum`'s type.
    pub fn new(
        ctx: &mut Context,
        kind: ReductionKindAttr,
        params: PoolParamsAttr,
        window_params: WindowParamsAttr,
        input: Value,
        accum: Value,
    ) -> Self {
        let op = Operation::new_op::<Self>(
            ctx,
            vec![accum.get_type(ctx)],
            vec![input, accum],
            vec![],
            0,
        );
        op.set_attr_tensor_pool_kind(ctx, kind);
        op.set_attr_tensor_pool_params(ctx, params);
        op.set_window_params(ctx, window_params);
        op
    }

    /// Get the [reduction kind](ReductionKindAttr).
    pub fn reduction_kind(&self, ctx: &Context) -> ReductionKindAttr {
        *self
            .get_attr_tensor_pool_kind(ctx)
            .expect("tensor.pool must have a reduction kind")
    }

    /// Get the pooling parameters.
    pub fn params(&self, ctx: &Context) -> PoolParamsAttr {
        self.get_attr_tensor_pool_params(ctx)
            .expect("tensor.pool must have pooling parameters")
            .clone()
    }
}

#[op_interface_impl]
impl WindowOpInterface<2> for PoolOp {
    fn input_opd(&self, ctx: &Context) -> Use<Value> {
        self.get_operation().deref(ctx).get_operand_as_use(0)
    }

    fn accum_opd(&self, ctx: &Context) -> Use<Value> {
        self.get_operation().deref(ctx).get_operand_as_use(1)
    }

    fn verify_window_shape(&self, ctx: &Context) -> Result<()> {
        if self.get_attr_tensor_pool_params(ctx).is_none() {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::MissingAttr {
                    op: self.get_opid().to_string(),
                    attr: "pooling parameters",
                }
            );
        }
        Ok(())
    }

    fn window_shape(&self, ctx: &Context) -> Vec<Dimension> {
        self.params(ctx)
            .window
            .into_iter()
            .map(Dimension::Static)
            .collect()
    }
}

impl Verify for PoolOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        if self.get_attr_tensor_pool_kind(ctx).is_none() {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::MissingAttr {
                    op: self.get_opid().to_string(),
                    attr: "reduction kind",
                }
            );
        }
        // The channels.
        let input_ty = expect_shaped_type(ctx, self.input_opd(ctx).get_def(ctx));
        let accum_ty = expect_shaped_type(ctx, self.accum_opd(ctx).get_def(ctx));
        if let (Dimension::Static(got), Dimension::Static(expected)) =
            (&accum_ty.shape()[1], &input_ty.shape()[1])
            && got != expected
        {
            return verify_err!(
                self.loc(ctx),
                WindowOpVerifyErr::DimMismatch {
                    op: self.get_opid().to_string(),
                    what: "accum dimension 1".to_string(),
                    got: *got,
                    expected: *expected,
                }
            );
        }
        Ok(())
    }
}

/// Extract a narrow slice from a tensor.
///
/// This operation extracts a contiguous slice from a tensor, specified by
/// offsets, sizes, and strides per dimension. Each parameter can be static
/// or dynamic. The result has the same rank as the source tensor.
///
/// Similar to (but not the same as) MLIR's
/// [tensor.extract_slice](https://mlir.llvm.org/docs/Dialects/TensorOps/#tensorextract_slice-tensorextractsliceop)
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `source` | The source tensor to extract from (ranked tensor). |
/// | `dynamic_offsets` | Zero or more [Index](IndexType) operands for dynamic offsets. |
/// | `dynamic_sizes` | Zero or more [Index](IndexType) operands for dynamic sizes. |
/// | `dynamic_steps` | Zero or more [Index](IndexType) operands for dynamic steps. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The extracted slice, a ranked tensor with the same rank as the source. |
#[pliron_op(
    name = "tensor.extract_slice",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        AllResultsOfType<RankedTensorType>,
        OperandNOfType<0, RankedTensorType>,
        OperandsMNOfType<1, {-1}, IndexType>,
    ],
    attributes = (tensor_slice_params: SliceParamsAttr)
)]
pub struct ExtractSliceOp;

impl Printable for ExtractSliceOp {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        let source = self.source(ctx);
        write!(
            f,
            "{} = {} {}",
            self.get_result(ctx).print(ctx, state),
            Self::get_opid_static(),
            source.print(ctx, state)
        )?;

        let offsets = self.slice_offsets(ctx);
        let sizes = self.slice_sizes(ctx);
        let steps = self.slice_steps(ctx);

        write!(
            f,
            " [{}]",
            list_with_sep(&offsets, ListSeparator::CharSpace(',')).print(ctx, state)
        )?;
        write!(
            f,
            " [{}]",
            list_with_sep(&sizes, ListSeparator::CharSpace(',')).print(ctx, state)
        )?;
        write!(
            f,
            " [{}]",
            list_with_sep(&steps, ListSeparator::CharSpace(',')).print(ctx, state)
        )?;

        write!(f, " : {}", self.result_type(ctx).print(ctx, state))?;

        Ok(())
    }
}

impl Parsable for ExtractSliceOp {
    type Arg = Vec<(Identifier, Location)>;
    type Parsed = OpObj;

    fn parse<'a>(
        state_stream: &mut parsable::StateStream<'a>,
        results: Self::Arg,
    ) -> parsable::ParseResult<'a, Self::Parsed> {
        let (source, offsets, sizes, steps, result_ty) = (
            ssa_opd_parser().skip(spaces()),
            delimited_list_parser('[', ']', ',', SliceParam::parser(())).skip(spaces()),
            delimited_list_parser('[', ']', ',', SliceParam::parser(())).skip(spaces()),
            delimited_list_parser('[', ']', ',', SliceParam::parser(())),
            spaced(char::string(":")).with(TypedHandle::<RankedTensorType>::parser(())),
        );

        let ((source, offsets, sizes, steps, result_ty), _) =
            (source, offsets, sizes, steps, result_ty)
                .parse_stream(state_stream)
                .into_result()?;

        let op = ExtractSliceOp::new_with_result_type(
            state_stream.state.ctx,
            source,
            offsets,
            sizes,
            steps,
            result_ty,
        );

        process_parsed_ssa_defs(state_stream, &results, op.get_operation())?;
        Ok(OpObj::new(op)).into_parse_result()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ExtractSliceOpVerifyErr {
    #[error(
        "The result type of ExtractSliceOp must be a RankedTensorType with same rank as source"
    )]
    ResultTypeMismatch,
    #[error(
        "ExtractSliceOp: Number of dynamic operands ({got}) does not match number of dynamic parameters ({expected})"
    )]
    NumDynamicOperandsMismatch { expected: usize, got: usize },
    #[error(
        "ExtractSliceOp: Number of offsets ({got}) does not match rank of source tensor ({expected})"
    )]
    NumOffsetsMismatch { expected: usize, got: usize },
    #[error(
        "ExtractSliceOp: Number of sizes ({got}) does not match rank of source tensor ({expected})"
    )]
    NumSizesMismatch { expected: usize, got: usize },
    #[error(
        "ExtractSliceOp: Number of steps ({got}) does not match rank of source tensor ({expected})"
    )]
    NumStepsMismatch { expected: usize, got: usize },
    #[error("ExtractSliceOp: Missing tensor.slice_params attribute")]
    MissingSliceParamsAttr,
    #[error("ExtractSliceOp: Static step values must be non-zero (got 0 at dimension {dim})")]
    InvalidStaticStep { dim: usize },
}

impl Verify for ExtractSliceOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        let mut operands = op_ref.operands();

        let source_operand = operands
            .next()
            .expect("ExtractSliceOp must have at least one operand");

        let rank = expect_shaped_type(ctx, source_operand).rank();

        // Verify the result has the same rank as the source
        if expect_shaped_type(ctx, self.get_result(ctx)).rank() != rank {
            return verify_err!(loc, ExtractSliceOpVerifyErr::ResultTypeMismatch);
        }

        // Get the slice params attribute
        let slice_params = self.get_attr_tensor_slice_params(ctx).ok_or_else(|| {
            verify_error!(loc.clone(), ExtractSliceOpVerifyErr::MissingSliceParamsAttr)
        })?;

        // Verify that the number of offsets/sizes/steps match the rank
        if slice_params.offsets.len() != rank {
            return verify_err!(
                loc,
                ExtractSliceOpVerifyErr::NumOffsetsMismatch {
                    expected: rank,
                    got: slice_params.offsets.len()
                }
            );
        }
        if slice_params.sizes.len() != rank {
            return verify_err!(
                loc,
                ExtractSliceOpVerifyErr::NumSizesMismatch {
                    expected: rank,
                    got: slice_params.sizes.len()
                }
            );
        }
        if slice_params.steps.len() != rank {
            return verify_err!(
                loc,
                ExtractSliceOpVerifyErr::NumStepsMismatch {
                    expected: rank,
                    got: slice_params.steps.len()
                }
            );
        }

        // Verify all step values are non-zero
        for (dim, step) in slice_params.steps.iter().enumerate() {
            if let SliceParamAttr::Static(0) = step {
                return verify_err!(loc, ExtractSliceOpVerifyErr::InvalidStaticStep { dim });
            }
        }

        // Count dynamic parameters
        let num_dynamic_offsets = slice_params
            .offsets
            .iter()
            .filter(|p| matches!(p, SliceParamAttr::OperandIdx(_)))
            .count();
        let num_dynamic_sizes = slice_params
            .sizes
            .iter()
            .filter(|p| matches!(p, SliceParamAttr::OperandIdx(_)))
            .count();
        let num_dynamic_steps = slice_params
            .steps
            .iter()
            .filter(|p| matches!(p, SliceParamAttr::OperandIdx(_)))
            .count();

        let total_dynamic = num_dynamic_offsets + num_dynamic_sizes + num_dynamic_steps;
        let remaining_operands: Vec<_> = operands.collect();

        // Verify the count of dynamic operands matches
        if remaining_operands.len() != total_dynamic {
            return verify_err!(
                loc,
                ExtractSliceOpVerifyErr::NumDynamicOperandsMismatch {
                    expected: total_dynamic,
                    got: remaining_operands.len()
                }
            );
        }

        Ok(())
    }
}

impl ExtractSliceOp {
    /// Create a new ExtractSliceOp with the given parameters.
    ///
    /// # Arguments
    /// * `ctx` - The context
    /// * `source` - The source tensor to slice from
    /// * `offsets` - The offset for each dimension (static or dynamic)
    /// * `sizes` - The size for each dimension (static or dynamic)
    /// * `steps` - The step for each dimension (static or dynamic)
    ///
    /// The result type is inferred from the source element type and `sizes`:
    /// static sizes map to static dimensions, and dynamic sizes map to dynamic dimensions.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        offsets: Vec<SliceParam>,
        sizes: Vec<SliceParam>,
        steps: Vec<SliceParam>,
    ) -> Self {
        let source_element_type = expect_shaped_type(ctx, source).element_type();

        let result_shape = sizes
            .iter()
            .map(|s| match s {
                SliceParam::Static(v) => crate::memref::type_interfaces::Dimension::Static(*v),
                SliceParam::Dynamic(_) => crate::memref::type_interfaces::Dimension::Dynamic,
            })
            .collect();
        let result_type = RankedTensorType::get(ctx, source_element_type, result_shape);

        Self::new_with_result_type(ctx, source, offsets, sizes, steps, result_type)
    }

    /// Create a new ExtractSliceOp with an explicitly provided result type.
    ///
    /// This is useful when constructing from parsed text IR where the result type is
    /// syntactically present.
    pub fn new_with_result_type(
        ctx: &mut Context,
        source: Value,
        offsets: Vec<SliceParam>,
        sizes: Vec<SliceParam>,
        steps: Vec<SliceParam>,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let mut operands = vec![source];
        let mut offset_attrs = Vec::new();
        let mut size_attrs = Vec::new();
        let mut step_attrs = Vec::new();

        // Process offsets
        for offset in offsets {
            match offset {
                SliceParam::Static(val) => {
                    offset_attrs.push(SliceParamAttr::Static(val));
                }
                SliceParam::Dynamic(val) => {
                    offset_attrs.push(SliceParamAttr::OperandIdx(operands.len()));
                    operands.push(val);
                }
            }
        }

        // Process sizes
        for size in sizes {
            match size {
                SliceParam::Static(val) => {
                    size_attrs.push(SliceParamAttr::Static(val));
                }
                SliceParam::Dynamic(val) => {
                    size_attrs.push(SliceParamAttr::OperandIdx(operands.len()));
                    operands.push(val);
                }
            }
        }

        // Process steps
        for step in steps {
            match step {
                SliceParam::Static(val) => {
                    step_attrs.push(SliceParamAttr::Static(val));
                }
                SliceParam::Dynamic(val) => {
                    step_attrs.push(SliceParamAttr::OperandIdx(operands.len()));
                    operands.push(val);
                }
            }
        }

        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], operands, vec![], 0);
        let slice_params = SliceParamsAttr {
            offsets: offset_attrs,
            sizes: size_attrs,
            steps: step_attrs,
        };
        op.set_attr_tensor_slice_params(ctx, slice_params);
        op
    }

    /// Get the source tensor operand.
    pub fn source(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    fn slice_attr_to_params(&self, ctx: &Context, attrs: &[SliceParamAttr]) -> Vec<SliceParam> {
        let op_ref = self.get_operation().deref(ctx);
        attrs
            .iter()
            .map(|a| match a {
                SliceParamAttr::Static(val) => SliceParam::Static(*val),
                SliceParamAttr::OperandIdx(idx) => SliceParam::Dynamic(op_ref.get_operand(*idx)),
            })
            .collect()
    }

    /// Get the per-dimension offsets as [SliceParam] values.
    pub fn slice_offsets(&self, ctx: &Context) -> Vec<SliceParam> {
        let attrs = self
            .get_attr_tensor_slice_params(ctx)
            .expect("Failed to get tensor slice params");
        self.slice_attr_to_params(ctx, &attrs.offsets)
    }

    /// Get the per-dimension sizes as [SliceParam] values.
    pub fn slice_sizes(&self, ctx: &Context) -> Vec<SliceParam> {
        let attrs = self
            .get_attr_tensor_slice_params(ctx)
            .expect("Failed to get tensor slice params");
        self.slice_attr_to_params(ctx, &attrs.sizes)
    }

    /// Get the per-dimension steps as [SliceParam] values.
    pub fn slice_steps(&self, ctx: &Context) -> Vec<SliceParam> {
        let attrs = self
            .get_attr_tensor_slice_params(ctx)
            .expect("Failed to get tensor slice params");
        self.slice_attr_to_params(ctx, &attrs.steps)
    }

    /// Get all dynamic operands (excluding the source tensor).
    pub fn dynamic_operands(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(1).collect()
    }
}

/// Insert a tensor slice into another tensor of the same rank.
///
/// This operation inserts the source tensor into the destination tensor at the
/// slice defined by offsets, sizes, and strides per dimension. Each parameter
/// can be static or dynamic. The source, destination, and result must all have
/// the same rank.
///
/// Similar to MLIR's
/// [tensor.insert_slice](https://mlir.llvm.org/docs/Dialects/TensorOps/#tensorinsert_slice-tensorinsertsliceop),
/// but rank-altering insertion is intentionally not supported here.
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `source` | The source tensor to insert (ranked tensor). |
/// | `destination` | The destination tensor to insert into (ranked tensor). |
/// | `dynamic_offsets` | Zero or more [Index](IndexType) operands for dynamic offsets. |
/// | `dynamic_sizes` | Zero or more [Index](IndexType) operands for dynamic sizes. |
/// | `dynamic_steps` | Zero or more [Index](IndexType) operands for dynamic steps. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The resulting tensor after insertion, with the same shape as the destination. |
#[pliron_op(
    name = "tensor.insert_slice",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        AllResultsOfType<RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
        OperandNOfType<0, RankedTensorType>,
        OperandNOfType<1, RankedTensorType>,
        OperandsMNOfType<2, {-1}, IndexType>,
    ],
    attributes = (insert_slice_params: SliceParamsAttr)
)]
pub struct InsertSliceOp;

impl Printable for InsertSliceOp {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        let source = self.source(ctx);
        let destination = self.destination(ctx);
        write!(
            f,
            "{} = {} {} into {}",
            self.get_result(ctx).print(ctx, state),
            Self::get_opid_static(),
            source.print(ctx, state),
            destination.print(ctx, state)
        )?;

        let offsets = self.slice_offsets(ctx);
        let sizes = self.slice_sizes(ctx);
        let steps = self.slice_steps(ctx);

        write!(
            f,
            " [{}]",
            list_with_sep(&offsets, ListSeparator::CharSpace(',')).print(ctx, state)
        )?;
        write!(
            f,
            " [{}]",
            list_with_sep(&sizes, ListSeparator::CharSpace(',')).print(ctx, state)
        )?;
        write!(
            f,
            " [{}]",
            list_with_sep(&steps, ListSeparator::CharSpace(',')).print(ctx, state)
        )?;

        write!(f, " : {}", self.result_type(ctx).print(ctx, state))?;

        Ok(())
    }
}

impl Parsable for InsertSliceOp {
    type Arg = Vec<(Identifier, Location)>;
    type Parsed = OpObj;

    fn parse<'a>(
        state_stream: &mut parsable::StateStream<'a>,
        results: Self::Arg,
    ) -> parsable::ParseResult<'a, Self::Parsed> {
        let (source, destination, offsets, sizes, steps, result_ty) = (
            ssa_opd_parser().skip(spaced(char::string("into"))),
            ssa_opd_parser().skip(spaces()),
            delimited_list_parser('[', ']', ',', SliceParam::parser(())).skip(spaces()),
            delimited_list_parser('[', ']', ',', SliceParam::parser(())).skip(spaces()),
            delimited_list_parser('[', ']', ',', SliceParam::parser(())),
            spaced(char::string(":")).with(TypedHandle::<RankedTensorType>::parser(())),
        );

        let ((source, destination, offsets, sizes, steps, result_ty), _) =
            (source, destination, offsets, sizes, steps, result_ty)
                .parse_stream(state_stream)
                .into_result()?;

        let op = InsertSliceOp::new_with_result_type(
            state_stream.state.ctx,
            source,
            destination,
            offsets,
            sizes,
            steps,
            result_ty,
        );

        process_parsed_ssa_defs(state_stream, &results, op.get_operation())?;
        Ok(OpObj::new(op)).into_parse_result()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum InsertSliceOpVerifyErr {
    #[error("InsertSliceOp source and destination tensors must have the same rank")]
    SourceDestinationRankMismatch,
    #[error("InsertSliceOp source, destination, and result element types must match")]
    ElementTypeMismatch,
    #[error("InsertSliceOp result type must match the destination tensor type")]
    ResultTypeMismatch,
    #[error(
        "InsertSliceOp: Number of dynamic operands ({got}) does not match number of dynamic parameters ({expected})"
    )]
    NumDynamicOperandsMismatch { expected: usize, got: usize },
    #[error(
        "InsertSliceOp: Number of offsets ({got}) does not match rank of source tensor ({expected})"
    )]
    NumOffsetsMismatch { expected: usize, got: usize },
    #[error(
        "InsertSliceOp: Number of sizes ({got}) does not match rank of source tensor ({expected})"
    )]
    NumSizesMismatch { expected: usize, got: usize },
    #[error(
        "InsertSliceOp: Number of steps ({got}) does not match rank of source tensor ({expected})"
    )]
    NumStepsMismatch { expected: usize, got: usize },
    #[error("InsertSliceOp: Missing tensor.slice_params attribute")]
    MissingSliceParamsAttr,
    #[error("InsertSliceOp: Static step values must be non-zero (got 0 at dimension {dim})")]
    InvalidStaticStep { dim: usize },
    #[error(
        "InsertSliceOp: Static size {size} at dimension {dim} does not match static source dimension {source_dim}"
    )]
    StaticSizeSourceMismatch {
        dim: usize,
        size: usize,
        source_dim: usize,
    },
}

impl Verify for InsertSliceOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        let mut operands = op_ref.operands();

        let source_operand = operands
            .next()
            .expect("InsertSliceOp must have at least two operands");
        let destination_operand = operands
            .next()
            .expect("InsertSliceOp must have at least two operands");

        let source_ty = expect_shaped_type(ctx, source_operand);
        let destination_ty = expect_shaped_type(ctx, destination_operand);

        let rank = source_ty.rank();
        if destination_ty.rank() != rank {
            return verify_err!(loc, InsertSliceOpVerifyErr::SourceDestinationRankMismatch);
        }

        if source_ty.element_type() != destination_ty.element_type() {
            return verify_err!(loc, InsertSliceOpVerifyErr::ElementTypeMismatch);
        }

        let result_ty_ptr = self.result_type(ctx);
        let result_ty_ref = result_ty_ptr.deref(ctx);
        let result_ty = result_ty_ref
            .downcast_ref::<RankedTensorType>()
            .ok_or_else(|| {
                verify_error!(loc.clone(), InsertSliceOpVerifyErr::ResultTypeMismatch)
            })?;

        if result_ty.rank() != rank
            || result_ty.shape() != destination_ty.shape()
            || result_ty.element_type() != destination_ty.element_type()
        {
            return verify_err!(loc, InsertSliceOpVerifyErr::ResultTypeMismatch);
        }

        let slice_params = self.get_attr_insert_slice_params(ctx).ok_or_else(|| {
            verify_error!(loc.clone(), InsertSliceOpVerifyErr::MissingSliceParamsAttr)
        })?;

        if slice_params.offsets.len() != rank {
            return verify_err!(
                loc,
                InsertSliceOpVerifyErr::NumOffsetsMismatch {
                    expected: rank,
                    got: slice_params.offsets.len()
                }
            );
        }
        if slice_params.sizes.len() != rank {
            return verify_err!(
                loc,
                InsertSliceOpVerifyErr::NumSizesMismatch {
                    expected: rank,
                    got: slice_params.sizes.len()
                }
            );
        }
        if slice_params.steps.len() != rank {
            return verify_err!(
                loc,
                InsertSliceOpVerifyErr::NumStepsMismatch {
                    expected: rank,
                    got: slice_params.steps.len()
                }
            );
        }

        for (dim, step) in slice_params.steps.iter().enumerate() {
            if let SliceParamAttr::Static(0) = step {
                return verify_err!(loc, InsertSliceOpVerifyErr::InvalidStaticStep { dim });
            }
        }

        for (dim, (size, source_dim)) in slice_params
            .sizes
            .iter()
            .zip(source_ty.shape().iter())
            .enumerate()
        {
            if let (
                SliceParamAttr::Static(size),
                crate::memref::type_interfaces::Dimension::Static(source_dim),
            ) = (size, source_dim)
                && size != source_dim
            {
                return verify_err!(
                    loc,
                    InsertSliceOpVerifyErr::StaticSizeSourceMismatch {
                        dim,
                        size: *size,
                        source_dim: *source_dim
                    }
                );
            }
        }

        let num_dynamic_offsets = slice_params
            .offsets
            .iter()
            .filter(|p| matches!(p, SliceParamAttr::OperandIdx(_)))
            .count();
        let num_dynamic_sizes = slice_params
            .sizes
            .iter()
            .filter(|p| matches!(p, SliceParamAttr::OperandIdx(_)))
            .count();
        let num_dynamic_steps = slice_params
            .steps
            .iter()
            .filter(|p| matches!(p, SliceParamAttr::OperandIdx(_)))
            .count();

        let total_dynamic = num_dynamic_offsets + num_dynamic_sizes + num_dynamic_steps;
        let remaining_operands: Vec<_> = operands.collect();

        if remaining_operands.len() != total_dynamic {
            return verify_err!(
                loc,
                InsertSliceOpVerifyErr::NumDynamicOperandsMismatch {
                    expected: total_dynamic,
                    got: remaining_operands.len()
                }
            );
        }

        Ok(())
    }
}

impl InsertSliceOp {
    /// Create a new InsertSliceOp with the given parameters.
    ///
    /// The result type is inferred from the destination tensor type.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        destination: Value,
        offsets: Vec<SliceParam>,
        sizes: Vec<SliceParam>,
        steps: Vec<SliceParam>,
    ) -> Self {
        let result_type =
            TypedHandle::<RankedTensorType>::from_handle(destination.get_type(ctx), ctx)
                .expect("InsertSliceOp destination must be a RankedTensorType");

        Self::new_with_result_type(ctx, source, destination, offsets, sizes, steps, result_type)
    }

    /// Create a new InsertSliceOp with an explicitly provided result type.
    pub fn new_with_result_type(
        ctx: &mut Context,
        source: Value,
        destination: Value,
        offsets: Vec<SliceParam>,
        sizes: Vec<SliceParam>,
        steps: Vec<SliceParam>,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let mut operands = vec![source, destination];
        let mut offset_attrs = Vec::new();
        let mut size_attrs = Vec::new();
        let mut step_attrs = Vec::new();

        for offset in offsets {
            match offset {
                SliceParam::Static(val) => {
                    offset_attrs.push(SliceParamAttr::Static(val));
                }
                SliceParam::Dynamic(val) => {
                    offset_attrs.push(SliceParamAttr::OperandIdx(operands.len()));
                    operands.push(val);
                }
            }
        }

        for size in sizes {
            match size {
                SliceParam::Static(val) => {
                    size_attrs.push(SliceParamAttr::Static(val));
                }
                SliceParam::Dynamic(val) => {
                    size_attrs.push(SliceParamAttr::OperandIdx(operands.len()));
                    operands.push(val);
                }
            }
        }

        for step in steps {
            match step {
                SliceParam::Static(val) => {
                    step_attrs.push(SliceParamAttr::Static(val));
                }
                SliceParam::Dynamic(val) => {
                    step_attrs.push(SliceParamAttr::OperandIdx(operands.len()));
                    operands.push(val);
                }
            }
        }

        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], operands, vec![], 0);
        let slice_params = SliceParamsAttr {
            offsets: offset_attrs,
            sizes: size_attrs,
            steps: step_attrs,
        };
        op.set_attr_insert_slice_params(ctx, slice_params);
        op
    }

    /// Get the source tensor operand.
    pub fn source(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the destination tensor operand.
    pub fn destination(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    fn slice_attr_to_params(&self, ctx: &Context, attrs: &[SliceParamAttr]) -> Vec<SliceParam> {
        let op_ref = self.get_operation().deref(ctx);
        attrs
            .iter()
            .map(|a| match a {
                SliceParamAttr::Static(val) => SliceParam::Static(*val),
                SliceParamAttr::OperandIdx(idx) => SliceParam::Dynamic(op_ref.get_operand(*idx)),
            })
            .collect()
    }

    /// Get the per-dimension offsets as [SliceParam] values.
    pub fn slice_offsets(&self, ctx: &Context) -> Vec<SliceParam> {
        let attrs = self
            .get_attr_insert_slice_params(ctx)
            .expect("Failed to get tensor slice params");
        self.slice_attr_to_params(ctx, &attrs.offsets)
    }

    /// Get the per-dimension sizes as [SliceParam] values.
    pub fn slice_sizes(&self, ctx: &Context) -> Vec<SliceParam> {
        let attrs = self
            .get_attr_insert_slice_params(ctx)
            .expect("Failed to get tensor slice params");
        self.slice_attr_to_params(ctx, &attrs.sizes)
    }

    /// Get the per-dimension steps as [SliceParam] values.
    pub fn slice_steps(&self, ctx: &Context) -> Vec<SliceParam> {
        let attrs = self
            .get_attr_insert_slice_params(ctx)
            .expect("Failed to get tensor slice params");
        self.slice_attr_to_params(ctx, &attrs.steps)
    }

    /// Get all dynamic operands (excluding the source and destination tensors).
    pub fn dynamic_operands(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(2).collect()
    }
}

/// Reshape a tensor to a new shape.
/// The operation takes a source tensor and a set of dynamic dimension operands
/// (one per dynamic dimension in the result type), and produces a result tensor
/// with the specified shape. The total number of elements must be the same.
///
/// See MLIR's [tensor.reshape](https://mlir.llvm.org/docs/Dialects/TensorOps/#tensorreshape-tensorreshapeop).
/// Unlike MLIR, only ranked tensors are supported (no unranked tensors).
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `source` | The source ranked tensor to reshape. |
/// | `dynamic_dimensions` | One [Index](IndexType) operand per dynamic dimension in the result type. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The reshaped tensor with the new shape. |
#[pliron_op(
    name = "tensor.reshape",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    verifier = "succ",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        OperandNOfType<0, RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
        ResultNImplsTy<0, dyn ShapedType>,
        ReshapeOpInterface<RankedTensorType>,
    ],
)]
pub struct ReshapeOp;

#[op_interface_impl]
impl DynamicDimensionOperandsOp for ReshapeOp {
    fn get_dynamic_dimensions(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(1).collect()
    }
}

impl ReshapeOp {
    /// Create a new `ReshapeOp`.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        dynamic_dimensions: Vec<Value>,
        result_type: TypedHandle<RankedTensorType>,
    ) -> Self {
        let mut operands = vec![source];
        operands.extend(dynamic_dimensions);
        Operation::new_op::<Self>(ctx, vec![result_type.into()], operands, vec![], 0)
    }
}

/// [Permute](crate::memref::layout::permute) the dimensions of a tensor by the given
/// [permutation](PermutationAttr), so that for each source index `j`,
/// `result[permute(j, permutation)] = source[j]`.
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `source` | The source ranked tensor. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | A ranked tensor with the permuted shape of `source`. |
#[pliron_op(
    name = "tensor.transpose",
    format = "$0 ` ` attr($memref_transpose_permutation, $PermutationAttr) ` : ` type($0)",
    verifier = "succ",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        OperandNOfType<0, RankedTensorType>,
        ResultNOfType<0, RankedTensorType>,
        TransposeOpInterface<RankedTensorType>,
    ],
)]
pub struct TransposeOp;

impl TransposeOp {
    /// Create a new `TransposeOp` with the result type inferred.
    pub fn new(ctx: &mut Context, source: Value, permutation: Vec<usize>) -> Self {
        let (shape, element_type) = {
            let source_ty = expect_shaped_type(ctx, source);
            (
                permute(source_ty.shape(), &permutation),
                source_ty.element_type(),
            )
        };
        let result_type = RankedTensorType::get(ctx, element_type, shape);
        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![source], vec![], 0);
        op.set_permutation(ctx, permutation);
        op
    }
}
