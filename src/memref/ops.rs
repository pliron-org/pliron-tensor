// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-tensor contributors

//! Memref ops

use std::cell::Ref;

use pliron::{
    builtin::{
        attributes::{BoolAttr, IdentifierAttr, TypeAttr},
        op_interfaces::{
            AllOperandsOfType, AllResultsOfType, AtLeastNOpdsInterface, IsTerminatorInterface,
            NOpdsInterface, NRegionsInterface, NResultsInterface, OneOpdInterface,
            OneRegionInterface, OneResultInterface, OperandNOfType, OperandsMNOfType,
            ResultNImplsTy, ResultNOfType, SingleBlockRegionInterface, SymbolOpInterface,
            SymbolUserOpInterface,
        },
        type_interfaces::FloatTypeInterface,
    },
    combine::{
        Parser, attempt, optional,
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
            delimited_list_parser, int_parser, process_parsed_ssa_defs, spaced, ssa_opd_parser,
            type_parser,
        },
        printers::{iter_with_sep, list_with_sep},
    },
    location::Location,
    op::{Op, OpObj},
    operation::Operation,
    parsable::{self, IntoParseResult, Parsable},
    printable::{self, ListSeparator, Printable},
    result::Result,
    symbol_table::SymbolTableCollection,
    r#type::{TypeHandle, Typed, TypedHandle},
    value::Value,
    verify_err, verify_error,
};
use pliron_common_dialects::{
    cf::op_interfaces::{YieldingOp, YieldingRegions},
    index::types::IndexType,
};

use crate::memref::{
    attributes::{
        DenseElementsAttr, DroppedDimsAttr, PermutationAttr, ReductionDimsAttr, ReductionKindAttr,
        ShapedTypeHandle, SliceParamAttr, SliceParamsAttr,
    },
    layout::{is_cast_compatible, permute, subview_layout, transpose_layout},
    op_interfaces::{
        AllOperandsElementImplsTy, CompatibleShapesOp, DynamicDimensionOperandsOp,
        ElementWiseBinaryMemrefOpInterface, ElementWiseUnaryMemrefOpInterface, GenerateOpInterface,
        ReductionOpInterface, ReshapeOpInterface, TransposeOpInterface,
    },
    type_interfaces::{MultiDimensionalType, ShapedType},
    types::RankedMemrefType,
};

/// Op to allocate a memref.
/// See MLIR's [AllocOp](https://mlir.llvm.org/docs/Dialects/MemRef/#memrefalloc-memrefallocop).
///
/// ### Operands(s)
/// | operand | description |
/// |-----|-------|
/// | `dynamic_dimensions` | One [Index](IndexType) operand per dynamic dimension, to indicate the size of that dimension |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The allocated memref of the specified type. |
#[pliron_op(
    name = "memref.alloc",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        ResultNOfType<0, RankedMemrefType>,
        OneResultInterface,
        ResultNImplsTy<0, dyn ShapedType>,
    ],
)]
pub struct AllocOp;

#[op_interface_impl]
impl DynamicDimensionOperandsOp for AllocOp {
    fn get_dynamic_dimensions(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().collect()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AllocOpVerifyErr {
    #[error("Allocation requires identity layout")]
    NonIdentityLayout,
}

impl Verify for AllocOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        if self
            .result_type(ctx)
            .deref(ctx)
            .downcast_ref::<RankedMemrefType>()
            .expect("Allocation result must be ranked")
            .layout()
            .is_some()
        {
            return verify_err!(self.loc(ctx), AllocOpVerifyErr::NonIdentityLayout);
        }
        Ok(())
    }
}

impl AllocOp {
    /// Create a new `AllocOp` with the specified result type and dynamic dimension operands.
    pub fn new(
        ctx: &mut Context,
        result_ty: TypedHandle<RankedMemrefType>,
        dynamic_dimensions: Vec<Value>,
    ) -> Self {
        Operation::new_op::<Self>(ctx, vec![result_ty.into()], dynamic_dimensions, vec![], 0)
    }
}

/// Op to deallocate a memref.
/// See MLIR's [DeallocOp](https://mlir.llvm.org/docs/Dialects/MemRef/#memrefdealloc-memrefdeallocop).
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `memref` | The memref to deallocate. |
#[pliron_op(
    name = "memref.dealloc",
    format = "$0",
    interfaces = [
        NResultsInterface<0>,
        NOpdsInterface<1>,
        AtLeastNOpdsInterface<1>,
        OneOpdInterface,
        OperandNOfType<0, RankedMemrefType>,
    ],
)]
pub struct DeallocOp;

impl Verify for DeallocOp {
    fn verify(&self, _ctx: &Context) -> Result<()> {
        Ok(())
    }
}

impl DeallocOp {
    /// Create a new `DeallocOp` for the given memref.
    pub fn new(ctx: &mut Context, memref: Value) -> Self {
        Operation::new_op::<Self>(ctx, vec![], vec![memref], vec![], 0)
    }

    /// Get the memref operand to deallocate.
    pub fn get_memref(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }
}

/// Op to generate a memref by applying a function to generate the value at each index.
///
/// ### Operands(s)
/// | operand | description |
/// |-----|-------|
/// | `memref` | A memref value (pointer) to where the values will be generated. |
///
/// ### Regions
///   - A single region containing the body that computes the values of the memref.
///   The region takes as many arguments as the rank of the memref type,
///   each representing an index along the corresponding dimension. The body should
///   yield a single value that matches the element type of the memref.
#[pliron_op(
    name = "memref.generate",
    format = "operands(CharSpace(`,`)) region($0)",
    interfaces = [
        SingleBlockRegionInterface,
        OneRegionInterface,
        NRegionsInterface<1>,
        NResultsInterface<0>,
        NOpdsInterface<1>,
        AllOperandsOfType<RankedMemrefType>,
        YieldingRegions<YieldOp>,
    ],
    verifier = "succ"
)]
pub struct GenerateOp;

impl GenerateOp {
    /// Creates a new dynamically sized memref value.
    /// The `body_builder` function is called to populate the body of the region.
    /// It is provided with, as arguments, the current index values and an inserter
    /// (set to the end of the entry block). It must return the value yielded at that index.
    /// A [YieldOp] is automatically added at end of the body, taking this value as operand.
    pub fn new<State>(
        ctx: &mut Context,
        memref: Value,
        body_builder: fn(
            ctx: &mut Context,
            state: State,
            inserter: &mut dyn Inserter,
            indices: Vec<Value>,
        ) -> Value,
        body_builder_state: State,
    ) -> Self {
        let opop = Operation::new_op::<Self>(ctx, vec![], vec![memref], vec![], 1);

        let rank = {
            let memref_type = memref.get_type(ctx).deref(ctx);
            let memref_type = memref_type
                .downcast_ref::<RankedMemrefType>()
                .expect("The memref operand must be of ranked memref type");

            memref_type.rank()
        };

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

    /// Get the memref operand to which this op generates.
    pub fn get_destination_memref(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the ranked memref type of the memref operand.
    pub fn get_destination_memref_type(&self, ctx: &Context) -> TypedHandle<RankedMemrefType> {
        let memref_ty = self.get_destination_memref(ctx).get_type(ctx);
        TypedHandle::from_handle(memref_ty, ctx)
            .expect("The memref operand must be of ranked memref type")
    }
}

impl GenerateOpInterface for GenerateOp {
    fn get_generated_shape(&self, ctx: &Context) -> ShapedTypeHandle {
        self.get_destination_memref_type(ctx).into()
    }
}

/// Yield a single value from within a region.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `value` | any type |
#[pliron_op(
    name = "memref.yield",
    format = "$0",
    interfaces = [
        NResultsInterface<0>,
        OneOpdInterface,
        NOpdsInterface<1>,
        YieldingOp,
        IsTerminatorInterface
    ],
    verifier = "succ"
)]
pub struct YieldOp;

impl YieldOp {
    /// Creates a new `YieldOp` with the specified operand.
    pub fn new(ctx: &mut Context, value: Value) -> Self {
        Operation::new_op::<Self>(ctx, vec![], vec![value], vec![], 0)
    }
}

/// Op to store a value to a memref at specified indices.
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `value` | The value to store. Must be of the same element type as the memref. |
/// | `memref` | The memref to store to. |
/// | `indices` | One operand per dimension of the memref, indicating the index to store at along that dimension. Each index operand must be of type [Index](IndexType).
/// The number of index operands must match the rank of the memref.
#[pliron_op(
    name = "memref.store",
    interfaces = [
        NResultsInterface<0>,
        AtLeastNOpdsInterface<3>,
        OperandNOfType<1, RankedMemrefType>,
        OperandsMNOfType<2, {-1}, IndexType>,
    ]
)]
pub struct StoreOp;

impl Printable for StoreOp {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        let value = self.get_value(ctx);
        let memref = self.get_destination_memref(ctx);
        let indices = self.get_indices(ctx);
        write!(
            f,
            "{} {} to {}[{}]",
            Self::get_opid_static(),
            value.print(ctx, state),
            memref.print(ctx, state),
            iter_with_sep(indices.iter(), printable::ListSeparator::CharSpace(','))
                .print(ctx, state)
        )
    }
}

impl Parsable for StoreOp {
    type Arg = Vec<(Identifier, Location)>;
    type Parsed = OpObj;

    fn parse<'a>(
        state_stream: &mut parsable::StateStream<'a>,
        results: Self::Arg,
    ) -> parsable::ParseResult<'a, Self::Parsed> {
        let (value, memref, indices) = (
            ssa_opd_parser().skip(spaced(char::string("to"))),
            ssa_opd_parser().skip(spaces()),
            delimited_list_parser('[', ']', ',', ssa_opd_parser()),
        );

        let ((value, memref, indices), _) = (value, memref, indices)
            .parse_stream(state_stream)
            .into_result()?;
        let op = StoreOp::new(state_stream.state.ctx, value, memref, indices);
        process_parsed_ssa_defs(state_stream, &results, op.get_operation())?;
        Ok(OpObj::new(op)).into_parse_result()
    }
}

impl StoreOp {
    /// Creates a new `StoreOp` with the specified operands.
    pub fn new(ctx: &mut Context, value: Value, memref: Value, indices: Vec<Value>) -> Self {
        let mut operands = vec![value, memref];
        operands.extend(indices);
        Operation::new_op::<Self>(ctx, vec![], operands, vec![], 0)
    }

    /// Get the value operand to be stored.
    pub fn get_value(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the memref operand to which the value will be stored.
    pub fn get_destination_memref(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Get the index operands indicating where the value will be stored.
    pub fn get_indices(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(2).collect()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum StoreOpVerifyError {
    #[error("The first operand must be of the same type as the memref's element type")]
    FirstOperandNotSameTypeAsMemrefElementType,
    #[error(
        "The number of index operands must match the rank of the memref (expected {expected}, got {got})"
    )]
    NumIndicesDoesNotMatchMemrefRank { expected: usize, got: usize },
}

impl Verify for StoreOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);

        let value = self.get_value(ctx);
        let memref = self.get_destination_memref(ctx);
        let indices = self.get_indices(ctx);

        let memref_ty = memref.get_type(ctx).deref(ctx);
        let memref_ty = memref_ty
            .downcast_ref::<RankedMemrefType>()
            .expect("The second operand must be a ranked memref type");

        if value.get_type(ctx) != memref_ty.element_type() {
            return verify_err!(
                loc.clone(),
                StoreOpVerifyError::FirstOperandNotSameTypeAsMemrefElementType
            );
        }

        if indices.len() != memref_ty.rank() {
            return verify_err!(
                loc.clone(),
                StoreOpVerifyError::NumIndicesDoesNotMatchMemrefRank {
                    expected: memref_ty.rank(),
                    got: indices.len()
                }
            );
        }

        Ok(())
    }
}

/// Op to load a value from a memref at specified indices.
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `memref` | The memref to load from. |
/// | `indices` | One operand per dimension of the memref, indicating the index to load from along that dimension. Each index operand must be of type [Index](IndexType).
/// The number of index operands must match the rank of the memref.
///
/// ## Result(s)
/// | result | The loaded value. Must be of the same element type as the memref. |
#[pliron_op(
    name = "memref.load",
    interfaces = [
        NResultsInterface<1>,
        OneResultInterface,
        AtLeastNOpdsInterface<2>,
        OperandNOfType<0, RankedMemrefType>,
        OperandsMNOfType<1, {-1}, IndexType>,
    ],
)]
pub struct LoadOp;

impl Printable for LoadOp {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        let memref = self.get_source_memref(ctx);
        let indices = self.get_indices(ctx);
        write!(
            f,
            "{} = {} {}[{}] : {}",
            self.get_result(ctx).print(ctx, state),
            Self::get_opid_static(),
            memref.print(ctx, state),
            iter_with_sep(indices.iter(), printable::ListSeparator::CharSpace(','))
                .print(ctx, state),
            self.get_result(ctx).get_type(ctx).print(ctx, state)
        )
    }
}

impl Parsable for LoadOp {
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

        let op = LoadOp::new(state_stream.state.ctx, res_ty, memref, indices);

        process_parsed_ssa_defs(state_stream, &results, op.get_operation())?;
        Ok(OpObj::new(op)).into_parse_result()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LoadOpVerifyErr {
    #[error(
        "The number of index operands must match the rank of the memref (expected {expected}, got {got})"
    )]
    NumIndicesDoesNotMatchMemrefRank { expected: usize, got: usize },
    #[error("The result type must be the same as the memref's element type")]
    ResultTypeNotSameAsMemrefElementType,
}

impl Verify for LoadOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);

        let memref = self.get_source_memref(ctx);
        let indices = self.get_indices(ctx);
        let result_ty = self.get_result(ctx).get_type(ctx);

        let memref_ty = memref.get_type(ctx).deref(ctx);
        let memref_ty = memref_ty
            .downcast_ref::<RankedMemrefType>()
            .expect("The first operand must be a ranked memref type");

        if result_ty != memref_ty.element_type() {
            return verify_err!(loc, LoadOpVerifyErr::ResultTypeNotSameAsMemrefElementType);
        }

        if indices.len() != memref_ty.rank() {
            return verify_err!(
                loc.clone(),
                LoadOpVerifyErr::NumIndicesDoesNotMatchMemrefRank {
                    expected: memref_ty.rank(),
                    got: indices.len()
                }
            );
        }

        Ok(())
    }
}

impl LoadOp {
    /// Create a new `LoadOp` with the specified operands and result type.
    pub fn new(
        ctx: &mut Context,
        element_ty: TypeHandle,
        memref: Value,
        indices: Vec<Value>,
    ) -> Self {
        let mut operands = vec![memref];
        operands.extend(indices);
        Operation::new_op::<Self>(ctx, vec![element_ty], operands, vec![], 0)
    }

    /// Get the memref operand to load from.
    pub fn get_source_memref(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the index operands indicating where to load from.
    pub fn get_indices(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(1).collect()
    }
}

/// Op to query the runtime size of a memref dimension.
///
/// An index out of the range of the memref's rank is undefined behavior.
///
/// ## Operand(s)
/// | operand | description | type |
/// |-----|-------|----|
/// | `memref` | The memref to query | [RankedMemrefType] |
/// | `index` | The dimension index to query | [Index](IndexType) |
///
/// ## Result(s)
/// | result | description | type |
/// |-----|-------|----|
/// | `size` | The size of the queried dimension | [Index](IndexType) |
#[pliron_op(
    name = "memref.dim",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        ResultNOfType<0, IndexType>,
        NOpdsInterface<2>,
        OperandNOfType<0, RankedMemrefType>,
        OperandNOfType<1, IndexType>,
    ],
    format = "$0 `, ` $1 ` : ` type($0)",
    verifier = "succ"
)]
pub struct DimOp;

impl DimOp {
    /// Create a new `DimOp`.
    pub fn new(ctx: &mut Context, memref: Value, dim_index: Value) -> Self {
        Operation::new_op::<Self>(
            ctx,
            vec![IndexType::get(ctx).into()],
            vec![memref, dim_index],
            vec![],
            0,
        )
    }

    /// Get the memref operand.
    pub fn get_source_memref(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the dimension index operand.
    pub fn get_dimension_index(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }
}

/// Addition of two memrefs elementwise. The memrefs must have the same shape and element type.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `res` | The memref where the result will be stored. |
/// | `lhs` | The first memref value to add. |
/// | `rhs` | The second memref value to add. |
#[pliron_op(
    name = "memref.add",
    format = "$0 ` <- ` $1 ` + ` $2",
    interfaces = [
        NResultsInterface<0>,
        NOpdsInterface<3>,
        AllOperandsOfType<RankedMemrefType>,
        CompatibleShapesOp<RankedMemrefType>,
        AllResultsOfType<RankedMemrefType>,
        ElementWiseBinaryMemrefOpInterface,
    ],
    verifier = "succ"
)]
pub struct AddOp;

/// Subtraction of two memrefs elementwise. The memrefs must have the same shape and element type.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `res` | The memref where the result will be stored. |
/// | `lhs` | The first memref value to subtract from. |
/// | `rhs` | The second memref value to subtract. |
#[pliron_op(
    name = "memref.sub",
    format = "$0 ` <- ` $1 ` - ` $2",
    interfaces = [
        NResultsInterface<0>,
        NOpdsInterface<3>,
        AllOperandsOfType<RankedMemrefType>,
        CompatibleShapesOp<RankedMemrefType>,
        AllResultsOfType<RankedMemrefType>,
        ElementWiseBinaryMemrefOpInterface,
    ],
    verifier = "succ"
)]
pub struct SubOp;

/// Multiplication of two memrefs elementwise. The memrefs must have the same shape and element type.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `res` | The memref where the result will be stored. |
/// | `lhs` | The first memref value to multiply. |
/// | `rhs` | The second memref value to multiply. |
#[pliron_op(
    name = "memref.mul",
    format = "$0 ` <- ` $1 ` * ` $2",
    interfaces = [
        NResultsInterface<0>,
        NOpdsInterface<3>,
        AllOperandsOfType<RankedMemrefType>,
        CompatibleShapesOp<RankedMemrefType>,
        AllResultsOfType<RankedMemrefType>,
        ElementWiseBinaryMemrefOpInterface,
    ],
    verifier = "succ"
)]
pub struct MulOp;

/// Division of two memrefs elementwise. The memrefs must have the same shape and element type.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `res` | The memref where the result will be stored. |
/// | `lhs` | The dividend memref. |
/// | `rhs` | The divisor memref. |
#[pliron_op(
    name = "memref.div",
    format = "$0 ` <- ` $1 ` / ` $2",
    interfaces = [
        NResultsInterface<0>,
        NOpdsInterface<3>,
        AllOperandsOfType<RankedMemrefType>,
        CompatibleShapesOp<RankedMemrefType>,
        AllResultsOfType<RankedMemrefType>,
        ElementWiseBinaryMemrefOpInterface,
    ],
    verifier = "succ"
)]
pub struct DivOp;

/// Elementwise maximum of two memrefs.
///
/// The memrefs must have the same shape and element type.
///
/// - Floats: a NaN operand gives NaN, and `-0.0` is less than `+0.0` (IEEE 754-2019 `maximum`).
/// - Unsigned integers: unsigned comparison.
/// - Signed and signless integers: signed comparison.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `res` | The memref where the result will be stored. |
/// | `lhs` | The first memref. |
/// | `rhs` | The second memref. |
#[pliron_op(
    name = "memref.max",
    format = "$0 ` <- max(` $1 `, ` $2 `)`",
    interfaces = [
        NResultsInterface<0>,
        NOpdsInterface<3>,
        AllOperandsOfType<RankedMemrefType>,
        CompatibleShapesOp<RankedMemrefType>,
        AllResultsOfType<RankedMemrefType>,
        ElementWiseBinaryMemrefOpInterface,
    ],
    verifier = "succ"
)]
pub struct MaxOp;

/// Elementwise minimum of two memrefs.
///
/// The memrefs must have the same shape and element type.
///
/// - Floats: a NaN operand gives NaN, and `-0.0` is less than `+0.0` (IEEE 754-2019 `minimum`).
/// - Unsigned integers: unsigned comparison.
/// - Signed and signless integers: signed comparison.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `res` | The memref where the result will be stored. |
/// | `lhs` | The first memref. |
/// | `rhs` | The second memref. |
#[pliron_op(
    name = "memref.min",
    format = "$0 ` <- min(` $1 `, ` $2 `)`",
    interfaces = [
        NResultsInterface<0>,
        NOpdsInterface<3>,
        AllOperandsOfType<RankedMemrefType>,
        CompatibleShapesOp<RankedMemrefType>,
        AllResultsOfType<RankedMemrefType>,
        ElementWiseBinaryMemrefOpInterface,
    ],
    verifier = "succ"
)]
pub struct MinOp;

/// Define an elementwise unary memref op on float element types.
macro_rules! float_unary_memref_op {
    ($(#[$doc:meta])* $name:literal, $format:literal, $op:ident) => {
        $(#[$doc])*
        ///
        /// ## Operand(s)
        /// | operand | description |
        /// |-----|-------|
        /// | `res` | The memref where the result will be stored. |
        /// | `input` | The input memref. |
        #[pliron_op(
            name = $name,
            format = $format,
            interfaces = [
                NResultsInterface<0>,
                NOpdsInterface<2>,
                AllOperandsOfType<RankedMemrefType>,
                CompatibleShapesOp<RankedMemrefType>,
                AllResultsOfType<RankedMemrefType>,
                ElementWiseUnaryMemrefOpInterface,
                AllOperandsElementImplsTy<dyn FloatTypeInterface>,
            ],
            verifier = "succ"
        )]
        pub struct $op;
    };
}

float_unary_memref_op!(
    /// Elementwise base-e exponential of a float memref.
    "memref.exp",
    "$0 ` <- exp(` $1 `)`",
    ExpOp
);

float_unary_memref_op!(
    /// Elementwise natural logarithm of a float memref.
    "memref.log",
    "$0 ` <- log(` $1 `)`",
    LogOp
);

float_unary_memref_op!(
    /// Elementwise square root of a float memref.
    "memref.sqrt",
    "$0 ` <- sqrt(` $1 `)`",
    SqrtOp
);

/// [Reduction](ReductionOpInterface) of a memref into an accumulator memref.
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `input` | The memref to reduce. |
/// | `accum` | The accumulator memref, which this op updates. |
#[pliron_op(
    name = "memref.reduce",
    format = "`<` attr($memref_reduction_kind, $ReductionKindAttr) `> ` attr($memref_reduction_dims, $ReductionDimsAttr) ` ` $0 ` into ` $1",
    interfaces = [
        NResultsInterface<0>,
        NOpdsInterface<2>,
        AllOperandsOfType<RankedMemrefType>,
        ReductionOpInterface<RankedMemrefType>,
    ],
    verifier = "succ"
)]
pub struct ReduceOp;

impl ReduceOp {
    /// Create a new [ReduceOp] that reduces `reduced_dims` of `input` into `accum` with `kind`.
    pub fn new(
        ctx: &mut Context,
        kind: ReductionKindAttr,
        reduced_dims: Vec<usize>,
        input: Value,
        accum: Value,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![], vec![input, accum], vec![], 0);
        op.set_reduction(ctx, kind, reduced_dims);
        op
    }
}

/// Matrix multiplication op for memrefs with accumulation.
/// Computes `result[i,j] = accum[i,j] + sum_k(lhs[i,k] * rhs[k,j])`.
/// `lhs` has shape [M, K], `rhs` has shape [K, N], and `accum` has shape [M, N].
///
/// ## Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `lhs` | Left-hand side memref of shape [M, K]. |
/// | `rhs` | Right-hand side memref of shape [K, N]. |
/// | `accum` | Accumulator memref of shape [M, N]. |
///
/// ## Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | A memref aliasing `accum`, containing `lhs * rhs + accum`. |
#[pliron_op(
    name = "memref.matmul",
    format = "$0 `, ` $1 `, ` $2 ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        NOpdsInterface<3>,
        AllResultsOfType<RankedMemrefType>,
        AllOperandsOfType<RankedMemrefType>,
    ],
)]
pub struct MatMulOp;

#[derive(Debug, thiserror::Error)]
pub enum MatMulOpVerifyErr {
    #[error("MatMulOp operands must be 2D ranked memrefs")]
    OperandNot2DMemref,
    #[error("MatMulOp operands must all have the same element type")]
    ElementTypeMismatch,
    #[error("MatMulOp lhs inner dim K ({lhs_k}) must match rhs outer dim K ({rhs_k})")]
    InnerDimMismatch { lhs_k: usize, rhs_k: usize },
    #[error("MatMulOp result dim {dim} (={result_d}) must match expected {expected}")]
    ResultDimMismatch {
        dim: usize,
        result_d: usize,
        expected: usize,
    },
}

impl Verify for MatMulOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        use crate::memref::type_interfaces::Dimension;
        let loc = self.loc(ctx);
        let lhs = self.get_lhs_memref(ctx);
        let rhs = self.get_rhs_memref(ctx);
        let accum = self.get_accum_memref(ctx);
        let result = self.get_result_memref(ctx);

        let accum_ty_ref = accum.get_type(ctx);
        let accum_binding = accum_ty_ref.deref(ctx);
        let accum_ty = accum_binding
            .downcast_ref::<RankedMemrefType>()
            .ok_or_else(|| verify_error!(loc.clone(), MatMulOpVerifyErr::OperandNot2DMemref))?;
        let lhs_ty_ref = lhs.get_type(ctx);
        let lhs_binding = lhs_ty_ref.deref(ctx);
        let lhs_ty = lhs_binding
            .downcast_ref::<RankedMemrefType>()
            .ok_or_else(|| verify_error!(loc.clone(), MatMulOpVerifyErr::OperandNot2DMemref))?;
        let rhs_ty_ref = rhs.get_type(ctx);
        let rhs_binding = rhs_ty_ref.deref(ctx);
        let rhs_ty = rhs_binding
            .downcast_ref::<RankedMemrefType>()
            .ok_or_else(|| verify_error!(loc.clone(), MatMulOpVerifyErr::OperandNot2DMemref))?;
        let result_ty_ref = result.get_type(ctx);
        let result_binding = result_ty_ref.deref(ctx);
        let result_ty = result_binding
            .downcast_ref::<RankedMemrefType>()
            .ok_or_else(|| verify_error!(loc.clone(), MatMulOpVerifyErr::OperandNot2DMemref))?;

        if accum_ty.rank() != 2 || lhs_ty.rank() != 2 || rhs_ty.rank() != 2 || result_ty.rank() != 2
        {
            return verify_err!(loc, MatMulOpVerifyErr::OperandNot2DMemref);
        }

        let elem_ty = lhs_ty.element_type();
        if rhs_ty.element_type() != elem_ty
            || accum_ty.element_type() != elem_ty
            || result_ty.element_type() != elem_ty
        {
            return verify_err!(loc, MatMulOpVerifyErr::ElementTypeMismatch);
        }

        let accum_shape = accum_ty.shape();
        let lhs_shape = lhs_ty.shape();
        let rhs_shape = rhs_ty.shape();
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

        // result must match accum shape: M and N dims must match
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
        Ok(())
    }
}

impl MatMulOp {
    /// Create a new [MatMulOp].
    pub fn new(ctx: &mut Context, lhs: Value, rhs: Value, accum: Value) -> Self {
        Operation::new_op::<Self>(
            ctx,
            vec![accum.get_type(ctx)],
            vec![lhs, rhs, accum],
            vec![],
            0,
        )
    }

    /// Get the result memref value.
    pub fn get_result_memref(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_result(0)
    }

    /// Get the left-hand side memref operand.
    pub fn get_lhs_memref(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    /// Get the right-hand side memref operand.
    pub fn get_rhs_memref(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }

    /// Get the accumulator memref operand.
    pub fn get_accum_memref(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(2)
    }
}

/// User-facing representation of a slice parameter (offset, size, or step).
/// Can be either a static constant or a dynamic value.
#[derive(Clone, Debug)]
pub enum SliceParam {
    /// A static usize constant value
    Static(usize),
    /// A dynamic Index value
    Dynamic(Value),
}

impl SliceParam {
    /// Convert to a [Dimension](crate::memref::type_interfaces::Dimension).
    pub fn dimension(&self) -> crate::memref::type_interfaces::Dimension {
        match self {
            Self::Static(v) => crate::memref::type_interfaces::Dimension::Static(*v),
            Self::Dynamic(_) => crate::memref::type_interfaces::Dimension::Dynamic,
        }
    }
}

impl Printable for SliceParam {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        match self {
            SliceParam::Static(val) => write!(f, "{}", val),
            SliceParam::Dynamic(opd) => write!(f, "{}", opd.print(ctx, state)),
        }
    }
}

impl Parsable for SliceParam {
    type Arg = ();
    type Parsed = SliceParam;

    fn parse<'a>(
        state_stream: &mut parsable::StateStream<'a>,
        _arg: Self::Arg,
    ) -> parsable::ParseResult<'a, Self::Parsed> {
        attempt(ssa_opd_parser().map(SliceParam::Dynamic))
            .or(int_parser::<usize>().map(SliceParam::Static))
            .parse_stream(state_stream)
            .into()
    }
}

/// Copy one memref into another memref of the same logical shape.
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `destination` | The destination memref to write into. |
/// | `source` | The source memref to copy from. |
#[pliron_op(
    name = "memref.copy",
    format = "$0 ` <- ` $1",
    interfaces = [
        NResultsInterface<0>,
        NOpdsInterface<2>,
        AllOperandsOfType<RankedMemrefType>,
    ],
)]
pub struct CopyOp;

#[derive(Debug, thiserror::Error)]
pub enum CopyOpVerifyErr {
    #[error("CopyOp operands must have the same element type")]
    ElementTypeMismatch,
    #[error("CopyOp operands must have the same rank")]
    RankMismatch,
    #[error("CopyOp operands must have compatible shapes")]
    IncompatibleShapes,
}

impl Verify for CopyOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let destination = self.destination(ctx);
        let source = self.source(ctx);

        let destination_ty_ptr = destination.get_type(ctx);
        let destination_ty_binding = destination_ty_ptr.deref(ctx);
        let destination_ty = destination_ty_binding
            .downcast_ref::<RankedMemrefType>()
            .expect("CopyOp destination must be ranked memref type");
        let source_ty_ptr = source.get_type(ctx);
        let source_ty_binding = source_ty_ptr.deref(ctx);
        let source_ty = source_ty_binding
            .downcast_ref::<RankedMemrefType>()
            .expect("CopyOp source must be ranked memref type");

        if destination_ty.element_type() != source_ty.element_type() {
            return verify_err!(loc.clone(), CopyOpVerifyErr::ElementTypeMismatch);
        }

        if destination_ty.rank() != source_ty.rank() {
            return verify_err!(loc.clone(), CopyOpVerifyErr::RankMismatch);
        }

        for (dst_dim, src_dim) in destination_ty.shape().iter().zip(source_ty.shape().iter()) {
            if let (
                crate::memref::type_interfaces::Dimension::Static(dst),
                crate::memref::type_interfaces::Dimension::Static(src),
            ) = (dst_dim, src_dim)
                && dst != src
            {
                return verify_err!(loc, CopyOpVerifyErr::IncompatibleShapes);
            }
        }

        Ok(())
    }
}

impl CopyOp {
    pub fn new(ctx: &mut Context, destination: Value, source: Value) -> Self {
        Operation::new_op::<Self>(ctx, vec![], vec![destination, source], vec![], 0)
    }

    pub fn destination(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    pub fn source(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(1)
    }
}

/// Create a view into an existing memref by adjusting offset, sizes, strides
/// and possibly dropping static unit-sized slice dimensions.
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `source` | The source memref to view. |
/// | `dynamic_offsets` | Zero or more [Index](IndexType) operands for dynamic offsets. |
/// | `dynamic_sizes` | Zero or more [Index](IndexType) operands for dynamic sizes. |
/// | `dynamic_steps` | Zero or more [Index](IndexType) operands for dynamic steps. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The computed subview memref. |
#[pliron_op(
    name = "memref.subview",
    interfaces = [
        NResultsInterface<1>,
        OneResultInterface,
        ResultNOfType<0, RankedMemrefType>,
        OperandNOfType<0, RankedMemrefType>,
        OperandsMNOfType<1, {-1}, IndexType>,
    ],
    attributes = (
        memref_subview_slice_params: SliceParamsAttr,
        memref_subview_dropped_dims: DroppedDimsAttr
    )
)]
pub struct SubviewOp;

impl Printable for SubviewOp {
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

        let dropped_dims = self.dropped_dims(ctx);
        if !dropped_dims.is_empty() {
            write!(
                f,
                " drop [{}]",
                list_with_sep(&dropped_dims, ListSeparator::CharSpace(',')).print(ctx, state)
            )?;
        }

        write!(f, " : {}", self.result_type(ctx).print(ctx, state))
    }
}

impl Parsable for SubviewOp {
    type Arg = Vec<(Identifier, Location)>;
    type Parsed = OpObj;

    fn parse<'a>(
        state_stream: &mut parsable::StateStream<'a>,
        results: Self::Arg,
    ) -> parsable::ParseResult<'a, Self::Parsed> {
        let (source, offsets, sizes, steps, dropped_dims, result_ty) = (
            ssa_opd_parser().skip(spaces()),
            delimited_list_parser('[', ']', ',', SliceParam::parser(())).skip(spaces()),
            delimited_list_parser('[', ']', ',', SliceParam::parser(())).skip(spaces()),
            delimited_list_parser('[', ']', ',', SliceParam::parser(())),
            optional(attempt(
                spaced(char::string("drop")).with(delimited_list_parser(
                    '[',
                    ']',
                    ',',
                    usize::parser(()),
                )),
            )),
            spaced(char::string(":")).with(TypedHandle::<RankedMemrefType>::parser(())),
        );

        let ((source, offsets, sizes, steps, dropped_dims, result_ty), _) =
            (source, offsets, sizes, steps, dropped_dims, result_ty)
                .parse_stream(state_stream)
                .into_result()?;

        let op = SubviewOp::new_with_result_type(
            state_stream.state.ctx,
            source,
            offsets,
            sizes,
            steps,
            dropped_dims.unwrap_or_default(),
            result_ty,
        );

        process_parsed_ssa_defs(state_stream, &results, op.get_operation())?;
        Ok(OpObj::new(op)).into_parse_result()
    }
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum SubviewOpVerifyErr {
    #[error("SubviewOp result rank must be the source rank minus the number of dropped dimensions")]
    ResultSourceRankMismatch,
    #[error("SubviewOp: Dropped dimensions must be in increasing order and less than the rank")]
    InvalidDroppedDims,
    #[error("SubviewOp: Dropped dimension {dim} must have a static size of one")]
    DroppedDimNotUnit { dim: usize },
    #[error(
        "SubviewOp: Number of dynamic operands ({got}) does not match number of dynamic parameters ({expected})"
    )]
    NumDynamicOperandsMismatch { expected: usize, got: usize },
    #[error(
        "SubviewOp: Number of offsets ({got}) does not match rank of source memref ({expected})"
    )]
    NumOffsetsMismatch { expected: usize, got: usize },
    #[error("SubviewOp: Number of sizes ({got}) does not match rank of source memref ({expected})")]
    NumSizesMismatch { expected: usize, got: usize },
    #[error("SubviewOp: Number of steps ({got}) does not match rank of source memref ({expected})")]
    NumStepsMismatch { expected: usize, got: usize },
    #[error("SubviewOp: Missing memref_subview_slice_params attribute")]
    MissingSliceParamsAttr,
    #[error("SubviewOp: Static step values must be non-zero (got 0 at dimension {dim})")]
    InvalidStaticStep { dim: usize },
    #[error("Subview result type must match the inferred element type, shape, and layout")]
    ResultTypeMismatch,
}

impl Verify for SubviewOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let op_ref = self.get_operation().deref(ctx);
        let mut operands = op_ref.operands();

        let source_operand = operands
            .next()
            .expect("SubviewOp must have a source operand");

        let source_ty_ptr = source_operand.get_type(ctx);
        let source_ty_binding = source_ty_ptr.deref(ctx);
        let source_ty = source_ty_binding
            .downcast_ref::<RankedMemrefType>()
            .expect("SubviewOp source must be ranked memref type");
        let result_ty_ptr = self.result_type(ctx);
        let result_ty_binding = result_ty_ptr.deref(ctx);
        let result_ty = result_ty_binding
            .downcast_ref::<RankedMemrefType>()
            .expect("SubviewOp result must be ranked memref type");

        let rank = source_ty.rank();

        let slice_params = self
            .get_attr_memref_subview_slice_params(ctx)
            .ok_or_else(|| {
                verify_error!(loc.clone(), SubviewOpVerifyErr::MissingSliceParamsAttr)
            })?;

        if slice_params.offsets.len() != rank {
            return verify_err!(
                loc,
                SubviewOpVerifyErr::NumOffsetsMismatch {
                    expected: rank,
                    got: slice_params.offsets.len()
                }
            );
        }
        if slice_params.sizes.len() != rank {
            return verify_err!(
                loc,
                SubviewOpVerifyErr::NumSizesMismatch {
                    expected: rank,
                    got: slice_params.sizes.len()
                }
            );
        }
        if slice_params.steps.len() != rank {
            return verify_err!(
                loc,
                SubviewOpVerifyErr::NumStepsMismatch {
                    expected: rank,
                    got: slice_params.steps.len()
                }
            );
        }

        for (dim, step) in slice_params.steps.iter().enumerate() {
            if let SliceParamAttr::Static(0) = step {
                return verify_err!(loc, SubviewOpVerifyErr::InvalidStaticStep { dim });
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
                SubviewOpVerifyErr::NumDynamicOperandsMismatch {
                    expected: total_dynamic,
                    got: remaining_operands.len()
                }
            );
        }

        let dropped_dims = self.dropped_dims(ctx);
        if !dropped_dims.is_sorted_by(|a, b| a < b) || dropped_dims.iter().any(|dim| *dim >= rank) {
            return verify_err!(loc, SubviewOpVerifyErr::InvalidDroppedDims);
        }
        if let Some(dim) = dropped_dims
            .iter()
            .find(|dim| slice_params.sizes[**dim] != SliceParamAttr::Static(1))
        {
            return verify_err!(loc, SubviewOpVerifyErr::DroppedDimNotUnit { dim: *dim });
        }
        if result_ty.rank() != rank - dropped_dims.len() {
            return verify_err!(loc, SubviewOpVerifyErr::ResultSourceRankMismatch);
        }
        let dimensions = |params: &[SliceParamAttr]| {
            params
                .iter()
                .map(|p| match p {
                    SliceParamAttr::Static(v) => {
                        crate::memref::type_interfaces::Dimension::Static(*v)
                    }
                    SliceParamAttr::OperandIdx(_) => {
                        crate::memref::type_interfaces::Dimension::Dynamic
                    }
                })
                .collect::<Vec<_>>()
        };
        let sizes = dimensions(&slice_params.sizes);
        let layout = subview_layout(
            source_ty.shape(),
            source_ty.layout(),
            &dimensions(&slice_params.offsets),
            &sizes,
            &dimensions(&slice_params.steps),
            &dropped_dims,
        );
        if result_ty.element_type() != source_ty.element_type()
            || result_ty.shape() != &drop_dims(&sizes, &dropped_dims)
            || result_ty.layout() != &layout
        {
            return verify_err!(loc, SubviewOpVerifyErr::ResultTypeMismatch);
        }

        Ok(())
    }
}

/// Remove the entries at `dropped_dims` from `values`.
fn drop_dims<T: Clone>(values: &[T], dropped_dims: &[usize]) -> Vec<T> {
    values
        .iter()
        .enumerate()
        .filter(|(dim, _)| !dropped_dims.contains(dim))
        .map(|(_, value)| value.clone())
        .collect()
}

impl SubviewOp {
    /// Create a new `SubviewOp` with the result type inferred.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        offsets: Vec<SliceParam>,
        sizes: Vec<SliceParam>,
        steps: Vec<SliceParam>,
        dropped_dims: Vec<usize>,
    ) -> Self {
        let (element_type, source_shape, source_layout) = {
            let source_ty = source.get_type(ctx);
            let source_ty = source_ty.deref(ctx);
            let source_ty = source_ty
                .downcast_ref::<RankedMemrefType>()
                .expect("Subview source must be ranked");
            (
                source_ty.element_type(),
                source_ty.shape().clone(),
                source_ty.layout().clone(),
            )
        };
        let dimensions =
            |params: &[SliceParam]| params.iter().map(SliceParam::dimension).collect::<Vec<_>>();
        let slice_shape = dimensions(&sizes);
        let layout = subview_layout(
            &source_shape,
            &source_layout,
            &dimensions(&offsets),
            &slice_shape,
            &dimensions(&steps),
            &dropped_dims,
        );
        let result_type = RankedMemrefType::get(
            ctx,
            element_type,
            drop_dims(&slice_shape, &dropped_dims),
            layout,
        );

        Self::new_with_result_type(
            ctx,
            source,
            offsets,
            sizes,
            steps,
            dropped_dims,
            result_type,
        )
    }

    /// Create a new `SubviewOp` with an explicit result type.
    pub fn new_with_result_type(
        ctx: &mut Context,
        source: Value,
        offsets: Vec<SliceParam>,
        sizes: Vec<SliceParam>,
        steps: Vec<SliceParam>,
        dropped_dims: Vec<usize>,
        result_type: TypedHandle<RankedMemrefType>,
    ) -> Self {
        let mut operands = vec![source];
        let mut offset_attrs = Vec::new();
        let mut size_attrs = Vec::new();
        let mut step_attrs = Vec::new();

        for offset in offsets {
            match offset {
                SliceParam::Static(val) => offset_attrs.push(SliceParamAttr::Static(val)),
                SliceParam::Dynamic(val) => {
                    offset_attrs.push(SliceParamAttr::OperandIdx(operands.len()));
                    operands.push(val);
                }
            }
        }

        for size in sizes {
            match size {
                SliceParam::Static(val) => size_attrs.push(SliceParamAttr::Static(val)),
                SliceParam::Dynamic(val) => {
                    size_attrs.push(SliceParamAttr::OperandIdx(operands.len()));
                    operands.push(val);
                }
            }
        }

        for step in steps {
            match step {
                SliceParam::Static(val) => step_attrs.push(SliceParamAttr::Static(val)),
                SliceParam::Dynamic(val) => {
                    step_attrs.push(SliceParamAttr::OperandIdx(operands.len()));
                    operands.push(val);
                }
            }
        }

        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], operands, vec![], 0);
        op.set_attr_memref_subview_slice_params(
            ctx,
            SliceParamsAttr {
                offsets: offset_attrs,
                sizes: size_attrs,
                steps: step_attrs,
            },
        );
        op.set_attr_memref_subview_dropped_dims(ctx, DroppedDimsAttr(dropped_dims));
        op
    }

    /// Get the source memref operand.
    pub fn source(&self, ctx: &Context) -> Value {
        self.get_operation().deref(ctx).get_operand(0)
    }

    // Helper function to convert slice parameter attributes into user-facing `SliceParam` values.
    fn slice_attr_to_params(&self, ctx: &Context, attrs: &[SliceParamAttr]) -> Vec<SliceParam> {
        let op_ref = self.get_operation().deref(ctx);
        attrs
            .iter()
            .map(|attr| match attr {
                SliceParamAttr::Static(val) => SliceParam::Static(*val),
                SliceParamAttr::OperandIdx(idx) => SliceParam::Dynamic(op_ref.get_operand(*idx)),
            })
            .collect()
    }

    /// Get the slice offsets as user-facing `SliceParam` values.
    pub fn slice_offsets(&self, ctx: &Context) -> Vec<SliceParam> {
        let attrs = self
            .get_attr_memref_subview_slice_params(ctx)
            .expect("SubviewOp must have memref_subview_slice_params attribute");
        self.slice_attr_to_params(ctx, &attrs.offsets)
    }

    /// Get the slice sizes as user-facing `SliceParam` values.
    pub fn slice_sizes(&self, ctx: &Context) -> Vec<SliceParam> {
        let attrs = self
            .get_attr_memref_subview_slice_params(ctx)
            .expect("SubviewOp must have memref_subview_slice_params attribute");
        self.slice_attr_to_params(ctx, &attrs.sizes)
    }

    /// Get the slice steps as user-facing `SliceParam` values.
    pub fn slice_steps(&self, ctx: &Context) -> Vec<SliceParam> {
        let attrs = self
            .get_attr_memref_subview_slice_params(ctx)
            .expect("SubviewOp must have memref_subview_slice_params attribute");
        self.slice_attr_to_params(ctx, &attrs.steps)
    }

    /// Get dimensions that were dropped from the source dimensions.
    pub fn dropped_dims(&self, ctx: &Context) -> Vec<usize> {
        self.get_attr_memref_subview_dropped_dims(ctx)
            .map(|attr| attr.0.clone())
            .unwrap_or_default()
    }

    /// Get the dynamic operand values for the slice parameters, in the order they appear as operands.
    pub fn dynamic_operands(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(1).collect()
    }
}

/// Reshape a memref to a new shape by creating a new descriptor view over
/// the same underlying storage. This operation does not copy elements.
///
/// The source and result must both have:
/// - identity [layouts](crate::memref::layout::MemrefLayout),
/// - the same element type,
/// - the same total element count.
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `source` | The source ranked memref to reshape from. |
/// | `dynamic_dimensions` | One [Index](IndexType) operand per dynamic dimension in the result type. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | A reshaped ranked memref descriptor that aliases the source storage. |
#[pliron_op(
    name = "memref.reshape",
    format = "operands(CharSpace(`,`)) ` : ` type($0)",
    interfaces = [
        OneResultInterface,
        NResultsInterface<1>,
        OperandNOfType<0, RankedMemrefType>,
        ResultNOfType<0, RankedMemrefType>,
        ResultNImplsTy<0, dyn ShapedType>,
        ReshapeOpInterface<RankedMemrefType>,
    ],
)]
pub struct ReshapeOp;

#[op_interface_impl]
impl DynamicDimensionOperandsOp for ReshapeOp {
    fn get_dynamic_dimensions(&self, ctx: &Context) -> Vec<Value> {
        self.get_operation().deref(ctx).operands().skip(1).collect()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ReshapeOpVerifyErr {
    #[error("Reshape source must have identity layout")]
    NonIdentitySource,
    #[error("Reshape result must have identity layout")]
    NonIdentityResult,
}

impl Verify for ReshapeOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        if self
            .get_source(ctx)
            .get_type(ctx)
            .deref(ctx)
            .downcast_ref::<RankedMemrefType>()
            .expect("Reshape source must be ranked")
            .layout()
            .is_some()
        {
            return verify_err!(self.loc(ctx), ReshapeOpVerifyErr::NonIdentitySource);
        }
        if self
            .result_type(ctx)
            .deref(ctx)
            .downcast_ref::<RankedMemrefType>()
            .expect("Reshape result must be ranked")
            .layout()
            .is_some()
        {
            return verify_err!(self.loc(ctx), ReshapeOpVerifyErr::NonIdentityResult);
        }
        Ok(())
    }
}

impl ReshapeOp {
    /// Create a new `ReshapeOp`.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        dynamic_dimensions: Vec<Value>,
        result_type: TypedHandle<RankedMemrefType>,
    ) -> Self {
        let mut operands = vec![source];
        operands.extend(dynamic_dimensions);
        Operation::new_op::<Self>(ctx, vec![result_type.into()], operands, vec![], 0)
    }
}

/// [Permute](crate::memref::layout::permute) the dimensions of a memref by the given
/// [permutation](PermutationAttr), so that for each source index `j`,
/// `result[permute(j, permutation)] = source[j]`.
///
/// See MLIR's [memref.transpose](https://mlir.llvm.org/docs/Dialects/MemRef/#memreftranspose-memreftransposeop).
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `source` | The source ranked memref. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The transposed memref. |
#[pliron_op(
    name = "memref.transpose",
    format = "$0 ` ` attr($memref_transpose_permutation, $PermutationAttr) ` : ` type($0)",
    interfaces = [
        OneOpdInterface,
        OneResultInterface,
        OperandNOfType<0, RankedMemrefType>,
        ResultNOfType<0, RankedMemrefType>,
        TransposeOpInterface<RankedMemrefType>,
    ],
)]
pub struct TransposeOp;

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum TransposeOpVerifyErr {
    #[error("Transpose result layout must be the permuted source layout")]
    ResultLayoutMismatch,
}

impl Verify for TransposeOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let source_ty = self.source(ctx).get_type(ctx);
        let source_ty = source_ty.deref(ctx);
        let source_ty = source_ty
            .downcast_ref::<RankedMemrefType>()
            .expect("Transpose source must be ranked");
        let result_ty = self.result_type(ctx);
        let result_ty = result_ty.deref(ctx);
        let result_ty = result_ty
            .downcast_ref::<RankedMemrefType>()
            .expect("Transpose result must be ranked");
        if *result_ty.layout()
            != transpose_layout(
                source_ty.shape(),
                source_ty.layout(),
                &self.permutation(ctx),
            )
        {
            return verify_err!(self.loc(ctx), TransposeOpVerifyErr::ResultLayoutMismatch);
        }
        Ok(())
    }
}

impl TransposeOp {
    /// Create a new `TransposeOp` with the result type inferred.
    pub fn new(ctx: &mut Context, source: Value, permutation: Vec<usize>) -> Self {
        let result_type = {
            let source_ty = source.get_type(ctx);
            let source_ty = source_ty.deref(ctx);
            let source_ty = source_ty
                .downcast_ref::<RankedMemrefType>()
                .expect("Transpose source must be ranked");
            RankedMemrefType::get(
                ctx,
                source_ty.element_type(),
                permute(source_ty.shape(), &permutation),
                transpose_layout(source_ty.shape(), source_ty.layout(), &permutation),
            )
        };
        let op = Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![source], vec![], 0);
        op.set_permutation(ctx, permutation);
        op
    }
}

/// Holds a memref at module scope. Use [GetGlobalOp] to get a memref for it.
#[pliron_op(
    name = "memref.global",
    format = "`@` attr($builtin_sym_name, $IdentifierAttr) ` : ` attr($memref_global_type, $TypeAttr) \
        ` ` attr($memref_global_constant, $BoolAttr, label($constant), delimiters(`[`, `]`)) \
        ` ` opt_attr($memref_global_initializer, $DenseElementsAttr, label($init), delimiters(`[`, `]`))",
    interfaces = [
        NOpdsInterface<0>,
        NResultsInterface<0>,
        SymbolOpInterface,
    ],
    attributes = (
        memref_global_type: TypeAttr,
        memref_global_initializer: DenseElementsAttr,
        memref_global_constant: BoolAttr
    ),
)]
pub struct GlobalOp;

#[derive(Debug, thiserror::Error)]
pub enum GlobalOpVerifyErr {
    #[error("A global requires identity layout")]
    NonIdentityLayout,
    #[error("memref.global does not have a type attribute")]
    MissingType,
    #[error("memref.global of type {ty} has a value attribute of type {value}")]
    ValueTypeMismatch { ty: String, value: String },
    #[error("memref.global @{0} must be of a ranked memref type with a fully static shape")]
    NotAStaticMemref(String),
}

impl GlobalOp {
    /// Make a [GlobalOp] named `name` of type `ty`.
    pub fn new(
        ctx: &mut Context,
        name: Identifier,
        ty: TypedHandle<RankedMemrefType>,
        initializer: Option<DenseElementsAttr>,
        is_constant: bool,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![], vec![], vec![], 0);
        op.set_symbol_name(ctx, name);
        op.set_attr_memref_global_type(ctx, TypeAttr::new(ty.into()));
        op.set_attr_memref_global_constant(ctx, is_constant.into());
        if let Some(value) = initializer {
            op.set_attr_memref_global_initializer(ctx, value);
        }
        op
    }

    /// Is this global a constant?
    pub fn is_constant(&self, ctx: &Context) -> bool {
        self.get_attr_memref_global_constant(ctx)
            .is_some_and(|attr| bool::from(attr.clone()))
    }

    /// Get this global's initializer, if it has one.
    /// The [Ref] is a borrow of the containing [Operation] object.
    ///
    /// Use [pliron::dyn_clone::clone_box] to clone the value if required.
    pub fn initializer<'a>(&self, ctx: &'a Context) -> Option<Ref<'a, DenseElementsAttr>> {
        self.get_attr_memref_global_initializer(ctx)
    }

    /// Move this global's initializer out of it, if it has one.
    ///
    /// **WARNING**: `self` becomes a declaration, with no initializer.
    pub fn take_initializer(&self, ctx: &Context) -> Option<DenseElementsAttr> {
        self.get_operation()
            .deref_mut(ctx)
            .attributes
            .0
            .remove(&global_op_attr_names::ATTR_KEY_MEMREF_GLOBAL_INITIALIZER)
            .map(|initializer| {
                *initializer
                    .downcast::<DenseElementsAttr>()
                    .expect("the initializer of a memref.global must be a DenseElementsAttr")
            })
    }

    /// Get the memref type of this global.
    pub fn memref_type(&self, ctx: &Context) -> TypedHandle<RankedMemrefType> {
        let ty = pliron::r#type::Typed::get_type(
            &*self
                .get_attr_memref_global_type(ctx)
                .expect("memref.global must have a type attribute"),
            ctx,
        );
        TypedHandle::<RankedMemrefType>::from_handle(ty, ctx)
            .expect("memref.global must be of a ranked memref type")
    }
}

impl Verify for GlobalOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(ty_attr) = self.get_attr_memref_global_type(ctx) else {
            return verify_err!(loc, GlobalOpVerifyErr::MissingType);
        };
        let ty = pliron::r#type::Typed::get_type(&*ty_attr, ctx);
        if let Some(value) = self.get_attr_memref_global_initializer(ctx) {
            // The type of the attribute and that of the global must match.
            if TypeHandle::from(value.ty()) != ty {
                return verify_err!(
                    loc,
                    GlobalOpVerifyErr::ValueTypeMismatch {
                        ty: ty.disp(ctx).to_string(),
                        value: TypeHandle::from(value.ty()).disp(ctx).to_string(),
                    }
                );
            }
        }
        if ty
            .deref(ctx)
            .downcast_ref::<RankedMemrefType>()
            .is_some_and(|ty| ty.layout().is_some())
        {
            return verify_err!(loc, GlobalOpVerifyErr::NonIdentityLayout);
        }
        let is_static_memref = ty
            .deref(ctx)
            .downcast_ref::<RankedMemrefType>()
            .is_some_and(|memref_ty| memref_ty.has_static_shape());
        if !is_static_memref {
            return verify_err!(
                loc,
                GlobalOpVerifyErr::NotAStaticMemref(self.get_symbol_name(ctx).to_string())
            );
        }
        Ok(())
    }
}

/// Op to get a memref for a [GlobalOp].
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | A memref for the named global. |
#[pliron_op(
    name = "memref.get_global",
    format = "`@` attr($memref_global_name, $IdentifierAttr) ` : ` type($0)",
    interfaces = [
        NOpdsInterface<0>,
        NResultsInterface<1>,
        OneResultInterface,
        ResultNOfType<0, RankedMemrefType>,
    ],
    attributes = (memref_global_name: IdentifierAttr),
)]
pub struct GetGlobalOp;

#[derive(Debug, thiserror::Error)]
pub enum GetGlobalOpVerifyErr {
    #[error("A global reference requires identity layout")]
    NonIdentityLayout,
    #[error("memref.get_global does not have a global name attribute")]
    MissingGlobalName,
    #[error("memref.get_global refers to @{0}, which is not a memref.global of the symbol table")]
    NotAGlobal(String),
    #[error("memref.get_global of type {result} refers to @{name}, which is of type {global}")]
    TypeMismatch {
        name: String,
        result: String,
        global: String,
    },
}

impl GetGlobalOp {
    /// Create a new [GetGlobalOp] for the global `name`, of type `result_ty`.
    pub fn new(
        ctx: &mut Context,
        name: Identifier,
        result_ty: TypedHandle<RankedMemrefType>,
    ) -> Self {
        let op = Operation::new_op::<Self>(ctx, vec![result_ty.into()], vec![], vec![], 0);
        op.set_attr_memref_global_name(ctx, IdentifierAttr::new(name));
        op
    }

    /// Get the name of the global that this op refers to.
    pub fn global_name(&self, ctx: &Context) -> Identifier {
        self.get_attr_memref_global_name(ctx)
            .expect("memref.get_global must have a global name attribute")
            .as_ref()
            .clone()
    }
}

impl Verify for GetGlobalOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        if self.get_attr_memref_global_name(ctx).is_none() {
            return verify_err!(self.loc(ctx), GetGlobalOpVerifyErr::MissingGlobalName);
        }
        if self
            .result_type(ctx)
            .deref(ctx)
            .downcast_ref::<RankedMemrefType>()
            .expect("Global reference result must be ranked")
            .layout()
            .is_some()
        {
            return verify_err!(self.loc(ctx), GetGlobalOpVerifyErr::NonIdentityLayout);
        }
        Ok(())
    }
}

#[op_interface_impl]
impl SymbolUserOpInterface for GetGlobalOp {
    fn used_symbols(&self, ctx: &Context) -> Vec<Identifier> {
        vec![self.global_name(ctx)]
    }

    fn verify_symbol_uses(
        &self,
        ctx: &Context,
        symbol_tables: &mut SymbolTableCollection,
    ) -> Result<()> {
        let loc = self.loc(ctx);
        let name = self.global_name(ctx);

        let global = symbol_tables
            .lookup_symbol_in_nearest_table(ctx, self.get_operation(), &name)
            .and_then(|symbol| Operation::get_op::<GlobalOp>(symbol.get_operation(), ctx));
        let Some(global) = global else {
            return verify_err!(loc, GetGlobalOpVerifyErr::NotAGlobal(name.to_string()));
        };

        let result_ty = self.result_type(ctx);
        if global.memref_type(ctx).to_handle() != result_ty {
            return verify_err!(
                loc,
                GetGlobalOpVerifyErr::TypeMismatch {
                    name: name.to_string(),
                    result: result_ty.disp(ctx).to_string(),
                    global: global.memref_type(ctx).disp(ctx).to_string(),
                }
            );
        }
        Ok(())
    }
}

/// Remove static layout information without a copy or a descriptor change.
///
/// ### Operand(s)
/// | operand | description |
/// |-----|-------|
/// | `source` | The ranked memref to cast. |
///
/// ### Result(s)
/// | result | description |
/// |-----|-------|
/// | `result` | The same descriptor with less static layout information. |
#[pliron_op(
    name = "memref.cast",
    format = "$0 ` : ` type($0)",
    interfaces = [OneOpdInterface, NOpdsInterface<1>, OneResultInterface, NResultsInterface<1>, OperandNOfType<0, RankedMemrefType>, ResultNOfType<0, RankedMemrefType>],
)]
pub struct MemrefCastOp;

#[derive(Debug, thiserror::Error)]
pub enum MemrefCastOpVerifyErr {
    #[error("Cast element types must match")]
    ElementTypeMismatch,
    #[error("Cast shapes must match")]
    ShapeMismatch,
    #[error("A cast cannot add static layout information")]
    IncompatibleLayout,
}

impl MemrefCastOp {
    /// Make a cast to the given result type.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        result_type: TypedHandle<RankedMemrefType>,
    ) -> Self {
        Operation::new_op::<Self>(ctx, vec![result_type.into()], vec![source], vec![], 0)
    }
}

impl Verify for MemrefCastOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let source = self.get_operand(ctx).get_type(ctx);
        let source = source.deref(ctx);
        let source = source
            .downcast_ref::<RankedMemrefType>()
            .expect("Cast source must be a ranked memref");
        let result = self.result_type(ctx);
        let result = result.deref(ctx);
        let result = result
            .downcast_ref::<RankedMemrefType>()
            .expect("Cast result must be a ranked memref");
        if source.element_type() != result.element_type() {
            return verify_err!(self.loc(ctx), MemrefCastOpVerifyErr::ElementTypeMismatch);
        }
        if source.shape() != result.shape() {
            return verify_err!(self.loc(ctx), MemrefCastOpVerifyErr::ShapeMismatch);
        }
        if !is_cast_compatible(source.layout(), result.layout(), source.shape()) {
            return verify_err!(self.loc(ctx), MemrefCastOpVerifyErr::IncompatibleLayout);
        }
        Ok(())
    }
}
