// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-tensor contributors

//! Translate tensor to memref

use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attributes::TypeAttr,
        op_interfaces::{
            OneOpdInterface, OneResultInterface, OperandSegmentInterface,
            SingleBlockRegionInterface,
        },
        ops::{ConstantOp as BuiltinConstantOp, FuncOp},
        type_interfaces::FloatTypeInterface,
        type_interfaces::FunctionTypeInterface,
        types::{FunctionType, IntegerType},
    },
    context::{Context, Ptr},
    derive::{op_interface_impl, type_interface_impl},
    identifier::Identifier,
    input_error,
    irbuild::{
        dialect_conversion::{DialectConversionRewriter, OperandsInfo},
        inserter::{Inserter, OpInsertionPoint},
        rewriter::Rewriter,
    },
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    printable::Printable,
    result::Result,
    symbol_table::nearest_symbol_table,
    r#type::{TypeHandle, Typed, TypedHandle, type_cast, type_impls},
    value::{Use, Value},
};
use pliron_common_dialects::{
    cf::{
        op_interfaces::YieldingRegions,
        ops::{ForOp, IfOp, NDForOp},
    },
    index::ops::{IndexAddOp, IndexConstantOp, IndexDivUOp, IndexMulOp},
};
use pliron_llvm::ops::{
    FPExtOp, FPToSIOp, FPToUIOp, FPTruncOp, SExtOp, SIToFPOp, TruncOp, UIToFPOp, ZExtOp,
};
use pliron_llvm::{
    attributes::FastmathFlagsAttr,
    op_interfaces::{CastOpInterface, CastOpWithNNegInterface, FastMathFlags},
};

use crate::{
    memref::{
        self, ToMemrefType,
        attributes::DenseElementsAttr,
        layout::{MemrefLayout, subview_layout, transpose_layout},
        materialize::{
            materialize_dim_size, materialize_dim_size_as_slice_param,
            materialize_dynamic_dim_size, materialize_dynamic_dim_sizes, materialize_slice_param,
            materialize_slice_param_product,
        },
        op_interfaces::{
            DynamicDimensionOperandsOp, ElementWiseBinaryMemrefOpInterface,
            ElementWiseUnaryMemrefOpInterface, ReductionOpInterface, ReshapeOpInterface,
            TransposeOpInterface,
        },
        ops::{
            CopyOp as MemrefCopyOp, GetGlobalOp as MemrefGetGlobalOp, GlobalOp as MemrefGlobalOp,
            MatMulOp as MemrefMatMulOp, ReshapeOp as MemrefReshapeOp, SliceParam,
            SubviewOp as MemrefSubviewOp, TransposeOp as MemrefTransposeOp, YieldOp,
        },
        type_interfaces::{Dimension, MultiDimensionalType, Shape, ShapedType, expect_shaped_type},
        types::RankedMemrefType,
    },
    tensor::{
        attributes::{ConvParamsAttr, PoolParamsAttr, ReductionKindAttr, WindowParamsAttr},
        bufferize::{
            Alias, AliasKind, BufferRelation, BufferizableOpInterface, BufferizerState,
            copy_to_identity_buffer,
        },
        op_interfaces::{
            ElementWiseBinaryTensorOpInterface, ElementWiseUnaryTensorOpInterface,
            WindowOpInterface,
        },
        ops::{
            AddOp, BatchMatMulOp, BroadcastOp, ConstantOp, ConvOp, DimOp, DivOp, ElementwiseCastOp,
            EmptyOp, ErfOp, ExpOp, ExtractOp, ExtractSliceOp as TensorExtractSliceOp, GenerateOp,
            InsertSliceOp as TensorInsertSliceOp, LogOp, MatMulOp, MaxOp, MinOp, MulOp, PoolOp,
            ReduceOp, ReshapeOp as TensorReshapeOp, SplatOp, SqrtOp, SubOp,
            TransposeOp as TensorTransposeOp,
        },
        types::RankedTensorType,
    },
};

#[type_interface_impl]
impl ToMemrefType for RankedTensorType {
    fn convert(&self, ctx: &Context) -> Result<TypeHandle> {
        let memref_ty = RankedMemrefType::get(ctx, self.element_type(), self.shape().clone(), None);
        Ok(memref_ty.into())
    }
}

/// The scalar (per-element) cast kind of an [ElementwiseCastOp].
#[derive(Clone, Copy)]
pub(crate) enum ScalarCastKind {
    Identity,
    FPTrunc,
    FPExt,
    Trunc,
    SExt,
    ZExt,
    FPToSI,
    FPToUI,
    SIToFP,
    UIToFP,
}

#[derive(thiserror::Error, Debug)]
pub enum ElementwiseCastConversionErr {
    #[error("unsupported element-wise cast from {from} to {to}")]
    Unsupported { from: String, to: String },
}

/// Determine the [ScalarCastKind] from `from` to `to`, each an integer or a float type.
///
/// For integer types, signedness is determined by `input_is_signed` and `result_is_signed`.
pub(crate) fn scalar_cast_kind(
    ctx: &Context,
    from: TypeHandle,
    to: TypeHandle,
    input_is_signed: bool,
    result_is_signed: bool,
) -> Result<ScalarCastKind> {
    if from == to {
        return Ok(ScalarCastKind::Identity);
    }
    let from_ref = from.deref(ctx);
    let to_ref = to.deref(ctx);
    let from_int = from_ref.downcast_ref::<IntegerType>();
    let to_int = to_ref.downcast_ref::<IntegerType>();
    let from_float = type_cast::<dyn FloatTypeInterface>(&*from_ref);
    let to_float = type_cast::<dyn FloatTypeInterface>(&*to_ref);
    let kind = match (from_int, to_int, from_float, to_float) {
        (Some(from), Some(to), _, _) if from.width() > to.width() => ScalarCastKind::Trunc,
        (Some(from), Some(to), _, _) if from.width() < to.width() && input_is_signed => {
            ScalarCastKind::SExt
        }
        (Some(from), Some(to), _, _) if from.width() < to.width() => ScalarCastKind::ZExt,
        (None, None, Some(from_float), Some(to_float)) => {
            let from_bits = from_float.get_semantics().bits;
            let to_bits = to_float.get_semantics().bits;
            if from_bits > to_bits {
                ScalarCastKind::FPTrunc
            } else if from_bits < to_bits {
                ScalarCastKind::FPExt
            } else {
                ScalarCastKind::Identity
            }
        }
        (None, Some(_), Some(_), _) if result_is_signed => ScalarCastKind::FPToSI,
        (None, Some(_), Some(_), _) => ScalarCastKind::FPToUI,
        (Some(_), None, _, Some(_)) if input_is_signed => ScalarCastKind::SIToFP,
        (Some(_), None, _, Some(_)) => ScalarCastKind::UIToFP,
        _ => {
            return Err(pliron::input_error_noloc!(
                ElementwiseCastConversionErr::Unsupported {
                    from: from.disp(ctx).to_string(),
                    to: to.disp(ctx).to_string()
                }
            ));
        }
    };
    Ok(kind)
}

/// Convert a tensor type (which must implement [ToMemrefType]) to its
/// memref equivalent. Returns an error if it cannot do the conversion.
fn tensor_type_to_memref_type(
    ty: TypeHandle,
    ctx: &Context,
) -> Result<TypedHandle<RankedMemrefType>> {
    TypedHandle::<RankedMemrefType>::from_handle(memref::to_memref_type(ty, ctx)?, ctx)
}

#[derive(thiserror::Error, Debug)]
pub enum ConstantOpConversionErr {
    #[error("Nearest symbol table not found")]
    NearestSymbolTableNotFound,
}

/// Build a name for a constant global from its shaped type. The caller should unique the name.
fn constant_global_name(ctx: &Context, value: &DenseElementsAttr) -> Identifier {
    use core::fmt::Write;

    let mut name = String::from("__constant_");
    let shaped_ty = value.ty();
    let shaped_ty = shaped_ty.deref(ctx);
    for dim in shaped_ty.shape() {
        let Dimension::Static(size) = dim else {
            panic!("A constant global must have a fully static shape");
        };
        let _ = write!(name, "{size}x");
    }
    let element_ty = shaped_ty.element_type();
    let element_name = Identifier::from(element_ty.deref(ctx).get_type_id().name.clone());
    let _ = write!(name, "{element_name}_{}B", value.element_size(ctx));
    name.try_into()
        .expect("What we just built must be a valid identifier")
}

/// Create a [MemrefGlobalOp] that holds `value` in the symbol table nearest to `op`.
/// Return its name.
fn create_constant_global(
    ctx: &mut Context,
    bufferizer_state: &mut BufferizerState,
    op: Ptr<Operation>,
    memref_ty: TypedHandle<RankedMemrefType>,
    value: DenseElementsAttr,
) -> Result<Identifier> {
    let symbol_table_op = nearest_symbol_table(ctx, op).ok_or_else(|| {
        input_error!(
            op.deref(ctx).loc(),
            ConstantOpConversionErr::NearestSymbolTableNotFound
        )
    })?;
    let symbol_table = bufferizer_state
        .symbol_tables
        .get_symbol_table(ctx, symbol_table_op);

    // Build a new identifier from an existing one and a counter suffic.
    let append_count = |id, count| {
        id + format!("_{count}")
            .try_into()
            .expect("_i must be an Identifier")
    };

    // Come up with a name for this global and unique it.
    let hint = constant_global_name(ctx, &value);
    let mut name = append_count(hint.clone(), bufferizer_state.name_counter);
    while symbol_table.lookup(&name).is_some() {
        bufferizer_state.name_counter += 1;
        name = append_count(hint.clone(), bufferizer_state.name_counter);
    }
    bufferizer_state.name_counter += 1;

    // Create and insert the global in the symbol table (op).
    let global = MemrefGlobalOp::new(ctx, name.clone(), memref_ty, Some(value), true);
    symbol_table.insert(ctx, Box::new(global), None)?;
    Ok(name)
}

/// A constant bufferizes to a [MemrefGlobalOp] at module scope and a
/// [MemrefGetGlobalOp] at the original operation's position.
///
/// For example (the syntax is illustrative):
///
/// ```text
/// %c = tensor.constant dense<[1, 2, 3, 4]> : tensor<2x2xi32>
/// ```
///
/// becomes:
///
/// ```text
/// memref.global private constant @__constant_2x2x... : memref<2x2xi32>
/// %c = memref.get_global @__constant_2x2x... : memref<2x2xi32>
/// ```
///
/// A splat constant bufferizes to a new writable buffer filled with its element.
///
/// ```text
/// %z = tensor.constant splat 0.0 : tensor<4x8xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %zero = builtin.constant 0.0 : f32
/// %z = memref.alloc() : memref<4x8xf32>
/// memref.generate %z {
///   ^bb0(%i, %j): memref.yield %zero
/// }
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for ConstantOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn is_writable(&self, ctx: &Context, _value: Value) -> bool {
        // While a general constant becomes a non-writable global,
        // a splat bufferizes to a new writable buffer.
        self.value(ctx).is_splat(ctx)
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let memref_ty = tensor_type_to_memref_type(self.get_result(ctx).get_type(ctx), ctx)?;
        if self.value(ctx).is_splat(ctx) {
            let element = {
                let value = self.value(ctx);
                value
                    .element_type(ctx)
                    .deref(ctx)
                    .element_attr(ctx, value.element_data(ctx, 0))
            };
            let element = BuiltinConstantOp::new(ctx, element);
            rewriter.append_op(ctx, &element);
            let alloc = alloc_filled_buffer(
                ctx,
                rewriter,
                bufferizer_state,
                memref_ty,
                vec![],
                element.get_result(ctx),
            )?;
            rewriter.replace_operation(ctx, self.get_operation(), alloc);
            return Ok(());
        }
        // `take_value` here makes `self` incorrect, but we delete `self` right after.
        let mut value = self.take_value(ctx);
        value.set_type(ctx, memref_ty.into())?;
        let name = create_constant_global(
            ctx,
            bufferizer_state,
            self.get_operation(),
            memref_ty,
            value,
        )?;

        let get_global = MemrefGetGlobalOp::new(ctx, name, memref_ty);
        rewriter.append_op(ctx, &get_global);
        rewriter.replace_operation(ctx, self.get_operation(), get_global.get_operation());
        Ok(())
    }
}

#[derive(thiserror::Error, Debug)]
pub enum GenerateOpConversionErr {
    #[error("Unsupported induction variable type for GenerateOp conversion")]
    UnsupportedIVType,
}

/// Lowers a tensor generator to an allocation followed by a memref generator.
/// The body is moved over and its tensor indices become memref indices:
///
/// ```text
/// %t = tensor.generate %n : tensor<?xi32> {
///   ^bb0(%i): tensor.yield %i
/// }
/// ```
///
/// becomes approximately:
///
/// ```text
/// %buffer = memref.alloc(%n) : memref<?xi32>
/// memref.generate %buffer {
///   ^bb0(%i): memref.yield %i
/// }
/// // %t is replaced by %buffer
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for GenerateOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_ty = tensor_type_to_memref_type(self.get_result(ctx).get_type(ctx), ctx)?;

        let alloc = bufferizer_state.tmm.create_memref_alloc(
            ctx,
            result_ty,
            self.dynamic_dimensions(ctx),
        )?;
        rewriter.append_operation(ctx, alloc.get_operation());

        let yield_op = self.get_yield(ctx, 0);

        struct State<'a> {
            yield_op: YieldOp,
            rewriter: &'a mut DialectConversionRewriter,
            source_body: Ptr<BasicBlock>,
        }
        let generate_op = memref::ops::GenerateOp::new(
            ctx,
            alloc.get_result(ctx),
            |ctx, state, inserter, indices: Vec<Value>| {
                let source_body = state.source_body;

                // Replace uses of the source block's arguments with the
                // memref.generate's induction variables.
                let source_args: Vec<_> = source_body.deref(ctx).arguments().collect();
                for (source_arg, idx) in source_args.iter().zip(indices.iter()) {
                    state
                        .rewriter
                        .replace_value_uses_with(ctx, *source_arg, *idx);
                }

                // Move all of the source block's operations into the memref.generate entry block.
                let entry_block = inserter
                    .get_insertion_block(ctx)
                    .expect("Inserter must be set to entry block");
                let body_ops: Vec<_> = source_body.deref(ctx).iter(ctx).collect();
                for op in body_ops {
                    state.rewriter.move_operation(
                        ctx,
                        op,
                        OpInsertionPoint::AtBlockEnd(entry_block),
                    );
                }

                let yield_value = state.yield_op.get_operand(ctx);
                // Remove the previous yield as the memref GenerateOp will add a new one.
                state
                    .rewriter
                    .erase_operation(ctx, state.yield_op.get_operation());
                yield_value
            },
            State {
                yield_op,
                rewriter,
                source_body: self.get_body(ctx, 0),
            },
        );
        rewriter.append_op(ctx, &generate_op);
        rewriter.replace_operation(ctx, self.get_operation(), alloc.get_operation());

        Ok(())
    }
}

/// Lowers a broadcast to a new buffer filled by indexed loads from the source.
///
/// The source index omits added leading dimensions and is set to zero in
/// dimensions of static size one.
///
/// A dynamic source dimension is read at the result index (`tensor.broadcast`
/// requires that dimension to have the same size as the result dimension).
///
/// ```text
/// %result = tensor.broadcast %source, %rows : tensor<?x1xf32> to tensor<?x4xf32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// %result = memref.alloc(%rows) : memref<?x4xf32>
/// memref.generate %result {
///   ^bb0(%i, %j):
///     %value = memref.load %source[%i, 0]
///     memref.yield %value
/// }
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for BroadcastOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }
    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }
    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let source = self.source(ctx);
        let source_ty = TypedHandle::<RankedMemrefType>::from_handle(source.get_type(ctx), ctx)?;
        let source_shape = source_ty.deref(ctx).shape().clone();
        let result_ty = tensor_type_to_memref_type(self.get_result(ctx).get_type(ctx), ctx)?;
        let result_shape = result_ty.deref(ctx).shape().clone();
        let rank_offset = result_shape.rank() - source_shape.rank();
        let alloc = bufferizer_state.tmm.create_memref_alloc(
            ctx,
            result_ty,
            self.get_dynamic_dimensions(ctx),
        )?;
        rewriter.append_operation(ctx, alloc.get_operation());
        struct State {
            source: Value,
            source_shape: Shape,
            rank_offset: usize,
            element_type: TypeHandle,
        }
        let element_type = source_ty.deref(ctx).element_type();
        let generate = memref::ops::GenerateOp::new(
            ctx,
            alloc.get_result(ctx),
            |ctx, state, inserter, indices| {
                let mut source_indices = Vec::with_capacity(state.source_shape.rank());
                for (i, dim) in state.source_shape.iter().enumerate() {
                    if matches!(dim, Dimension::Static(1)) {
                        let zero = IndexConstantOp::new(ctx, 0);
                        source_indices.push(zero.get_result(ctx));
                        inserter.append_op(ctx, &zero);
                    } else {
                        source_indices.push(indices[i + state.rank_offset]);
                    }
                }
                let load =
                    memref::ops::LoadOp::new(ctx, state.element_type, state.source, source_indices);
                let value = load.get_result(ctx);
                inserter.append_op(ctx, &load);
                value
            },
            State {
                source,
                source_shape,
                rank_offset,
                element_type,
            },
        );
        rewriter.append_op(ctx, &generate);
        rewriter.replace_operation(ctx, self.get_operation(), alloc.get_operation());
        Ok(())
    }
}

/// Lowers an empty tensor to a new uninitialized buffer:
///
/// ```text
/// %result = tensor.empty %rows : tensor<?x8xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %result = memref.alloc(%rows) : memref<?x8xf32>
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for EmptyOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }
    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }
    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_ty = tensor_type_to_memref_type(self.get_result(ctx).get_type(ctx), ctx)?;
        let alloc = bufferizer_state.tmm.create_memref_alloc(
            ctx,
            result_ty,
            self.get_dynamic_dimensions(ctx),
        )?;
        rewriter.append_operation(ctx, alloc.get_operation());
        rewriter.replace_operation(ctx, self.get_operation(), alloc.get_operation());
        Ok(())
    }
}

/// Lowers a splat to a new buffer whose generator yields the same scalar at
/// every index:
///
/// ```text
/// %result = tensor.splat %value : tensor<4x8xf32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// %result = memref.alloc() : memref<4x8xf32>
/// memref.generate %result {
///   ^bb0(%i, %j): memref.yield %value
/// }
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for SplatOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }
    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }
    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_ty = tensor_type_to_memref_type(self.get_result(ctx).get_type(ctx), ctx)?;
        let dynamic_dimensions = self.get_dynamic_dimensions(ctx);
        let value = self.value(ctx);
        let alloc = alloc_filled_buffer(
            ctx,
            rewriter,
            bufferizer_state,
            result_ty,
            dynamic_dimensions,
            value,
        )?;
        rewriter.replace_operation(ctx, self.get_operation(), alloc);
        Ok(())
    }
}

/// Allocate a new buffer of `memref_ty`, with `dynamic_dimensions`,
/// and fill it with the scalar `value`.
fn alloc_filled_buffer(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    bufferizer_state: &mut BufferizerState,
    memref_ty: TypedHandle<RankedMemrefType>,
    dynamic_dimensions: Vec<Value>,
    value: Value,
) -> Result<Ptr<Operation>> {
    let alloc = bufferizer_state
        .tmm
        .create_memref_alloc(ctx, memref_ty, dynamic_dimensions)?;
    rewriter.append_operation(ctx, alloc.get_operation());
    let generate = memref::ops::GenerateOp::new(
        ctx,
        alloc.get_result(ctx),
        |_ctx, value, _inserter, _indices| value,
        value,
    );
    rewriter.append_op(ctx, &generate);
    Ok(alloc.get_operation())
}

/// Lowers an element-wise cast to an allocation and a generated loop of scalar
/// loads and LLVM casts. For example, a signed integer widening:
///
/// ```text
/// %result = tensor.elementwise_cast signed %input
///     : tensor<4xi8> to tensor<4xi32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// %result = memref.alloc() : memref<4xi32>
/// memref.generate %result {
///   ^bb0(%i):
///     %value = memref.load %input[%i]
///     %wide = llvm.sext %value : i8 to i32
///     memref.yield %wide
/// }
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for ElementwiseCastOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }
    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }
    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.get_operand(ctx);
        let input_ty = TypedHandle::<RankedMemrefType>::from_handle(input.get_type(ctx), ctx)?;
        let result_ty = tensor_type_to_memref_type(self.get_result(ctx).get_type(ctx), ctx)?;
        let from = input_ty.deref(ctx).element_type();
        let to = result_ty.deref(ctx).element_type();
        let signedness = self.signedness(ctx);
        let kind = scalar_cast_kind(
            ctx,
            from,
            to,
            signedness.input_is_signed,
            signedness.result_is_signed,
        )?;
        let dynamic_dimensions = materialize_dynamic_dim_sizes(ctx, rewriter, input);
        let alloc = bufferizer_state
            .tmm
            .create_memref_alloc(ctx, result_ty, dynamic_dimensions)?;
        rewriter.append_operation(ctx, alloc.get_operation());
        struct State {
            input: Value,
            from: TypeHandle,
            to: TypeHandle,
            kind: ScalarCastKind,
        }
        let generate = memref::ops::GenerateOp::new(
            ctx,
            alloc.get_result(ctx),
            |ctx, state, inserter, indices| {
                let load = memref::ops::LoadOp::new(ctx, state.from, state.input, indices);
                let loaded = load.get_result(ctx);
                inserter.append_op(ctx, &load);
                if matches!(state.kind, ScalarCastKind::Identity) {
                    return loaded;
                }
                let cast = match state.kind {
                    ScalarCastKind::FPTrunc => {
                        let op = FPTruncOp::new(ctx, loaded, state.to);
                        op.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
                        op.get_operation()
                    }
                    ScalarCastKind::FPExt => {
                        let op = FPExtOp::new(ctx, loaded, state.to);
                        op.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
                        op.get_operation()
                    }
                    ScalarCastKind::Trunc => TruncOp::new(ctx, loaded, state.to).get_operation(),
                    ScalarCastKind::SExt => SExtOp::new(ctx, loaded, state.to).get_operation(),
                    ScalarCastKind::ZExt => {
                        ZExtOp::new_with_nneg(ctx, loaded, state.to, false).get_operation()
                    }
                    ScalarCastKind::FPToSI => FPToSIOp::new(ctx, loaded, state.to).get_operation(),
                    ScalarCastKind::FPToUI => FPToUIOp::new(ctx, loaded, state.to).get_operation(),
                    ScalarCastKind::SIToFP => SIToFPOp::new(ctx, loaded, state.to).get_operation(),
                    ScalarCastKind::UIToFP => {
                        UIToFPOp::new_with_nneg(ctx, loaded, state.to, false).get_operation()
                    }
                    ScalarCastKind::Identity => unreachable!(),
                };
                let value = cast.deref(ctx).get_result(0);
                inserter.append_operation(ctx, cast);
                value
            },
            State {
                input,
                from,
                to,
                kind,
            },
        );
        rewriter.append_op(ctx, &generate);
        rewriter.replace_operation(ctx, self.get_operation(), alloc.get_operation());
        Ok(())
    }
}

/// An extraction reads one element from the source buffer:
///
/// ```text
/// %v = tensor.extract %t[%i, %j]
/// ```
///
/// becomes:
///
/// ```text
/// %v = memref.load %t[%i, %j]
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for ExtractOp {
    fn operand_bufferizes_to_memory_read(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.get_operation().deref(ctx).get_operand_as_use(0) == opd
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let operand = self.get_tensor_operand(ctx);
        let indices = self.get_index_operands(ctx);
        let result_ty = self.get_result(ctx).get_type(ctx);

        // Create a LoadOp to extract the value from the memref.
        let load_op = memref::ops::LoadOp::new(ctx, result_ty, operand, indices.clone());
        rewriter.append_op(ctx, &load_op);
        rewriter.replace_operation(ctx, self.get_operation(), load_op.get_operation());
        Ok(())
    }
}

/// Lowers `tensor.dim` to `memref.dim` of the tensor's buffer:
///
/// ```text
/// %dim_size = tensor.dim %t, %i : index.index
/// ```
///
/// becomes:
///
/// ```text
/// %dim_size = memref.dim %t_buffer, %i : index.index
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for DimOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        // A dimension query reads the shape of the buffer, but not its elements.
        false
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let dim_op = memref::ops::DimOp::new(
            ctx,
            self.get_source_tensor(ctx),
            self.get_dimension_index(ctx),
        );
        rewriter.append_op(ctx, &dim_op);
        rewriter.replace_operation(ctx, self.get_operation(), dim_op.get_operation());
        Ok(())
    }
}

/// Allocate a new buffer for the tensor `result`.
/// The sizes of its dynamic dimensions are taken from `shape_source`.
fn alloc_result_buffer(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    bufferizer_state: &mut BufferizerState,
    result: Value,
    shape_source: Value,
) -> Result<Ptr<Operation>> {
    let result_ty = tensor_type_to_memref_type(result.get_type(ctx), ctx)?;
    let elem_ty = result_ty.deref(ctx).element_type();
    let result_shape = result_ty.deref(ctx).shape().clone();
    let dynamic_dim_operands = result_shape
        .iter()
        .enumerate()
        .filter_map(|(i, dim)| {
            if let Dimension::Dynamic = dim {
                Some(materialize_dynamic_dim_size(ctx, rewriter, shape_source, i))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let result_ty = RankedMemrefType::get(ctx, elem_ty, result_shape, None);

    let alloc = bufferizer_state
        .tmm
        .create_memref_alloc(ctx, result_ty, dynamic_dim_operands)?;
    rewriter.append_operation(ctx, alloc.get_operation());
    Ok(alloc.get_operation())
}

/// Shared lowering for elementwise binary ops ([ElementWiseBinaryTensorOpInterface]).
/// A new buffer is allocated for the result:
///
/// ```text
/// %sum = tensor.add %lhs, %rhs : tensor<4x?xf32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// %sum = memref.alloc(%dynamic_size) : memref<4x?xf32>
/// memref.add %sum, %lhs, %rhs
/// ```
trait ElementWiseBinaryTensorOpToMemref: ElementWiseBinaryTensorOpInterface {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let lhs = self.get_operation().deref(ctx).get_operand(0);
        let rhs = self.get_operation().deref(ctx).get_operand(1);
        let alloc =
            alloc_result_buffer(ctx, rewriter, bufferizer_state, self.get_result(ctx), lhs)?;
        let res = alloc.deref(ctx).get_result(0);
        let op = self.build_memref_op(ctx, res, lhs, rhs);
        rewriter.append_operation(ctx, op);
        rewriter.replace_operation(ctx, self.get_operation(), alloc);
        Ok(())
    }

    fn build_memref_op(
        &self,
        ctx: &mut Context,
        res: Value,
        lhs: Value,
        rhs: Value,
    ) -> Ptr<Operation>;
}

impl ElementWiseBinaryTensorOpToMemref for AddOp {
    fn build_memref_op(
        &self,
        ctx: &mut Context,
        res: Value,
        lhs: Value,
        rhs: Value,
    ) -> Ptr<Operation> {
        memref::ops::AddOp::new(ctx, res, lhs, rhs).get_operation()
    }
}

impl ElementWiseBinaryTensorOpToMemref for SubOp {
    fn build_memref_op(
        &self,
        ctx: &mut Context,
        res: Value,
        lhs: Value,
        rhs: Value,
    ) -> Ptr<Operation> {
        memref::ops::SubOp::new(ctx, res, lhs, rhs).get_operation()
    }
}

impl ElementWiseBinaryTensorOpToMemref for MulOp {
    fn build_memref_op(
        &self,
        ctx: &mut Context,
        res: Value,
        lhs: Value,
        rhs: Value,
    ) -> Ptr<Operation> {
        memref::ops::MulOp::new(ctx, res, lhs, rhs).get_operation()
    }
}

impl ElementWiseBinaryTensorOpToMemref for DivOp {
    fn build_memref_op(
        &self,
        ctx: &mut Context,
        res: Value,
        lhs: Value,
        rhs: Value,
    ) -> Ptr<Operation> {
        memref::ops::DivOp::new(ctx, res, lhs, rhs).get_operation()
    }
}

impl ElementWiseBinaryTensorOpToMemref for MaxOp {
    fn build_memref_op(
        &self,
        ctx: &mut Context,
        res: Value,
        lhs: Value,
        rhs: Value,
    ) -> Ptr<Operation> {
        memref::ops::MaxOp::new(ctx, res, lhs, rhs).get_operation()
    }
}

impl ElementWiseBinaryTensorOpToMemref for MinOp {
    fn build_memref_op(
        &self,
        ctx: &mut Context,
        res: Value,
        lhs: Value,
        rhs: Value,
    ) -> Ptr<Operation> {
        memref::ops::MinOp::new(ctx, res, lhs, rhs).get_operation()
    }
}

/// Shared lowering for elementwise unary ops ([ElementWiseUnaryTensorOpInterface]).
/// A new buffer is allocated for the result:
///
/// ```text
/// %r = tensor.exp %input : tensor<4x?xf32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// %r = memref.alloc(%dynamic_size) : memref<4x?xf32>
/// memref.exp %r <- exp(%input)
/// ```
trait ElementWiseUnaryTensorOpToMemref: ElementWiseUnaryTensorOpInterface {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.get_operand(ctx);
        let alloc =
            alloc_result_buffer(ctx, rewriter, bufferizer_state, self.get_result(ctx), input)?;
        let res = alloc.deref(ctx).get_result(0);
        let op = self.build_memref_op(ctx, res, input);
        rewriter.append_operation(ctx, op);
        rewriter.replace_operation(ctx, self.get_operation(), alloc);
        Ok(())
    }

    fn build_memref_op(&self, ctx: &mut Context, res: Value, input: Value) -> Ptr<Operation>;
}

impl ElementWiseUnaryTensorOpToMemref for ExpOp {
    fn build_memref_op(&self, ctx: &mut Context, res: Value, input: Value) -> Ptr<Operation> {
        memref::ops::ExpOp::new(ctx, res, input).get_operation()
    }
}

impl ElementWiseUnaryTensorOpToMemref for LogOp {
    fn build_memref_op(&self, ctx: &mut Context, res: Value, input: Value) -> Ptr<Operation> {
        memref::ops::LogOp::new(ctx, res, input).get_operation()
    }
}

impl ElementWiseUnaryTensorOpToMemref for SqrtOp {
    fn build_memref_op(&self, ctx: &mut Context, res: Value, input: Value) -> Ptr<Operation> {
        memref::ops::SqrtOp::new(ctx, res, input).get_operation()
    }
}

impl ElementWiseUnaryTensorOpToMemref for ErfOp {
    fn build_memref_op(&self, ctx: &mut Context, res: Value, input: Value) -> Ptr<Operation> {
        memref::ops::ErfOp::new(ctx, res, input).get_operation()
    }
}

macro_rules! impl_non_aliasing_bufferizable {
    ($op_ty:ty, $to_memref:ident) => {
        #[op_interface_impl]
        impl BufferizableOpInterface for $op_ty {
            fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
                true
            }

            fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
                false
            }

            fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
                vec![]
            }

            fn rewrite(
                &self,
                ctx: &mut Context,
                rewriter: &mut DialectConversionRewriter,
                bufferizer_state: &mut BufferizerState,
                _operands_info: &OperandsInfo,
            ) -> Result<()> {
                <Self as $to_memref>::rewrite(self, ctx, rewriter, bufferizer_state, _operands_info)
            }
        }
    };
}

impl_non_aliasing_bufferizable!(AddOp, ElementWiseBinaryTensorOpToMemref);
impl_non_aliasing_bufferizable!(SubOp, ElementWiseBinaryTensorOpToMemref);
impl_non_aliasing_bufferizable!(MulOp, ElementWiseBinaryTensorOpToMemref);
impl_non_aliasing_bufferizable!(DivOp, ElementWiseBinaryTensorOpToMemref);
impl_non_aliasing_bufferizable!(MaxOp, ElementWiseBinaryTensorOpToMemref);
impl_non_aliasing_bufferizable!(MinOp, ElementWiseBinaryTensorOpToMemref);
impl_non_aliasing_bufferizable!(ExpOp, ElementWiseUnaryTensorOpToMemref);
impl_non_aliasing_bufferizable!(LogOp, ElementWiseUnaryTensorOpToMemref);
impl_non_aliasing_bufferizable!(SqrtOp, ElementWiseUnaryTensorOpToMemref);
impl_non_aliasing_bufferizable!(ErfOp, ElementWiseUnaryTensorOpToMemref);

/// Allow [pliron_llvm::ops::LoadOp] to participate in bufferization when it
/// loads a tensor value — the rewrite converts the result type to memref.
#[op_interface_impl]
impl BufferizableOpInterface for pliron_llvm::ops::LoadOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn result_layout(
        &self,
        _ctx: &Context,
        _result: Value,
        _operand_layout: &dyn Fn(Use<Value>) -> MemrefLayout,
    ) -> MemrefLayout {
        None
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let loaded_ty = self.get_result(ctx).get_type(ctx);
        let memref_ty = memref::to_memref_type(loaded_ty, ctx)?;
        rewriter.set_value_type(ctx, self.get_result(ctx), memref_ty);
        Ok(())
    }
}

/// Bufferize loop-carried values in place. The block argument and the result get the
/// layout inferred from the init and yield values. Casts make the init and yield types agree.
/// The loop itself remains a `cf.for`:
///
/// ```text
/// %result = cf.for ... iter_args(%arg = %tensor) -> tensor<4xf32> { ... }
/// ```
///
/// becomes approximately:
///
/// ```text
/// %result = cf.for ... iter_args(%arg = %buffer) -> memref<4xf32> { ... }
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for ForOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        // Tensor iter_args are always considered a write.
        true
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        // The i-th `iter_args_init` operand aliases the op's i-th result.
        let op = self.get_operation().deref(ctx);
        let iter_args_start = self.segment_size(ctx, 0) as usize;
        let num_iter_args = self.get_num_iter_arg_inits(ctx) as usize;
        (0..num_iter_args)
            .map(|i| Alias {
                operand: op.get_operand_as_use(iter_args_start + i),
                result: op.get_result(i),
                kind: AliasKind::Must,
                relation: BufferRelation::Equivalent,
            })
            .collect()
    }

    fn is_writable(&self, _ctx: &Context, _value: Value) -> bool {
        // Loop-carried block arguments can always be viewed as writable from inside the body
        true
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        // Layout inference has set the block argument types.
        // Each result gets that corresponding type.
        let results: Vec<_> = self.get_operation().deref(ctx).results().collect();
        for (result, arg) in results
            .into_iter()
            .zip(self.get_loop_carried_variables(ctx))
        {
            rewriter.set_value_type(ctx, result, arg.get_type(ctx));
        }
        Ok(())
    }
}

/// Bufferize the results of a `cf.if`. Each result gets the memref type with the layout
/// inferred for it. The op itself remains a `cf.if`:
///
/// ```text
/// %result = cf.if %cond -> (tensor<4xf32>) { cf.yield %a } else { cf.yield %b }
/// ```
///
/// becomes approximately:
///
/// ```text
/// %result = cf.if %cond -> (memref<4xf32>) { cf.yield %a } else { cf.yield %b }
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for IfOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        // The only operand is the condition.
        false
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        // The results get the buffers of the yielded values, which are not operands of this op.
        // The bufferizer gets that sharing from the region flows of `IfOp`.
        vec![]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let results: Vec<_> = self.get_operation().deref(ctx).results().collect();
        for result in results {
            let ty = result.get_type(ctx);
            if !type_impls::<dyn ToMemrefType>(&*ty.deref(ctx)) {
                continue;
            }
            let layout = bufferizer_state
                .layouts
                .values
                .get(&result)
                .cloned()
                .expect("A tensor result must have an inferred layout");
            let memref_ty = tensor_type_to_memref_type(ty, ctx)?;
            let memref_ty = memref_ty.deref(ctx);
            let inferred = RankedMemrefType::get(
                ctx,
                memref_ty.element_type(),
                memref_ty.shape().clone(),
                layout,
            );
            rewriter.set_value_type(ctx, result, inferred.into());
        }
        Ok(())
    }
}

/// Lowers `tensor.matmul` to `memref.matmul`. The result aliases the accumulator,
/// because the multiplication accumulates directly into that buffer:
///
/// ```text
/// %result = tensor.matmul %lhs, %rhs, %accum
/// ```
///
/// becomes:
///
/// ```text
/// memref.matmul %lhs, %rhs, %accum
/// // %result is replaced by %accum
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for MatMulOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }

    fn operand_bufferizes_to_memory_write(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.get_operation().deref(ctx).get_operand_as_use(2) == opd
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        vec![Alias {
            operand: self.get_operation().deref(ctx).get_operand_as_use(2),
            result: self.get_result(ctx),
            kind: AliasKind::Must,
            relation: BufferRelation::Equivalent,
        }]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let lhs = self.get_operation().deref(ctx).get_operand(0);
        let rhs = self.get_operation().deref(ctx).get_operand(1);
        let accum = self.get_operation().deref(ctx).get_operand(2);

        let matmul = MemrefMatMulOp::new(ctx, lhs, rhs, accum);
        rewriter.append_operation(ctx, matmul.get_operation());

        rewriter.replace_operation(ctx, self.get_operation(), matmul.get_operation());
        Ok(())
    }
}

/// Lowers `tensor.reduce` to `memref.reduce`. The result aliases the accumulator,
/// because the reduction combines directly into that buffer:
///
/// ```text
/// %result = tensor.reduce <Sum> [1] %input, %accum
/// ```
///
/// becomes:
///
/// ```text
/// memref.reduce <Sum> [1] %input into %accum
/// // %result is replaced by %accum
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for ReduceOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }

    fn operand_bufferizes_to_memory_write(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.get_operation().deref(ctx).get_operand_as_use(1) == opd
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        vec![Alias {
            operand: self.get_operation().deref(ctx).get_operand_as_use(1),
            result: self.get_result(ctx),
            kind: AliasKind::Must,
            relation: BufferRelation::Equivalent,
        }]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let (input, accum) = (self.input(ctx), self.accum(ctx));
        let (kind, reduced_dims) = (self.reduction_kind(ctx), self.reduction_dims(ctx));
        let reduce = memref::ops::ReduceOp::new(ctx, kind, reduced_dims, input, accum);
        rewriter.append_op(ctx, &reduce);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![accum]);
        Ok(())
    }
}

/// Lowers `tensor.batch_matmul` using accumulator aliasing. For every batch
/// index it takes rank-reducing 2-D views of the three operands and invokes
/// `memref.matmul`.
///
/// ```text
/// %result = tensor.batch_matmul %lhs, %rhs, %accum
///     : tensor<2x3x4xf32>, tensor<2x4x5xf32>, tensor<2x3x5xf32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// cf.ndfor %b = 0 to 2 {
///   %lhs2d   = memref.subview %lhs [%b, 0, 0] [1, 3, 4] [1, 1, 1] drop [0]
///   %rhs2d   = memref.subview %rhs [%b, 0, 0] [1, 4, 5] [1, 1, 1] drop [0]
///   %accum2d = memref.subview %accum [%b, 0, 0] [1, 3, 5] [1, 1, 1] drop [0]
///   memref.matmul %lhs2d, %rhs2d, %accum2d
/// }
/// // %result is replaced by %accum
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for BatchMatMulOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }

    fn operand_bufferizes_to_memory_write(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.get_operation().deref(ctx).get_operand_as_use(2) == opd
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        vec![Alias {
            operand: self.get_operation().deref(ctx).get_operand_as_use(2),
            result: self.get_result(ctx),
            kind: AliasKind::Must,
            relation: BufferRelation::Equivalent,
        }]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let lhs = self.get_operation().deref(ctx).get_operand(0);
        let rhs = self.get_operation().deref(ctx).get_operand(1);
        let accum = self.get_operation().deref(ctx).get_operand(2);
        let rank = TypedHandle::<RankedMemrefType>::from_handle(accum.get_type(ctx), ctx)?
            .deref(ctx)
            .rank();
        if rank == 2 {
            let matmul = MemrefMatMulOp::new(ctx, lhs, rhs, accum);
            rewriter.append_op(ctx, &matmul);
            rewriter.replace_operation(ctx, self.get_operation(), matmul.get_operation());
            return Ok(());
        }
        let batch_rank = rank - 2;
        // Get the subview sizes of one batch
        let mut batch_sizes = |ctx: &mut Context, source: Value| -> Vec<SliceParam> {
            // 1 for each batch dimension,
            let mut sizes = vec![SliceParam::Static(1); batch_rank];
            // then the two matrix sizes.
            sizes.push(materialize_dim_size_as_slice_param(
                ctx,
                rewriter,
                source,
                rank - 2,
            ));
            sizes.push(materialize_dim_size_as_slice_param(
                ctx,
                rewriter,
                source,
                rank - 1,
            ));
            sizes
        };
        let lhs_sizes = batch_sizes(ctx, lhs);
        let rhs_sizes = batch_sizes(ctx, rhs);
        let accum_sizes = batch_sizes(ctx, accum);
        let bounds = (0..batch_rank)
            .map(|dim| materialize_dim_size(ctx, rewriter, accum, dim))
            .collect::<Vec<_>>();

        let zero = IndexConstantOp::new(ctx, 0);
        let one = IndexConstantOp::new(ctx, 1);
        rewriter.append_op(ctx, &zero);
        rewriter.append_op(ctx, &one);

        struct State {
            operands: [(Value, Vec<SliceParam>); 3],
            rank: usize,
        }
        let mut state = State {
            operands: [(lhs, lhs_sizes), (rhs, rhs_sizes), (accum, accum_sizes)],
            rank,
        };
        let ndfor = NDForOp::new(
            ctx,
            vec![zero.get_result(ctx); batch_rank],
            bounds,
            vec![one.get_result(ctx); batch_rank],
            |ctx, state, inserter, indices| {
                let mut offsets = indices
                    .iter()
                    .copied()
                    .map(SliceParam::Dynamic)
                    .collect::<Vec<_>>();
                offsets.extend([SliceParam::Static(0), SliceParam::Static(0)]);
                let steps = vec![SliceParam::Static(1); state.rank];
                // Drop the batch dimensions for the subview
                let dropped_dims = (0..indices.len()).collect::<Vec<_>>();
                let [lhs, rhs, accum] = state.operands.clone().map(|(source, sizes)| {
                    let view = MemrefSubviewOp::new(
                        ctx,
                        source,
                        offsets.clone(),
                        sizes,
                        steps.clone(),
                        dropped_dims.clone(),
                    );
                    inserter.append_op(ctx, &view);
                    view.get_result(ctx)
                });
                let matmul = MemrefMatMulOp::new(ctx, lhs, rhs, accum);
                inserter.append_op(ctx, &matmul);
            },
            &mut state,
        );
        rewriter.append_op(ctx, &ndfor);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![accum]);
        Ok(())
    }
}

/// Lowers `tensor.conv` to one `memref.matmul` per batch element and group,
/// using im2col and accumulator aliasing.
///
/// ```text
/// %r = tensor.conv <strides [1, 1] dilations [1, 1] group 1> %input, %filter, %accum
///     : tensor<2x3x5x5xf32>   // %filter: tensor<4x3x2x2xf32>, %accum: tensor<2x4x4x4xf32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// // Matrix views of the filter and the accumulator.
/// %f2d = memref.reshape %filter : memref<4x12xf32>
/// %acc3d = memref.reshape %accum : memref<2x4x16xf32>
/// // One column per output position, holding its input window.
/// // All iterations reuse this buffer.
/// %col = memref.alloc : memref<3x2x2x4x4xf32>
/// %col2d = memref.reshape %col : memref<12x16xf32>
/// // Loop over the batch elements.
/// // With several groups, this loop would also run over the groups,
/// // using each group's filter rows and input channels.
/// cf.ndfor %n = 0 to 2 {
///   // Gather the input windows into `col` (im2col).
///   memref.generate %col {
///     ^bb0(%c, %t0, %t1, %o0, %o1):
///       // %x0 = %o0 + %t0, %x1 = %o1 + %t1
///       %v = memref.load %input[%n, %c, %x0, %x1]
///       memref.yield %v
///   }
///   // Multiply the filter rows by `col` into the batch element's accumulator.
///   %acc2d = memref.subview %acc3d [%n, 0, 0] [1, 4, 16] [1, 1, 1] drop [0]
///   memref.matmul %f2d, %col2d, %acc2d
/// }
/// memref.dealloc %col
/// // %r is replaced by %accum
/// ```
///
/// A filter or accumulator with a non-identity layout is first copied into a new
/// identity-layout buffer. A copied accumulator is copied back after the loop.
#[op_interface_impl]
impl BufferizableOpInterface for ConvOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }

    fn operand_bufferizes_to_memory_write(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.accum_opd(ctx) == opd
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        // The result and the accumulator must alias.
        vec![Alias {
            operand: self.accum_opd(ctx),
            result: self.get_result(ctx),
            kind: AliasKind::Must,
            relation: BufferRelation::Equivalent,
        }]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        /// Get an identity [RankedMemrefType] with `element_type` and `shape`.
        /// Also return the dynamic sizes in `shape`.
        fn get_identity_memref_type_from_slice_params(
            ctx: &Context,
            element_type: TypeHandle,
            shape: &[&SliceParam],
        ) -> (TypedHandle<RankedMemrefType>, Vec<Value>) {
            let dimensions: Shape = shape.iter().map(|size| size.dimension()).collect();
            let dynamic_sizes = shape
                .iter()
                .filter_map(|size| match size {
                    SliceParam::Static(_) => None,
                    SliceParam::Dynamic(value) => Some(*value),
                })
                .collect();
            (
                RankedMemrefType::get(ctx, element_type, dimensions, None),
                dynamic_sizes,
            )
        }

        /// Insert code to reshape `identity_memref` to `shape`.
        fn reshape_identity(
            ctx: &mut Context,
            rewriter: &mut DialectConversionRewriter,
            identity_memref: Value,
            shape: &[&SliceParam],
        ) -> Result<Value> {
            let identity_type =
                TypedHandle::<RankedMemrefType>::from_handle(identity_memref.get_type(ctx), ctx)?;
            let element_type = identity_type.deref(ctx).element_type();
            let (result_type, dynamic_sizes) =
                get_identity_memref_type_from_slice_params(ctx, element_type, shape);
            let reshape = MemrefReshapeOp::new(ctx, identity_memref, dynamic_sizes, result_type);
            rewriter.append_op(ctx, &reshape);
            Ok(reshape.get_result(ctx))
        }

        let ConvParamsAttr { group } = self.params(ctx);
        let WindowParamsAttr { strides, dilations } = self.window_params(ctx);
        let input = self.input_opd(ctx).get_def(ctx);
        let accum = self.accum_opd(ctx).get_def(ctx);
        let accum_type = TypedHandle::<RankedMemrefType>::from_handle(accum.get_type(ctx), ctx)?;
        let element_type = accum_type.deref(ctx).element_type();
        let spatial_rank = accum_type.deref(ctx).rank() - 2;

        // Note down newly inserted copies (into identity buffers) for deallocation later.
        let mut copies = Vec::new();
        // Copy `source` to an identity layout if it doesn't already have one.
        let mut ensure_identity_buffer = |ctx: &mut Context, source: Value| -> Result<Value> {
            let source_type =
                TypedHandle::<RankedMemrefType>::from_handle(source.get_type(ctx), ctx)?;
            if source_type.deref(ctx).layout().is_none() {
                return Ok(source);
            }
            let copy = copy_to_identity_buffer(ctx, rewriter, bufferizer_state.tmm, source)?;
            copies.push(copy);
            Ok(copy)
        };

        // Matrix views need an identity layout.
        let filter = ensure_identity_buffer(ctx, self.filter(ctx))?;
        let accum_identity = ensure_identity_buffer(ctx, accum)?;

        let batch = materialize_dim_size_as_slice_param(ctx, rewriter, accum_identity, 0);
        let channels = materialize_dim_size_as_slice_param(ctx, rewriter, filter, 0);
        let group_channels = materialize_dim_size_as_slice_param(ctx, rewriter, filter, 1);
        let window = (0..spatial_rank)
            .map(|i| materialize_dim_size_as_slice_param(ctx, rewriter, filter, i + 2))
            .collect::<Vec<_>>();
        let output = (0..spatial_rank)
            .map(|i| materialize_dim_size_as_slice_param(ctx, rewriter, accum_identity, i + 2))
            .collect::<Vec<_>>();
        // The output channels of one group.
        let group_size = match channels {
            SliceParam::Static(channels) => SliceParam::Static(channels / group),
            SliceParam::Dynamic(channels) => {
                let group = IndexConstantOp::new(ctx, group);
                rewriter.append_op(ctx, &group);
                let div = IndexDivUOp::new(ctx, channels, group.get_result(ctx));
                rewriter.append_op(ctx, &div);
                SliceParam::Dynamic(div.get_result(ctx))
            }
        };
        // The reduced dimension of the products: input channels and window elements.
        let reduced = materialize_slice_param_product(
            ctx,
            rewriter,
            &[std::slice::from_ref(&group_channels), &window[..]].concat(),
        );
        let positions = materialize_slice_param_product(ctx, rewriter, &output);

        let filter_2d = reshape_identity(ctx, rewriter, filter, &[&channels, &reduced])?;
        let accum_3d = reshape_identity(
            ctx,
            rewriter,
            accum_identity,
            &[&batch, &channels, &positions],
        )?;
        let col_sizes: Vec<_> = std::iter::once(&group_channels)
            .chain(&window)
            .chain(&output)
            .collect();
        let (col_type, col_dynamic_sizes) =
            get_identity_memref_type_from_slice_params(ctx, element_type, &col_sizes);
        let col = bufferizer_state
            .tmm
            .create_memref_alloc(ctx, col_type, col_dynamic_sizes)?;
        rewriter.append_operation(ctx, col.get_operation());
        let col = col.get_result(ctx);
        let col_2d = reshape_identity(ctx, rewriter, col, &[&reduced, &positions])?;

        // Loop over:
        // - batch elements,
        // - the groups, if there's more than one.
        let zero = IndexConstantOp::new(ctx, 0);
        let one = IndexConstantOp::new(ctx, 1);
        rewriter.append_op(ctx, &zero);
        rewriter.append_op(ctx, &one);
        let mut upper_bounds = vec![materialize_slice_param(ctx, rewriter, &batch)];
        let mut group_channel_counts = None;
        if group > 1 {
            let num_groups = IndexConstantOp::new(ctx, group);
            rewriter.append_op(ctx, &num_groups);
            upper_bounds.push(num_groups.get_result(ctx));
            group_channel_counts = Some((
                materialize_slice_param(ctx, rewriter, &group_channels),
                materialize_slice_param(ctx, rewriter, &group_size),
            ));
        }
        let loop_rank = upper_bounds.len();

        struct LoopState {
            input: Value,
            col: Value,
            col_2d: Value,
            filter_2d: Value,
            accum_3d: Value,
            /// Input and output channels of one group as index values,
            /// if there are several groups.
            group_channel_counts: Option<(Value, Value)>,
            group_size: SliceParam,
            reduced: SliceParam,
            positions: SliceParam,
            strides: Vec<usize>,
            dilations: Vec<usize>,
            element_type: TypeHandle,
        }
        struct GatherState {
            input: Value,
            batch_index: Value,
            channel_base: Option<Value>,
            strides: Vec<usize>,
            dilations: Vec<usize>,
            element_type: TypeHandle,
        }
        let mut state = LoopState {
            input,
            col,
            col_2d,
            filter_2d,
            accum_3d,
            group_channel_counts,
            group_size,
            reduced,
            positions,
            strides,
            dilations,
            element_type,
        };
        let ndfor = NDForOp::new(
            ctx,
            vec![zero.get_result(ctx); loop_rank],
            upper_bounds,
            vec![one.get_result(ctx); loop_rank],
            |ctx, state, inserter, indices| {
                // The first input channel and output channel of the group.
                let (channel_base, row_base) = match state.group_channel_counts {
                    Some((group_channels, group_size)) => {
                        let group_index = indices[1];
                        let channel_base = IndexMulOp::new(ctx, group_index, group_channels);
                        inserter.append_op(ctx, &channel_base);
                        let row_base = IndexMulOp::new(ctx, group_index, group_size);
                        inserter.append_op(ctx, &row_base);
                        (
                            Some(channel_base.get_result(ctx)),
                            SliceParam::Dynamic(row_base.get_result(ctx)),
                        )
                    }
                    None => (None, SliceParam::Static(0)),
                };

                // Gather the input elements of the batch element and group into `col`.
                let gather = memref::ops::GenerateOp::new(
                    ctx,
                    state.col,
                    |ctx, state, inserter, indices| {
                        let spatial_rank = state.strides.len();
                        let mut channel = indices[0];
                        if let Some(channel_base) = state.channel_base {
                            let add = IndexAddOp::new(ctx, channel_base, channel);
                            inserter.append_op(ctx, &add);
                            channel = add.get_result(ctx);
                        }
                        let mut input_indices = vec![state.batch_index, channel];
                        for i in 0..spatial_rank {
                            // `output * stride + window_element * dilation`
                            let mut scaled = |ctx: &mut Context, index: Value, factor: usize| {
                                if factor == 1 {
                                    return index;
                                }
                                let factor = IndexConstantOp::new(ctx, factor);
                                inserter.append_op(ctx, &factor);
                                let mul = IndexMulOp::new(ctx, index, factor.get_result(ctx));
                                inserter.append_op(ctx, &mul);
                                mul.get_result(ctx)
                            };
                            let window_element = scaled(ctx, indices[1 + i], state.dilations[i]);
                            let output =
                                scaled(ctx, indices[1 + spatial_rank + i], state.strides[i]);
                            let position = IndexAddOp::new(ctx, output, window_element);
                            inserter.append_op(ctx, &position);
                            input_indices.push(position.get_result(ctx));
                        }
                        let load = memref::ops::LoadOp::new(
                            ctx,
                            state.element_type,
                            state.input,
                            input_indices,
                        );
                        inserter.append_op(ctx, &load);
                        load.get_result(ctx)
                    },
                    GatherState {
                        input: state.input,
                        batch_index: indices[0],
                        channel_base,
                        strides: state.strides.clone(),
                        dilations: state.dilations.clone(),
                        element_type: state.element_type,
                    },
                );
                inserter.append_op(ctx, &gather);

                // Multiply the group's filter rows and `col` into the accumulator.
                let filter_rows = if channel_base.is_some() {
                    let filter_rows = MemrefSubviewOp::new(
                        ctx,
                        state.filter_2d,
                        vec![row_base.clone(), SliceParam::Static(0)],
                        vec![state.group_size.clone(), state.reduced.clone()],
                        vec![SliceParam::Static(1); 2],
                        vec![],
                    );
                    inserter.append_op(ctx, &filter_rows);
                    filter_rows.get_result(ctx)
                } else {
                    state.filter_2d
                };
                let accum_rows = MemrefSubviewOp::new(
                    ctx,
                    state.accum_3d,
                    vec![
                        SliceParam::Dynamic(indices[0]),
                        row_base,
                        SliceParam::Static(0),
                    ],
                    vec![
                        SliceParam::Static(1),
                        state.group_size.clone(),
                        state.positions.clone(),
                    ],
                    vec![SliceParam::Static(1); 3],
                    vec![0],
                );
                inserter.append_op(ctx, &accum_rows);
                let matmul =
                    MemrefMatMulOp::new(ctx, filter_rows, state.col_2d, accum_rows.get_result(ctx));
                inserter.append_op(ctx, &matmul);
            },
            &mut state,
        );
        rewriter.append_op(ctx, &ndfor);

        let col_dealloc = bufferizer_state.tmm.create_memref_dealloc(ctx, col)?;
        rewriter.append_operation(ctx, col_dealloc.get_operation());
        if accum_identity != accum {
            let copy_back = MemrefCopyOp::new(ctx, accum, accum_identity);
            rewriter.append_op(ctx, &copy_back);
        }
        for copy in copies {
            let dealloc = bufferizer_state.tmm.create_memref_dealloc(ctx, copy)?;
            rewriter.append_operation(ctx, dealloc.get_operation());
        }
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![accum]);
        Ok(())
    }
}

/// Lowers `tensor.pool` to one `memref.reduce` per window, using accumulator aliasing.
///
/// ```text
/// %r = tensor.pool <Max, window [2, 2] strides [2, 2] dilations [1, 1]> %input, %accum
///     : tensor<2x3x2x2xf32>   // %input: tensor<2x3x4x4xf32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// // Reduce the window at each output position.
/// cf.ndfor (%o0, %o1) = (0, 0) to (2, 2) step (1, 1) {
///   // %x0 = %o0 * 2, %x1 = %o1 * 2 (output position * stride)
///   // The window at (%o0, %o1), for all batch elements and channels.
///   // Its spatial steps come from the dilations.
///   %window = memref.subview %input [0, 0, %x0, %x1] [2, 3, 2, 2] [1, 1, 1, 1]
///   // The accumulator elements of the window.
///   %out = memref.subview %accum [0, 0, %o0, %o1] [2, 3, 1, 1] [1, 1, 1, 1]
///   // Combine the window into them.
///   memref.reduce <Max> [2, 3] %window into %out
/// }
/// // %r is replaced by %accum
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for PoolOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }

    fn operand_bufferizes_to_memory_write(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.accum_opd(ctx) == opd
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        // The result and the accumulator must alias.
        vec![Alias {
            operand: self.accum_opd(ctx),
            result: self.get_result(ctx),
            kind: AliasKind::Must,
            relation: BufferRelation::Equivalent,
        }]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let PoolParamsAttr { window } = self.params(ctx);
        let WindowParamsAttr { strides, dilations } = self.window_params(ctx);
        let input = self.input_opd(ctx).get_def(ctx);
        let accum = self.accum_opd(ctx).get_def(ctx);
        let spatial_rank = window.len();
        // The input's batch and channel sizes are the same as those of the accumulator.
        let batch_and_channels = [
            materialize_dim_size_as_slice_param(ctx, rewriter, accum, 0),
            materialize_dim_size_as_slice_param(ctx, rewriter, accum, 1),
        ];
        // Each window covers all batch elements and channels.
        let window_sizes = batch_and_channels
            .iter()
            .cloned()
            .chain(window.iter().map(|&size| SliceParam::Static(size)))
            .collect::<Vec<_>>();
        let window_steps = [1, 1]
            .iter()
            .chain(&dilations)
            .map(|&step| SliceParam::Static(step))
            .collect::<Vec<_>>();
        // Each window combines into one accumulator element per batch element and channel.
        let out_sizes = batch_and_channels
            .into_iter()
            .chain(std::iter::repeat_n(SliceParam::Static(1), spatial_rank))
            .collect::<Vec<_>>();

        // Reduce the window at each output position.
        let zero = IndexConstantOp::new(ctx, 0);
        let one = IndexConstantOp::new(ctx, 1);
        rewriter.append_op(ctx, &zero);
        rewriter.append_op(ctx, &one);
        let upper_bounds = (0..spatial_rank)
            .map(|i| materialize_dim_size(ctx, rewriter, accum, i + 2))
            .collect::<Vec<_>>();

        struct State {
            input: Value,
            accum: Value,
            kind: ReductionKindAttr,
            strides: Vec<usize>,
            window_sizes: Vec<SliceParam>,
            window_steps: Vec<SliceParam>,
            out_sizes: Vec<SliceParam>,
        }
        let mut state = State {
            input,
            accum,
            kind: self.reduction_kind(ctx),
            strides,
            window_sizes,
            window_steps,
            out_sizes,
        };
        let ndfor = NDForOp::new(
            ctx,
            vec![zero.get_result(ctx); spatial_rank],
            upper_bounds,
            vec![one.get_result(ctx); spatial_rank],
            |ctx, state, inserter, positions| {
                let mut window_offsets = vec![SliceParam::Static(0); 2];
                let mut out_offsets = vec![SliceParam::Static(0); 2];
                for (position, &stride) in positions.into_iter().zip(&state.strides) {
                    // `position * stride`
                    let offset = if stride == 1 {
                        position
                    } else {
                        let stride = IndexConstantOp::new(ctx, stride);
                        inserter.append_op(ctx, &stride);
                        let mul = IndexMulOp::new(ctx, position, stride.get_result(ctx));
                        inserter.append_op(ctx, &mul);
                        mul.get_result(ctx)
                    };
                    window_offsets.push(SliceParam::Dynamic(offset));
                    out_offsets.push(SliceParam::Dynamic(position));
                }
                // The window at this output position.
                let window = MemrefSubviewOp::new(
                    ctx,
                    state.input,
                    window_offsets,
                    state.window_sizes.clone(),
                    state.window_steps.clone(),
                    vec![],
                );
                inserter.append_op(ctx, &window);
                // The accumulator elements of the window.
                let out = MemrefSubviewOp::new(
                    ctx,
                    state.accum,
                    out_offsets,
                    state.out_sizes.clone(),
                    vec![SliceParam::Static(1); state.out_sizes.len()],
                    vec![],
                );
                inserter.append_op(ctx, &out);
                // Combine the window into them.
                let reduce = memref::ops::ReduceOp::new(
                    ctx,
                    state.kind,
                    (2..state.out_sizes.len()).collect(),
                    window.get_result(ctx),
                    out.get_result(ctx),
                );
                inserter.append_op(ctx, &reduce);
            },
            &mut state,
        );
        rewriter.append_op(ctx, &ndfor);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![accum]);
        Ok(())
    }
}

/// Update a [FuncOp]'s type signature and entry block argument types,
/// converting tensor types to their memref equivalents.
///
/// Arguments are assumed to have the [identity layout](MemrefLayout).
/// The tensor result at index `i` is converted to a memref with `result_layouts[i]`.
///
/// ```text
/// builtin.func @map(%arg: tensor<?xf32>) -> tensor<?xf32>
/// ```
///
/// becomes:
///
/// ```text
/// builtin.func @map(%arg: memref<?xf32>) -> memref<?xf32>
/// ```
pub fn bufferize_func_signature(
    func_op: &FuncOp,
    ctx: &mut Context,
    result_layouts: &[MemrefLayout],
) -> Result<()> {
    // update the function type to convert any tensor types in the signature to memref types.
    let func_ty = func_op.get_type(ctx);
    let res_tys = func_ty.deref(ctx).res_types();
    let res_tys = res_tys
        .into_iter()
        .zip(result_layouts)
        .map(|(res_ty, layout)| {
            let res_ty = memref::to_memref_type(res_ty, ctx)?;
            Ok(match res_ty.deref(ctx).downcast_ref::<RankedMemrefType>() {
                Some(ty) => RankedMemrefType::get(
                    ctx,
                    ty.element_type(),
                    ty.shape().clone(),
                    layout.clone(),
                )
                .into(),
                None => res_ty,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let arg_tys = func_ty.deref(ctx).arg_types();
    let arg_tys = arg_tys
        .iter()
        .map(|arg_ty| memref::to_memref_type(*arg_ty, ctx))
        .collect::<Result<Vec<_>>>()?;
    let new_func_ty = FunctionType::get(ctx, arg_tys, res_tys);
    func_op.set_attr_builtin_func_type(ctx, TypeAttr::new(new_func_ty.into()));

    // Update all arguments in the entry block to use the new memref types.
    let entry_block = func_op.get_entry_block(ctx);

    let args = entry_block.deref(ctx).arguments().collect::<Vec<_>>();
    for arg in args {
        let arg_ty = memref::to_memref_type(arg.get_type(ctx), ctx)?;
        arg.set_type(ctx, arg_ty);
    }

    Ok(())
}

#[op_interface_impl]
impl BufferizableOpInterface for FuncOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, _ctx: &Context) -> Vec<Alias> {
        vec![]
    }

    fn is_writable(&self, _ctx: &Context, _value: Value) -> bool {
        // `FuncOp` has no operands or results.
        // Its (entry-block) arguments are writable.
        // The caller (i.e., whatever bufferizes a call to this function)
        // must insert a copy if it needs the original tensor after the call.
        true
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        _rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_layouts = bufferizer_state
            .layouts
            .func_results
            .get(self)
            .expect("A function must have inferred result layouts");
        bufferize_func_signature(self, ctx, result_layouts)
    }
}

/// A tensor slice is a view into its source buffer, so it lowers without a
/// copy:
///
/// ```text
/// %slice = tensor.extract_slice %source[0, 2] [5, 10] [1, 2]
/// ```
///
/// becomes:
///
/// ```text
/// %slice = memref.subview %source[0, 2] [5, 10] [1, 2]
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for TensorExtractSliceOp {
    fn operand_bufferizes_to_memory_read(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.get_operation().deref(ctx).get_operand_as_use(0) == opd
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        let operand = self.get_operation().deref(ctx).get_operand_as_use(0);
        vec![Alias {
            operand,
            result: self.get_result(ctx),
            kind: AliasKind::Must,
            relation: BufferRelation::Contains,
        }]
    }

    fn result_layout(
        &self,
        ctx: &Context,
        _result: Value,
        operand_layout: &dyn Fn(Use<Value>) -> MemrefLayout,
    ) -> MemrefLayout {
        let source_ty = expect_shaped_type(ctx, self.source(ctx));
        let dimensions = |params: Vec<memref::ops::SliceParam>| {
            params
                .iter()
                .map(memref::ops::SliceParam::dimension)
                .collect::<Vec<_>>()
        };
        subview_layout(
            source_ty.shape(),
            &operand_layout(self.get_operation().deref(ctx).get_operand_as_use(0)),
            &dimensions(self.slice_offsets(ctx)),
            &dimensions(self.slice_sizes(ctx)),
            &dimensions(self.slice_steps(ctx)),
            &[],
        )
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let subview = MemrefSubviewOp::new(
            ctx,
            self.source(ctx),
            self.slice_offsets(ctx),
            self.slice_sizes(ctx),
            self.slice_steps(ctx),
            vec![],
        );
        rewriter.append_op(ctx, &subview);
        rewriter.replace_operation(ctx, self.get_operation(), subview.get_operation());
        Ok(())
    }
}

/// An insertion writes the source into a view of the destination and returns
/// that destination buffer:
///
/// ```text
/// %result = tensor.insert_slice %source into %destination[0, 2] [5, 10] [1, 2]
/// ```
///
/// becomes approximately:
///
/// ```text
/// %view = memref.subview %destination[0, 2] [5, 10] [1, 2]
/// memref.copy %view <- %source
/// // %result is replaced by %destination
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for TensorInsertSliceOp {
    fn operand_bufferizes_to_memory_read(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        true
    }

    fn operand_bufferizes_to_memory_write(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.get_operation().deref(ctx).get_operand_as_use(1) == opd
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        let operand = self.get_operation().deref(ctx).get_operand_as_use(1);
        vec![Alias {
            operand,
            result: self.get_result(ctx),
            kind: AliasKind::Must,
            relation: BufferRelation::Equivalent,
        }]
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let destination = self.destination(ctx);
        let view = MemrefSubviewOp::new(
            ctx,
            destination,
            self.slice_offsets(ctx),
            self.slice_sizes(ctx),
            self.slice_steps(ctx),
            vec![],
        );
        rewriter.append_op(ctx, &view);

        let copy_source = MemrefCopyOp::new(ctx, view.get_result(ctx), self.source(ctx));
        rewriter.append_op(ctx, &copy_source);

        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![destination]);
        Ok(())
    }
}

/// A tensor reshape gives an identity memref view.
/// A non-identity source is first copied into an identity buffer.
///
/// ```text
/// %matrix = tensor.reshape %vector : tensor<6xf32> to tensor<2x3xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %matrix = memref.reshape %vector : memref<6xf32> to memref<2x3xf32>
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for TensorReshapeOp {
    fn operand_bufferizes_to_memory_read(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.get_operation().deref(ctx).get_operand_as_use(0) == opd
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        // This declared alias will not exist if [Self::rewrite] introduces a copy.
        let operand = self.get_operation().deref(ctx).get_operand_as_use(0);
        vec![Alias {
            operand,
            result: self.get_result(ctx),
            kind: AliasKind::May,
            relation: BufferRelation::Equivalent,
        }]
    }

    fn result_layout(
        &self,
        _ctx: &Context,
        _result: Value,
        _operand_layout: &dyn Fn(Use<Value>) -> MemrefLayout,
    ) -> MemrefLayout {
        None
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_ty = tensor_type_to_memref_type(self.get_result(ctx).get_type(ctx), ctx)?;
        let source = self.get_source(ctx);
        let source_type = TypedHandle::<RankedMemrefType>::from_handle(source.get_type(ctx), ctx)?;
        let source = if source_type.deref(ctx).layout().is_none() {
            source
        } else {
            // Reshape needs an identity layout source.
            copy_to_identity_buffer(ctx, rewriter, bufferizer_state.tmm, source)?
        };
        let memref_reshape =
            MemrefReshapeOp::new(ctx, source, self.get_dynamic_dimensions(ctx), result_ty);
        rewriter.append_op(ctx, &memref_reshape);
        rewriter.replace_operation(ctx, self.get_operation(), memref_reshape.get_operation());
        Ok(())
    }
}

/// A tensor transpose gives a memref view over the source buffer
/// with permuted sizes and strides.
///
/// ```text
/// %t = tensor.transpose %m [1, 0] : tensor<3x2xf32>
/// ```
///
/// becomes:
///
/// ```text
/// %t = memref.transpose %m [1, 0] : memref<3x2xf32, strided<[1, 3], offset: 0>>
/// ```
#[op_interface_impl]
impl BufferizableOpInterface for TensorTransposeOp {
    fn operand_bufferizes_to_memory_read(&self, ctx: &Context, opd: Use<Value>) -> bool {
        self.get_operation().deref(ctx).get_operand_as_use(0) == opd
    }

    fn operand_bufferizes_to_memory_write(&self, _ctx: &Context, _opd: Use<Value>) -> bool {
        false
    }

    fn get_operand_result_aliases(&self, ctx: &Context) -> Vec<Alias> {
        let operand = self.get_operation().deref(ctx).get_operand_as_use(0);
        vec![Alias {
            operand,
            result: self.get_result(ctx),
            kind: AliasKind::Must,
            relation: BufferRelation::Equivalent,
        }]
    }

    fn result_layout(
        &self,
        ctx: &Context,
        _result: Value,
        operand_layout: &dyn Fn(Use<Value>) -> MemrefLayout,
    ) -> MemrefLayout {
        let source_ty = expect_shaped_type(ctx, self.source(ctx));
        transpose_layout(
            source_ty.shape(),
            &operand_layout(self.get_operation().deref(ctx).get_operand_as_use(0)),
            &self.permutation(ctx),
        )
    }

    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _bufferizer_state: &mut BufferizerState,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let transpose = MemrefTransposeOp::new(ctx, self.source(ctx), self.permutation(ctx));
        rewriter.append_op(ctx, &transpose);
        rewriter.replace_operation(ctx, self.get_operation(), transpose.get_operation());
        Ok(())
    }
}
