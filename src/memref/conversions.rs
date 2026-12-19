// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-tensor contributors

//! Dialect conversions from the memref dialect.

use pliron::{
    attribute::AttrObj,
    basic_block::BasicBlock,
    builtin::{
        attributes::StringAttr,
        op_interfaces::{
            CallOpCallable, OneOpdInterface, OneResultInterface, RegionBranchOpInterface,
            SingleBlockRegionInterface, SymbolOpInterface,
        },
        ops::ModuleOp,
        type_interfaces::FloatTypeInterface,
        types::{FP16Type, FP32Type, FP64Type, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    derive::{op_interface_impl, type_interface_impl},
    graph::find_ancestor_of_op_type,
    ident,
    identifier::Identifier,
    input_err, input_error,
    irbuild::{
        dialect_conversion::{DialectConversion, DialectConversionRewriter, OperandsInfo},
        inserter::{Inserter, OpInsertionPoint},
        rewriter::{Rewriter, ScopedRewriter},
    },
    linked_list::ContainsLinkedList,
    location::Location,
    op::{Op, op_cast, op_impls},
    operation::Operation,
    printable::Printable,
    result::Result,
    symbol_table::{SymbolTableCollection, nearest_symbol_table},
    r#type::{TypeHandle, Typed, TypedHandle, type_cast, type_impls},
    value::Value,
};
use pliron_common_dialects::{
    cf::{ToCFDialect, op_interfaces::YieldingRegions, ops::NDForOp},
    index::{
        ops::{IndexAddOp, IndexConstantOp, IndexMulOp, try_match_constant_index},
        types::IndexType,
    },
};
use pliron_llvm::{
    ToLLVMType,
    attributes::{
        AggregateAttr, BytesAttr, FastmathFlagsAttr, IntegerOverflowFlagsAttr, LinkageAttr,
        ZeroAttr,
    },
    data_layout::DataLayout,
    function_call_utils::{
        compute_type_size_in_bytes, lookup_or_create_free_fn, lookup_or_create_malloc_fn,
        lookup_or_insert_function,
    },
    op_interfaces::{
        AlignableOpInterface, BinArithOp, CastOpInterface, FastMathFlags,
        FloatBinArithOpWithFastMathFlags, IntBinArithOpWithOverflowFlag,
    },
    ops::{
        AddressOfOp, BitcastOp, CallIntrinsicOp, CallOp, FPExtOp, FPTruncOp,
        GlobalOp as LlvmGlobalOp, MulOp,
    },
    types::{ArrayType, FuncType, StructLayout},
};
use pliron_llvm_intrinsics::mangling::llvm_mangled_ty;

use crate::memref::{
    attributes::ReductionKindAttr,
    descriptor,
    layout::permute,
    materialize::materialize_slice_params,
    op_interfaces::{
        DynamicDimensionOperandsOp, ElementWiseBinaryMemrefOpInterface,
        ElementWiseUnaryMemrefOpInterface, ReductionOpInterface, ReshapeOpInterface,
        TransposeOpInterface,
    },
    ops::{
        AddOp, AllocOp, CopyOp, DeallocOp, DimOp, DivOp, ErfOp, ExpOp, GenerateOp, GetGlobalOp,
        GlobalOp, LoadOp, LogOp, MatMulOp as MemrefMatMulOp, MaxOp, MemrefCastOp, MinOp,
        MulOp as MemrefMulOp, ReduceOp, ReshapeOp, SqrtOp, StoreOp, SubOp, SubviewOp, TransposeOp,
        YieldOp,
    },
    type_interfaces::{DenseElementTypeHandle, MultiDimensionalType, ShapedType},
    types::RankedMemrefType,
};

#[derive(Debug, thiserror::Error)]
pub enum AllocOpRewriteError {
    #[error("Nearest symbol table not found")]
    NearestSymbolTableNotFound,
}

/// Replace [AllocOp] with
/// * Compute the sizes, strides and total number of elements based on the memref type.
/// * A `malloc` that allocates memory for the total number of elements.
/// * Build the memref descriptor by storing the allocated pointer, aligned pointer,
///   offset, sizes and strides to the appropriate fields in the descriptor.
/// * Replace uses of the original [AllocOp]'s result with the newly built descriptor.
///
/// ```text
/// %m = memref.alloc(%n) : memref<4x?xf32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// %bytes = llvm.mul %elem_size, %num_elems
/// %p = llvm.call @malloc(%bytes)
/// %m = <descriptor {allocated: %p, aligned: %p, offset: 0, sizes: [4, %n], strides: [%n, 1]}>
/// ```
#[op_interface_impl]
impl ToCFDialect for AllocOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_ty = self.result_type(ctx);
        let memref_ty = TypedHandle::<RankedMemrefType>::from_handle(result_ty, ctx)
            .expect("Expected the result type of AllocOp to be a RankedMemrefType");
        let dyn_dimensions: Vec<_> = self.get_dynamic_dimensions(ctx);

        let (sizes, strides, num_elems) =
            descriptor::compute_sizes_strides(ctx, rewriter, memref_ty, dyn_dimensions);

        let element_ty = memref_ty.deref(ctx).element_type();
        let elem_size = compute_type_size_in_bytes(ctx, rewriter, element_ty);
        let num_elems = descriptor::index_to_i64(ctx, rewriter, num_elems);
        let alloc_size = MulOp::new_with_overflow_flag(
            ctx,
            elem_size,
            num_elems,
            IntegerOverflowFlagsAttr::default(),
        );
        rewriter.append_op(ctx, &alloc_size);

        let symbol_table_op = nearest_symbol_table(ctx, self.get_operation()).ok_or_else(|| {
            input_error!(
                self.loc(ctx),
                AllocOpRewriteError::NearestSymbolTableNotFound
            )
        })?;
        let malloc = lookup_or_create_malloc_fn(
            ctx,
            &mut SymbolTableCollection::default(),
            symbol_table_op,
        )?;
        let call_malloc_op = CallOp::new(
            ctx,
            CallOpCallable::Direct(malloc.get_symbol_name(ctx)),
            malloc.get_type(ctx),
            vec![alloc_size.get_result(ctx)],
        );
        rewriter.append_op(ctx, &call_malloc_op);
        let allocated_ptr = call_malloc_op.get_result(ctx);

        let offset = IndexConstantOp::new(ctx, 0);
        rewriter.append_op(ctx, &offset);

        // Build the memref descriptor.
        let descriptor = descriptor::pack_descriptor(
            ctx,
            rewriter,
            memref_ty,
            descriptor::Descriptor {
                allocated_ptr,
                aligned_ptr: allocated_ptr,
                offset: offset.get_result(ctx),
                sizes,
                strides,
            },
        )?;

        // Replace uses of the original AllocOp's result with the newly built descriptor.
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![descriptor]);
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DeallocOpRewriteError {
    #[error("Nearest symbol table not found")]
    NearestSymbolTableNotFound,
}

/// Replace [DeallocOp] with
/// * Extract the allocated pointer from the memref descriptor.
/// * A `free` call on the allocated pointer.
///
/// ```text
/// memref.dealloc %m
/// ```
///
/// becomes approximately:
///
/// ```text
/// %p = <allocated pointer of %m>
/// llvm.call @free(%p)
/// ```
#[op_interface_impl]
impl ToCFDialect for DeallocOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let memref = self.get_memref(ctx);
        let allocated_ptr = descriptor::unpack_allocated_ptr(ctx, rewriter, memref);

        let symbol_table_op = nearest_symbol_table(ctx, self.get_operation()).ok_or_else(|| {
            input_error!(
                self.loc(ctx),
                DeallocOpRewriteError::NearestSymbolTableNotFound
            )
        })?;
        let free_fn =
            lookup_or_create_free_fn(ctx, &mut SymbolTableCollection::default(), symbol_table_op)?;
        let call_free_op = CallOp::new(
            ctx,
            CallOpCallable::Direct(free_fn.get_symbol_name(ctx)),
            free_fn.get_type(ctx),
            vec![allocated_ptr],
        );
        rewriter.append_op(ctx, &call_free_op);
        rewriter.erase_operation(ctx, self.get_operation());
        Ok(())
    }
}

#[derive(thiserror::Error, Debug)]
pub enum GenerateOpConversionErr {
    #[error("Unsupported induction variable type for GenerateOp conversion")]
    UnsupportedIVType,
}
/// Replace [GenerateOp] with
/// * An [NDForOp], with the loop bounds computed from the memref operand.
/// * Inside the innermost loop, the generated value at the current indices,
///   (the [GenerateOp]'s [YieldOp]'s argument) is [StoreOp]'d to the memref.
///
/// ```text
/// memref.generate %m {
///   ^bb0(%i, %j):
///     ...
///     memref.yield %v
/// }
/// ```
///
/// becomes approximately:
///
/// ```text
/// %d0, %d1 = <sizes of %m>
/// cf.ndfor (%i, %j) = (0, 0) to (%d0, %d1) step (1, 1) {
///   ...
///   memref.store %v, %m[%i, %j]
/// }
/// ```
#[op_interface_impl]
impl ToCFDialect for GenerateOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        // Compute the loop upper bounds based on the memref operand.
        let sizes = descriptor::unpack_sizes(ctx, rewriter, self.get_destination_memref(ctx));

        let const_index_0 = IndexConstantOp::new(ctx, 0);
        let const_index_1 = IndexConstantOp::new(ctx, 1);
        rewriter.append_op(ctx, &const_index_0);
        rewriter.append_op(ctx, &const_index_1);

        let lbs = vec![const_index_0.get_result(ctx); sizes.len()];
        let steps = vec![const_index_1.get_result(ctx); sizes.len()];

        let ndforop = {
            let scoped_rewriter = ScopedRewriter::new(rewriter, OpInsertionPoint::Unset);
            struct State<'a> {
                rewriter: ScopedRewriter<'a>,
                generate_op_body: Ptr<BasicBlock>,
                yield_op: YieldOp,
                memref_opd: Value,
            }
            let mut state = State {
                rewriter: scoped_rewriter,
                generate_op_body: self.get_body(ctx, 0),
                memref_opd: self.get_destination_memref(ctx),
                yield_op: self.get_yield(ctx, 0),
            };
            NDForOp::new(
                ctx,
                lbs,
                sizes,
                steps,
                |ctx, state, inserter, indices| {
                    // We use the outer rewriter so that newly added ops are
                    // tracked and considered for further rewrites in this pass.
                    let insertion_point = inserter.get_insertion_point();
                    let ndfor_entry = insertion_point
                        .get_insertion_block(ctx)
                        .expect("Failed to get insertion block");

                    let rewriter = &mut state.rewriter;
                    rewriter.set_insertion_point(insertion_point);

                    let gen_op_body = state.generate_op_body;
                    // Replace uses of the GenerateOp body's block arguments with
                    // the NDForOp's induction variables.
                    let generate_indices: Vec<_> = gen_op_body.deref(ctx).arguments().collect();
                    for (generate_arg, iv) in generate_indices.iter().zip(indices.iter()) {
                        rewriter.replace_value_uses_with(ctx, *generate_arg, *iv);
                    }

                    // Move all of GenerateOp body's operations into the NDForOp entry block.
                    let body_ops: Vec<_> = gen_op_body.deref(ctx).iter(ctx).collect();
                    for op in body_ops {
                        rewriter.move_operation(ctx, op, OpInsertionPoint::AtBlockEnd(ndfor_entry));
                    }

                    // Store the generated value to the memref.
                    let generated_value = state.yield_op.get_operand(ctx);
                    let store_op =
                        StoreOp::new(ctx, generated_value, state.memref_opd, indices.clone());
                    let yield_operation = state.yield_op.get_operation();
                    rewriter
                        .set_insertion_point(OpInsertionPoint::BeforeOperation(yield_operation));
                    rewriter.append_op(ctx, &store_op);
                    rewriter.replace_operation(ctx, yield_operation, store_op.get_operation());
                },
                &mut state,
            )
        };

        rewriter.append_op(ctx, &ndforop);
        rewriter.replace_operation(ctx, self.get_operation(), ndforop.get_operation());
        Ok(())
    }
}

/// Replace [StoreOp] with a sequence of operations that compute the address
/// of the element at the given indices in the memref and store the value to that address.
///
/// ```text
/// memref.store %v, %m[%i, %j]
/// ```
///
/// becomes approximately:
///
/// ```text
/// %p = <aligned pointer of %m> + (offset + %i * stride0 + %j * stride1) elements
/// llvm.store %v, %p
/// ```
#[op_interface_impl]
impl ToCFDialect for StoreOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let value = self.get_value(ctx);
        let memref = self.get_destination_memref(ctx);
        let elem_ty = value.get_type(ctx);

        let indices = self.get_indices(ctx);
        let ptr = descriptor::get_strided_element_ptr(ctx, rewriter, elem_ty, memref, indices);
        let store_op = pliron_llvm::ops::StoreOp::new(ctx, value, ptr);
        rewriter.append_op(ctx, &store_op);
        rewriter.replace_operation(ctx, self.get_operation(), store_op.get_operation());
        Ok(())
    }
}

/// Replace [LoadOp] with a sequence of operations that compute the address
/// of the element at the given indices in the memref and load the value from that address.
///
/// ```text
/// %v = memref.load %m[%i, %j]
/// ```
///
/// becomes approximately:
///
/// ```text
/// %p = <aligned pointer of %m> + (offset + %i * stride0 + %j * stride1) elements
/// %v = llvm.load %p
/// ```
#[op_interface_impl]
impl ToCFDialect for LoadOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let memref = self.get_source_memref(ctx);
        let elem_ty = self.get_result(ctx).get_type(ctx);

        let indices = self.get_indices(ctx);
        let ptr = descriptor::get_strided_element_ptr(ctx, rewriter, elem_ty, memref, indices);
        let load_op = pliron_llvm::ops::LoadOp::new(ctx, ptr, elem_ty);
        rewriter.append_op(ctx, &load_op);
        rewriter.replace_operation(ctx, self.get_operation(), load_op.get_operation());
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DimOpConversionErr {
    #[error("Missing operand info for memref.dim source operand")]
    MissingSourceOperandInfo,
}

/// Replace [DimOp] with a read of a size field of the memref descriptor:
/// * a constant dimension index in range reads the field directly
/// * any other dimension index selects the field at runtime
///
/// ```text
/// %d = memref.dim %m, %c1
/// ```
///
/// becomes approximately:
///
/// ```text
/// %d = <sizes[1] of %m>
/// ```
#[op_interface_impl]
impl ToCFDialect for DimOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let memref = self.get_source_memref(ctx);
        let dim_idx = self.get_dimension_index(ctx);
        let rank = operands_info
            .lookup_most_recent_of_type::<RankedMemrefType>(ctx, memref)
            .ok_or_else(|| {
                input_error!(self.loc(ctx), DimOpConversionErr::MissingSourceOperandInfo)
            })?
            .rank();

        let constant_dim =
            try_match_constant_index(ctx, dim_idx).and_then(|dim| usize::try_from(dim).ok());
        let dim_size = match constant_dim {
            Some(dim) if dim < rank => descriptor::unpack_size(ctx, rewriter, memref, dim),
            // A dynamic index or an out-of-range constant index (the latter is undefined behavior).
            _ => descriptor::unpack_size_dynamic_dim_idx(ctx, rewriter, memref, dim_idx),
        };
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![dim_size]);
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ElementWiseBinaryMemrefOpConversionErr {
    #[error("Expected memref operand type not found among the previous types of the operand")]
    ExpectedMemrefTypeNotFound,
}

/// If `ty` is an integer type, get its signless version, otherwise return `ty` as-is.
fn signless_type(ctx: &Context, ty: TypeHandle) -> TypeHandle {
    let width = ty
        .deref(ctx)
        .downcast_ref::<IntegerType>()
        .map(IntegerType::width);
    match width {
        Some(width) => IntegerType::get(ctx, width, Signedness::Signless).into(),
        None => ty,
    }
}

/// Bitcast `value` to `ty`.
fn bitcast_to(
    ctx: &mut Context,
    inserter: &mut dyn Inserter,
    value: Value,
    ty: TypeHandle,
) -> Value {
    if value.get_type(ctx) == ty {
        return value;
    }
    let cast = BitcastOp::new(ctx, value, ty);
    inserter.append_op(ctx, &cast);
    cast.get_result(ctx)
}

/// Shared lowering for elementwise binary ops ([ElementWiseBinaryMemrefOpInterface]).
/// An [NDForOp] over the result shape:
/// * loads both operands
/// * applies the scalar LLVM op
/// * stores the result
/// * inserts casts to / from signless integers when necessary
///
/// ```text
/// memref.add %res, %lhs, %rhs
/// ```
///
/// becomes approximately:
///
/// ```text
/// cf.ndfor (%i, %j) = (0, 0) to (%d0, %d1) step (1, 1) {
///   %a = memref.load %lhs[%i, %j]
///   %b = memref.load %rhs[%i, %j]
///   %s = llvm.fadd %a, %b      // llvm.add for integers
///   memref.store %s, %res[%i, %j]
/// }
/// ```
trait ElementWiseBinaryMemrefOpToCF: ElementWiseBinaryMemrefOpInterface {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        // Compute the loop upper bounds based on the memref operand.
        let sizes = descriptor::unpack_sizes(ctx, rewriter, self.get_result_memref(ctx));

        let const_index_0 = IndexConstantOp::new(ctx, 0);
        let const_index_1 = IndexConstantOp::new(ctx, 1);
        rewriter.append_op(ctx, &const_index_0);
        rewriter.append_op(ctx, &const_index_1);

        let lbs = vec![const_index_0.get_result(ctx); sizes.len()];
        let steps = vec![const_index_1.get_result(ctx); sizes.len()];

        let ndforop = {
            let scoped_rewriter = ScopedRewriter::new(rewriter, OpInsertionPoint::Unset);
            struct State<'a> {
                rewriter: ScopedRewriter<'a>,
                memref_result: Value,
                memref_lhs: Value,
                memref_rhs: Value,
                op_fn: fn(&mut Context, Value, Value, TypeHandle) -> Ptr<Operation>,
                elem_ty: TypeHandle,
            }
            let memref_result = self.get_result_memref(ctx);
            let element_ty = operands_info
                .lookup_most_recent_of_type::<RankedMemrefType>(ctx, memref_result)
                .ok_or_else(|| {
                    input_error!(
                        self.loc(ctx),
                        ElementWiseBinaryMemrefOpConversionErr::ExpectedMemrefTypeNotFound
                    )
                })?
                .element_type();
            let mut state = State {
                rewriter: scoped_rewriter,
                memref_result: self.get_result_memref(ctx),
                memref_lhs: self.get_lhs_memref(ctx),
                memref_rhs: self.get_rhs_memref(ctx),
                op_fn: self.build_llvm_op(),
                elem_ty: element_ty,
            };
            NDForOp::new(
                ctx,
                lbs,
                sizes,
                steps,
                |ctx, state, inserter, indices| {
                    let rewriter = &mut state.rewriter;
                    rewriter.set_insertion_point(inserter.get_insertion_point());

                    let element_ty = state.elem_ty;
                    let value_ty = signless_type(ctx, element_ty);
                    let lhs_loaded =
                        LoadOp::new(ctx, element_ty, state.memref_lhs, indices.clone());
                    let rhs_loaded =
                        LoadOp::new(ctx, element_ty, state.memref_rhs, indices.clone());
                    rewriter.append_op(ctx, &lhs_loaded);
                    rewriter.append_op(ctx, &rhs_loaded);
                    let lhs = bitcast_to(ctx, rewriter, lhs_loaded.get_result(ctx), value_ty);
                    let rhs = bitcast_to(ctx, rewriter, rhs_loaded.get_result(ctx), value_ty);

                    let result = (state.op_fn)(ctx, lhs, rhs, element_ty);
                    rewriter.append_operation(ctx, result);
                    let result = result.deref(ctx).get_result(0);
                    let result = bitcast_to(ctx, rewriter, result, element_ty);

                    let store_op = StoreOp::new(ctx, result, state.memref_result, indices);
                    rewriter.append_op(ctx, &store_op);
                },
                &mut state,
            )
        };

        rewriter.append_op(ctx, &ndforop);
        rewriter.replace_operation(ctx, self.get_operation(), ndforop.get_operation());
        Ok(())
    }

    /// Build the per-element LLVM op from
    /// (1) two signless element values and
    /// (2) their element type before conversion to LLVM's signless types.
    /// The caller inserts the returned op.
    fn build_llvm_op(&self) -> fn(&mut Context, Value, Value, TypeHandle) -> Ptr<Operation>;
}

/// Build `lhs + rhs`, with wrap-around for integers.
/// `lhs` and `rhs` must be signless.
/// `elem_ty` must be before conversion to LLVM's signless types.
fn build_add(ctx: &mut Context, lhs: Value, rhs: Value, elem_ty: TypeHandle) -> Ptr<Operation> {
    if type_impls::<dyn FloatTypeInterface>(&*elem_ty.deref(ctx)) {
        pliron_llvm::ops::FAddOp::new_with_fast_math_flags(
            ctx,
            lhs,
            rhs,
            FastmathFlagsAttr::default(),
        )
        .get_operation()
    } else {
        pliron_llvm::ops::AddOp::new_with_overflow_flag(
            ctx,
            lhs,
            rhs,
            IntegerOverflowFlagsAttr::default(),
        )
        .get_operation()
    }
}

impl ElementWiseBinaryMemrefOpToCF for AddOp {
    fn build_llvm_op(&self) -> fn(&mut Context, Value, Value, TypeHandle) -> Ptr<Operation> {
        build_add
    }
}

#[op_interface_impl]
impl ToCFDialect for AddOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        <Self as ElementWiseBinaryMemrefOpToCF>::rewrite(self, ctx, rewriter, operands_info)
    }
}

impl ElementWiseBinaryMemrefOpToCF for SubOp {
    fn build_llvm_op(
        &self,
    ) -> fn(&mut Context, Value, Value, elem_ty: TypeHandle) -> Ptr<Operation> {
        |ctx, lhs, rhs, elem_ty| {
            if type_impls::<dyn FloatTypeInterface>(&*elem_ty.deref(ctx)) {
                pliron_llvm::ops::FSubOp::new_with_fast_math_flags(
                    ctx,
                    lhs,
                    rhs,
                    FastmathFlagsAttr::default(),
                )
                .get_operation()
            } else {
                pliron_llvm::ops::SubOp::new_with_overflow_flag(
                    ctx,
                    lhs,
                    rhs,
                    IntegerOverflowFlagsAttr::default(),
                )
                .get_operation()
            }
        }
    }
}

#[op_interface_impl]
impl ToCFDialect for SubOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        <Self as ElementWiseBinaryMemrefOpToCF>::rewrite(self, ctx, rewriter, operands_info)
    }
}

/// Build `lhs * rhs`, with wrap-around for integers.
/// `lhs` and `rhs` must be signless.
/// `elem_ty` must be before conversion to LLVM's signless types.
fn build_mul(ctx: &mut Context, lhs: Value, rhs: Value, elem_ty: TypeHandle) -> Ptr<Operation> {
    if type_impls::<dyn FloatTypeInterface>(&*elem_ty.deref(ctx)) {
        pliron_llvm::ops::FMulOp::new_with_fast_math_flags(
            ctx,
            lhs,
            rhs,
            FastmathFlagsAttr::default(),
        )
        .get_operation()
    } else {
        pliron_llvm::ops::MulOp::new_with_overflow_flag(
            ctx,
            lhs,
            rhs,
            IntegerOverflowFlagsAttr::default(),
        )
        .get_operation()
    }
}

impl ElementWiseBinaryMemrefOpToCF for MemrefMulOp {
    fn build_llvm_op(&self) -> fn(&mut Context, Value, Value, TypeHandle) -> Ptr<Operation> {
        build_mul
    }
}

#[op_interface_impl]
impl ToCFDialect for MemrefMulOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        <Self as ElementWiseBinaryMemrefOpToCF>::rewrite(self, ctx, rewriter, operands_info)
    }
}

impl ElementWiseBinaryMemrefOpToCF for DivOp {
    fn build_llvm_op(
        &self,
    ) -> fn(&mut Context, Value, Value, elem_ty: TypeHandle) -> Ptr<Operation> {
        |ctx, lhs, rhs, elem_ty| match int_signedness(ctx, elem_ty) {
            None => pliron_llvm::ops::FDivOp::new_with_fast_math_flags(
                ctx,
                lhs,
                rhs,
                FastmathFlagsAttr::default(),
            )
            .get_operation(),
            Some(Signedness::Unsigned) => {
                pliron_llvm::ops::UDivOp::new(ctx, lhs, rhs).get_operation()
            }
            Some(Signedness::Signed | Signedness::Signless) => {
                pliron_llvm::ops::SDivOp::new(ctx, lhs, rhs).get_operation()
            }
        }
    }
}

#[op_interface_impl]
impl ToCFDialect for DivOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        <Self as ElementWiseBinaryMemrefOpToCF>::rewrite(self, ctx, rewriter, operands_info)
    }
}

/// Build a call to `llvm.{base_name}.{suffix}` with `lhs` and `rhs` as its arguments,
/// where `suffix` is the mangled type of `lhs`.
fn build_binary_intrinsic(
    ctx: &mut Context,
    base_name: &str,
    lhs: Value,
    rhs: Value,
) -> Ptr<Operation> {
    let value_ty = lhs.get_type(ctx);
    let suffix = llvm_mangled_ty(ctx, value_ty, Location::Unknown)
        .expect("Every float and integer type must have an LLVM intrinsic overload");
    let intrinsic_name: StringAttr = format!("llvm.{base_name}.{suffix}").into();
    let func_ty = FuncType::get(ctx, value_ty, vec![value_ty, value_ty], false);
    CallIntrinsicOp::new(ctx, intrinsic_name, func_ty, vec![lhs, rhs]).get_operation()
}

/// Signedness of integer `elem_ty`, or `None` for a float.
fn int_signedness(ctx: &Context, elem_ty: TypeHandle) -> Option<Signedness> {
    let elem_ty_ref = elem_ty.deref(ctx);
    if type_impls::<dyn FloatTypeInterface>(&*elem_ty_ref) {
        return None;
    }
    let int_ty = elem_ty_ref
        .downcast_ref::<IntegerType>()
        .expect("A memref element type must be a float or an integer");
    Some(int_ty.signedness())
}

/// Build the maximum of `lhs` and `rhs`, as described for [MaxOp].
/// `lhs` and `rhs` must be signless.
/// `elem_ty` must be before conversion to LLVM's signless types.
fn build_max(ctx: &mut Context, lhs: Value, rhs: Value, elem_ty: TypeHandle) -> Ptr<Operation> {
    let base_name = match int_signedness(ctx, elem_ty) {
        None => "maximum",
        Some(Signedness::Unsigned) => "umax",
        Some(Signedness::Signed | Signedness::Signless) => "smax",
    };
    build_binary_intrinsic(ctx, base_name, lhs, rhs)
}

impl ElementWiseBinaryMemrefOpToCF for MaxOp {
    fn build_llvm_op(&self) -> fn(&mut Context, Value, Value, TypeHandle) -> Ptr<Operation> {
        build_max
    }
}

#[op_interface_impl]
impl ToCFDialect for MaxOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        <Self as ElementWiseBinaryMemrefOpToCF>::rewrite(self, ctx, rewriter, operands_info)
    }
}

/// Build the minimum of `lhs` and `rhs`, as described for [MinOp].
/// `lhs` and `rhs` must be signless.
/// `elem_ty` must be before conversion to LLVM's signless types.
fn build_min(ctx: &mut Context, lhs: Value, rhs: Value, elem_ty: TypeHandle) -> Ptr<Operation> {
    let base_name = match int_signedness(ctx, elem_ty) {
        None => "minimum",
        Some(Signedness::Unsigned) => "umin",
        Some(Signedness::Signed | Signedness::Signless) => "smin",
    };
    build_binary_intrinsic(ctx, base_name, lhs, rhs)
}

impl ElementWiseBinaryMemrefOpToCF for MinOp {
    fn build_llvm_op(&self) -> fn(&mut Context, Value, Value, TypeHandle) -> Ptr<Operation> {
        build_min
    }
}

#[op_interface_impl]
impl ToCFDialect for MinOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        <Self as ElementWiseBinaryMemrefOpToCF>::rewrite(self, ctx, rewriter, operands_info)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ElementWiseUnaryMemrefOpConversionErr {
    #[error("Expected memref operand type not found among the previous types of the operand")]
    ExpectedMemrefTypeNotFound,
    #[error("{op} cannot be lowered for the element type {ty}")]
    UnsupportedElementType { op: String, ty: String },
    #[error("Nearest symbol table not found")]
    NearestSymbolTableNotFound,
}

/// Shared lowering for elementwise unary ops ([ElementWiseUnaryMemrefOpInterface]).
/// An [NDForOp] over the result shape:
/// * loads the input
/// * applies the scalar LLVM op(s)
/// * stores the result
/// * inserts casts to / from signless integers when necessary
///
/// ```text
/// memref.exp %res <- exp(%input)
/// ```
///
/// becomes approximately:
///
/// ```text
/// cf.ndfor (%i, %j) = (0, 0) to (%d0, %d1) step (1, 1) {
///   %a = memref.load %input[%i, %j]
///   %e = llvm.call_intrinsic @llvm.exp.f32 (%a)
///   memref.store %e, %res[%i, %j]
/// }
/// ```
trait ElementWiseUnaryMemrefOpToCF: ElementWiseUnaryMemrefOpInterface {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let memref_result = self.get_result_memref(ctx);
        let element_ty = operands_info
            .lookup_most_recent_of_type::<RankedMemrefType>(ctx, memref_result)
            .ok_or_else(|| {
                input_error!(
                    self.loc(ctx),
                    ElementWiseUnaryMemrefOpConversionErr::ExpectedMemrefTypeNotFound
                )
            })?
            .element_type();

        // Compute the loop upper bounds based on the memref operand.
        let sizes = descriptor::unpack_sizes(ctx, rewriter, memref_result);

        let const_index_0 = IndexConstantOp::new(ctx, 0);
        let const_index_1 = IndexConstantOp::new(ctx, 1);
        rewriter.append_op(ctx, &const_index_0);
        rewriter.append_op(ctx, &const_index_1);

        let lbs = vec![const_index_0.get_result(ctx); sizes.len()];
        let steps = vec![const_index_1.get_result(ctx); sizes.len()];

        let ndforop = {
            let scoped_rewriter = ScopedRewriter::new(rewriter, OpInsertionPoint::Unset);
            struct State<'a, OpTy: ?Sized> {
                op: &'a OpTy,
                rewriter: ScopedRewriter<'a>,
                memref_result: Value,
                memref_input: Value,
                elem_ty: TypeHandle,
                status: Result<()>,
            }
            let mut state = State {
                op: self,
                rewriter: scoped_rewriter,
                memref_result,
                memref_input: self.get_input_memref(ctx),
                elem_ty: element_ty,
                status: Ok(()),
            };
            let ndforop = NDForOp::new(
                ctx,
                lbs,
                sizes,
                steps,
                |ctx, state, inserter, indices| {
                    let rewriter = &mut state.rewriter;
                    rewriter.set_insertion_point(inserter.get_insertion_point());

                    let element_ty = state.elem_ty;
                    let value_ty = signless_type(ctx, element_ty);
                    let loaded = LoadOp::new(ctx, element_ty, state.memref_input, indices.clone());
                    rewriter.append_op(ctx, &loaded);
                    let input = bitcast_to(ctx, rewriter, loaded.get_result(ctx), value_ty);

                    let result = match state.op.build_element(ctx, rewriter, input, element_ty) {
                        Ok(result) => result,
                        Err(err) => {
                            state.status = Err(err);
                            return;
                        }
                    };
                    let result = bitcast_to(ctx, rewriter, result, element_ty);

                    let store_op = StoreOp::new(ctx, result, state.memref_result, indices);
                    rewriter.append_op(ctx, &store_op);
                },
                &mut state,
            );
            state.status?;
            ndforop
        };

        rewriter.append_op(ctx, &ndforop);
        rewriter.replace_operation(ctx, self.get_operation(), ndforop.get_operation());
        Ok(())
    }

    /// Generate code for one result element and return that element.
    ///
    /// `input` must be signless.
    /// `element_ty` must be before conversion to LLVM's signless types.
    fn build_element(
        &self,
        ctx: &mut Context,
        inserter: &mut dyn Inserter,
        input: Value,
        element_ty: TypeHandle,
    ) -> Result<Value>;
}

/// Build a call to `llvm.{base_name}.{suffix}` with `input` as its argument,
/// where `suffix` is the mangled type of `input`.
fn build_unary_intrinsic(ctx: &mut Context, base_name: &str, input: Value) -> Ptr<Operation> {
    let value_ty = input.get_type(ctx);
    let suffix = llvm_mangled_ty(ctx, value_ty, Location::Unknown)
        .expect("Every float and integer type must have an LLVM intrinsic overload");
    let intrinsic_name: StringAttr = format!("llvm.{base_name}.{suffix}").into();
    let func_ty = FuncType::get(ctx, value_ty, vec![value_ty], false);
    CallIntrinsicOp::new(ctx, intrinsic_name, func_ty, vec![input]).get_operation()
}

/// Implement [ToCFDialect] for elementwise unary memref `$op`s,
/// by lowering each element to a call to `llvm.$intrinsic.*`.
macro_rules! impl_unary_intrinsic_to_cf {
    ($($op:ty => $intrinsic:literal),+ $(,)?) => {
        $(
            impl ElementWiseUnaryMemrefOpToCF for $op {
                fn build_element(
                    &self,
                    ctx: &mut Context,
                    inserter: &mut dyn Inserter,
                    input: Value,
                    _element_ty: TypeHandle,
                ) -> Result<Value> {
                    let call = build_unary_intrinsic(ctx, $intrinsic, input);
                    inserter.append_operation(ctx, call);
                    Ok(call.deref(ctx).get_result(0))
                }
            }

            #[op_interface_impl]
            impl ToCFDialect for $op {
                fn rewrite(
                    &self,
                    ctx: &mut Context,
                    rewriter: &mut DialectConversionRewriter,
                    operands_info: &OperandsInfo,
                ) -> Result<()> {
                    <Self as ElementWiseUnaryMemrefOpToCF>::rewrite(
                        self,
                        ctx,
                        rewriter,
                        operands_info,
                    )
                }
            }
        )+
    };
}

impl_unary_intrinsic_to_cf!(
    ExpOp => "exp",
    LogOp => "log",
    SqrtOp => "sqrt",
);

/// Pick the right `libm` "erf" function and its operand type, for `element_ty`.
///
/// | `element_ty` | `libm` function | operand type |
/// |--------------|-----------------|--------------|
/// | f16          | `erff`          | f32          |
/// | f32          | `erff`          | f32          |
/// | f64          | `erf`           | f64          |
///
/// Returns `None` for any other type.
fn erf_function(ctx: &Context, element_ty: TypeHandle) -> Option<(Identifier, TypeHandle)> {
    let ty = element_ty.deref(ctx);
    if ty.is::<FP16Type>() || ty.is::<FP32Type>() {
        Some((ident!("erff"), FP32Type::get(ctx).into()))
    } else if ty.is::<FP64Type>() {
        Some((ident!("erf"), FP64Type::get(ctx).into()))
    } else {
        None
    }
}

/// Lower each element to a call to [erf_function]
impl ElementWiseUnaryMemrefOpToCF for ErfOp {
    fn build_element(
        &self,
        ctx: &mut Context,
        inserter: &mut dyn Inserter,
        input: Value,
        element_ty: TypeHandle,
    ) -> Result<Value> {
        let Some((name, function_ty)) = erf_function(ctx, element_ty) else {
            return input_err!(
                self.loc(ctx),
                ElementWiseUnaryMemrefOpConversionErr::UnsupportedElementType {
                    op: Self::get_opid_static().to_string(),
                    ty: element_ty.disp(ctx).to_string(),
                }
            );
        };
        let symbol_table_op = nearest_symbol_table(ctx, self.get_operation()).ok_or_else(|| {
            input_error!(
                self.loc(ctx),
                ElementWiseUnaryMemrefOpConversionErr::NearestSymbolTableNotFound
            )
        })?;
        lookup_or_insert_function(
            ctx,
            &mut SymbolTableCollection::default(),
            symbol_table_op,
            name.clone(),
            function_ty,
            vec![function_ty],
            false,
        )?;

        let needs_cast = function_ty != element_ty;
        let mut argument = input;
        if needs_cast {
            let extended = FPExtOp::new(ctx, argument, function_ty);
            extended.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
            inserter.append_op(ctx, &extended);
            argument = extended.get_result(ctx);
        }
        let callee_ty = FuncType::get(ctx, function_ty, vec![function_ty], false);
        let call = CallOp::new(ctx, CallOpCallable::Direct(name), callee_ty, vec![argument]);
        inserter.append_op(ctx, &call);
        let mut result = call.get_result(ctx);
        if needs_cast {
            let truncated = FPTruncOp::new(ctx, result, element_ty);
            truncated.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
            inserter.append_op(ctx, &truncated);
            result = truncated.get_result(ctx);
        }
        Ok(result)
    }
}

#[op_interface_impl]
impl ToCFDialect for ErfOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        <Self as ElementWiseUnaryMemrefOpToCF>::rewrite(self, ctx, rewriter, operands_info)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ReduceOpConversionErr {
    #[error("Expected memref operand type not found among the previous types of the operand")]
    ExpectedMemrefTypeNotFound,
}

/// Lowers `memref.reduce` to an [NDForOp] over the input shape.
///
/// - Each iteration combines one input element into the accumulator element that it maps to.
/// - The accumulator indices are derived from the input indices,
///   by setting the indices of the reduced dimensions to 0.
///
/// ```text
/// memref.reduce <Sum> [1] %input into %accum
/// ```
///
/// becomes approximately:
///
/// ```text
/// cf.ndfor (%i, %j) = (0, 0) to (%d0, %d1) step (1, 1) {
///   %acc = memref.load %accum[%i, 0]
///   %x = memref.load %input[%i, %j]
///   %s = llvm.fadd %acc, %x
///   memref.store %s, %accum[%i, 0]
/// }
/// ```
#[op_interface_impl]
impl ToCFDialect for ReduceOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let memref_input = self.input(ctx);
        let memref_accum = self.accum(ctx);
        let reduced_dims = self.reduction_dims(ctx);

        // Recover the element type from before the memref descriptor conversion.
        let element_ty = operands_info
            .lookup_most_recent_of_type::<RankedMemrefType>(ctx, memref_accum)
            .ok_or_else(|| {
                input_error!(
                    self.loc(ctx),
                    ReduceOpConversionErr::ExpectedMemrefTypeNotFound
                )
            })?
            .element_type();
        let combine_fn: fn(&mut Context, Value, Value, TypeHandle) -> Ptr<Operation> =
            match self.reduction_kind(ctx) {
                ReductionKindAttr::Sum => build_add,
                ReductionKindAttr::Prod => build_mul,
                ReductionKindAttr::Max => build_max,
                ReductionKindAttr::Min => build_min,
            };

        let sizes = descriptor::unpack_sizes(ctx, rewriter, memref_input);

        let const_index_0 = IndexConstantOp::new(ctx, 0);
        let const_index_1 = IndexConstantOp::new(ctx, 1);
        rewriter.append_op(ctx, &const_index_0);
        rewriter.append_op(ctx, &const_index_1);
        let zero = const_index_0.get_result(ctx);

        let lbs = vec![zero; sizes.len()];
        let steps = vec![const_index_1.get_result(ctx); sizes.len()];

        let ndforop = {
            let scoped_rewriter = ScopedRewriter::new(rewriter, OpInsertionPoint::Unset);
            struct State<'a> {
                rewriter: ScopedRewriter<'a>,
                memref_input: Value,
                memref_accum: Value,
                reduced_dims: Vec<usize>,
                zero: Value,
                combine_fn: fn(&mut Context, Value, Value, TypeHandle) -> Ptr<Operation>,
                elem_ty: TypeHandle,
            }
            let mut state = State {
                rewriter: scoped_rewriter,
                memref_input,
                memref_accum,
                reduced_dims,
                zero,
                combine_fn,
                elem_ty: element_ty,
            };
            NDForOp::new(
                ctx,
                lbs,
                sizes,
                steps,
                |ctx, state, inserter, indices| {
                    let rewriter = &mut state.rewriter;
                    rewriter.set_insertion_point(inserter.get_insertion_point());

                    let accum_indices: Vec<Value> = indices
                        .iter()
                        .enumerate()
                        .map(|(i, &index)| {
                            if state.reduced_dims.contains(&i) {
                                state.zero
                            } else {
                                index
                            }
                        })
                        .collect();

                    let element_ty = state.elem_ty;
                    let value_ty = signless_type(ctx, element_ty);
                    let load_acc =
                        LoadOp::new(ctx, element_ty, state.memref_accum, accum_indices.clone());
                    rewriter.append_op(ctx, &load_acc);
                    let load_input = LoadOp::new(ctx, element_ty, state.memref_input, indices);
                    rewriter.append_op(ctx, &load_input);
                    let acc = bitcast_to(ctx, rewriter, load_acc.get_result(ctx), value_ty);
                    let input = bitcast_to(ctx, rewriter, load_input.get_result(ctx), value_ty);

                    let combined = (state.combine_fn)(ctx, acc, input, element_ty);
                    rewriter.append_operation(ctx, combined);
                    let combined = combined.deref(ctx).get_result(0);
                    let combined = bitcast_to(ctx, rewriter, combined, element_ty);

                    let store = StoreOp::new(ctx, combined, state.memref_accum, accum_indices);
                    rewriter.append_op(ctx, &store);
                },
                &mut state,
            )
        };

        rewriter.append_op(ctx, &ndforop);
        rewriter.replace_operation(ctx, self.get_operation(), ndforop.get_operation());
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum MemrefMatMulOpConversionErr {
    #[error("Expected memref operand type not found among the previous types of the operand")]
    ExpectedMemrefTypeNotFound,
}

/// Lowering for [MemrefMatMulOp] -> 3D [NDForOp] over (i, j, k):
///
/// ```text
/// result[i,j] = accum[i,j] + sum_k(lhs[i,k] * rhs[k,j])
/// ```
///
/// The op result aliases with the accumulator memref.
///
/// ```text
/// memref.matmul %lhs, %rhs, %accum
/// ```
///
/// becomes approximately:
///
/// ```text
/// cf.ndfor (%i, %j, %k) = (0, 0, 0) to (%m, %n, %k_size) step (1, 1, 1) {
///   %acc = memref.load %accum[%i, %j]
///   %a = memref.load %lhs[%i, %k]
///   %b = memref.load %rhs[%k, %j]
///   %mul = llvm.fmul %a, %b
///   %sum = llvm.fadd %acc, %mul
///   memref.store %sum, %accum[%i, %j]
/// }
/// ```
#[op_interface_impl]
impl ToCFDialect for MemrefMatMulOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let memref_lhs = self.get_lhs_memref(ctx);
        let memref_rhs = self.get_rhs_memref(ctx);
        let memref_accum = self.get_accum_memref(ctx);

        // Recover the element type from before the memref descriptor conversion.
        let element_ty = operands_info
            .lookup_most_recent_of_type::<RankedMemrefType>(ctx, memref_accum)
            .ok_or_else(|| {
                input_error!(
                    self.loc(ctx),
                    MemrefMatMulOpConversionErr::ExpectedMemrefTypeNotFound
                )
            })?
            .element_type();

        // Unpack loop bounds: M, N from accum sizes; K from lhs dim 1.
        let accum_sizes = descriptor::unpack_sizes(ctx, rewriter, memref_accum);
        let m_size = accum_sizes[0];
        let n_size = accum_sizes[1];

        let lhs_sizes = descriptor::unpack_sizes(ctx, rewriter, memref_lhs);
        let k_size = lhs_sizes[1];

        let const_0 = IndexConstantOp::new(ctx, 0);
        let const_1 = IndexConstantOp::new(ctx, 1);
        rewriter.append_op(ctx, &const_0);
        rewriter.append_op(ctx, &const_1);
        let lb0 = const_0.get_result(ctx);
        let step1 = const_1.get_result(ctx);

        // Accumulate into the provided accumulator/result memref.
        let ndfor = {
            let scoped_rewriter = ScopedRewriter::new(rewriter, OpInsertionPoint::Unset);
            struct AccumState<'a> {
                rewriter: ScopedRewriter<'a>,
                memref_accum: Value,
                memref_lhs: Value,
                memref_rhs: Value,
                elem_ty: TypeHandle,
            }
            let mut state = AccumState {
                rewriter: scoped_rewriter,
                memref_accum,
                memref_lhs,
                memref_rhs,
                elem_ty: element_ty,
            };
            NDForOp::new(
                ctx,
                vec![lb0, lb0, lb0],
                vec![m_size, n_size, k_size],
                vec![step1, step1, step1],
                |ctx, state, inserter, indices| {
                    let rewriter = &mut state.rewriter;
                    rewriter.set_insertion_point(inserter.get_insertion_point());

                    let i = indices[0];
                    let j = indices[1];
                    let k = indices[2];
                    let elem_ty = state.elem_ty;
                    let value_ty = signless_type(ctx, elem_ty);

                    // Load accumulator: acc = accum[i, j]
                    let load_acc = LoadOp::new(ctx, elem_ty, state.memref_accum, vec![i, j]);
                    rewriter.append_op(ctx, &load_acc);
                    // Load a = lhs[i, k]
                    let load_a = LoadOp::new(ctx, elem_ty, state.memref_lhs, vec![i, k]);
                    rewriter.append_op(ctx, &load_a);
                    // Load b = rhs[k, j]
                    let load_b = LoadOp::new(ctx, elem_ty, state.memref_rhs, vec![k, j]);
                    rewriter.append_op(ctx, &load_b);
                    let acc = bitcast_to(ctx, rewriter, load_acc.get_result(ctx), value_ty);
                    let a = bitcast_to(ctx, rewriter, load_a.get_result(ctx), value_ty);
                    let b = bitcast_to(ctx, rewriter, load_b.get_result(ctx), value_ty);

                    // mul = a * b
                    let mul = build_mul(ctx, a, b, elem_ty);
                    rewriter.append_operation(ctx, mul);

                    // new_acc = acc + mul
                    let mul_result = mul.deref(ctx).get_result(0);
                    let add = build_add(ctx, acc, mul_result, elem_ty);
                    rewriter.append_operation(ctx, add);

                    // Store accum[i, j] = new_acc
                    let add_result = add.deref(ctx).get_result(0);
                    let new_acc = bitcast_to(ctx, rewriter, add_result, elem_ty);
                    let store = StoreOp::new(ctx, new_acc, state.memref_accum, vec![i, j]);
                    rewriter.append_op(ctx, &store);
                },
                &mut state,
            )
        };
        rewriter.append_op(ctx, &ndfor);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![memref_accum]);
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CopyOpConversionErr {
    #[error("Missing operand info for memref.copy source operand")]
    MissingSourceOperandInfo,
}

#[derive(Debug, thiserror::Error)]
pub enum SubviewOpConversionErr {
    #[error("Missing memref_subview_slice_params attribute on memref.subview")]
    MissingSliceParams,
}

/// Replace [CopyOp] with:
/// * an [NDForOp] over the destination shape
/// * a load from the source and a store to the destination in each iteration
///
/// ```text
/// memref.copy %dst <- %src
/// ```
///
/// becomes approximately:
///
/// ```text
/// cf.ndfor (%i, %j) = (0, 0) to (%d0, %d1) step (1, 1) {
///   %v = memref.load %src[%i, %j]
///   memref.store %v, %dst[%i, %j]
/// }
/// ```
#[op_interface_impl]
impl ToCFDialect for CopyOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let source = self.source(ctx);
        let destination = self.destination(ctx);

        let element_ty = operands_info
            .lookup_most_recent_of_type::<RankedMemrefType>(ctx, source)
            .ok_or_else(|| {
                input_error!(self.loc(ctx), CopyOpConversionErr::MissingSourceOperandInfo)
            })?
            .element_type();
        let sizes = descriptor::unpack_sizes(ctx, rewriter, destination);
        let rank = sizes.len();

        let const_zero = IndexConstantOp::new(ctx, 0);
        let const_one = IndexConstantOp::new(ctx, 1);
        rewriter.append_op(ctx, &const_zero);
        rewriter.append_op(ctx, &const_one);
        let lb0 = const_zero.get_result(ctx);
        let step1 = const_one.get_result(ctx);
        let lbs = vec![lb0; rank];
        let loop_steps = vec![step1; rank];

        let ndfor = {
            let scoped_rewriter = ScopedRewriter::new(rewriter, OpInsertionPoint::Unset);
            struct State<'a> {
                rewriter: ScopedRewriter<'a>,
                memref_dst: Value,
                memref_src: Value,
                elem_ty: TypeHandle,
            }
            let mut state = State {
                rewriter: scoped_rewriter,
                memref_dst: destination,
                memref_src: source,
                elem_ty: element_ty,
            };
            NDForOp::new(
                ctx,
                lbs,
                sizes,
                loop_steps,
                |ctx, state, inserter, dst_indices| {
                    let rewriter = &mut state.rewriter;
                    rewriter.set_insertion_point(inserter.get_insertion_point());
                    let load =
                        LoadOp::new(ctx, state.elem_ty, state.memref_src, dst_indices.clone());
                    rewriter.append_op(ctx, &load);
                    let store =
                        StoreOp::new(ctx, load.get_result(ctx), state.memref_dst, dst_indices);
                    rewriter.append_op(ctx, &store);
                },
                &mut state,
            )
        };

        rewriter.append_op(ctx, &ndfor);
        rewriter.replace_operation(ctx, self.get_operation(), ndfor.get_operation());
        Ok(())
    }
}

/// Replace [SubviewOp] with a new descriptor over the source storage.
/// There is no data movement.
/// * the pointers are unchanged
/// * the offset moves to the first element of the view
/// * each stride is scaled by its step
/// * dropped dimensions lose their size and stride
///
/// ```text
/// %v = memref.subview %m[%o0, %o1] [%s0, %s1] [%t0, %t1]
/// ```
///
/// becomes approximately:
///
/// ```text
/// %v = <descriptor {
///        allocated: <allocated pointer of %m>,
///        aligned: <aligned pointer of %m>,
///        offset: offset + %o0 * stride0 + %o1 * stride1,
///        sizes: [%s0, %s1],
///        strides: [stride0 * %t0, stride1 * %t1],
///      }>
/// ```
#[op_interface_impl]
impl ToCFDialect for SubviewOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let source = self.source(ctx);
        let result_ty = TypedHandle::<RankedMemrefType>::from_handle(self.result_type(ctx), ctx)
            .expect("SubviewOp result must be a RankedMemrefType");

        let source_descriptor = descriptor::unpack_descriptor(ctx, rewriter, source);
        let offsets = materialize_slice_params(ctx, rewriter, &self.slice_offsets(ctx));
        let sizes = materialize_slice_params(ctx, rewriter, &self.slice_sizes(ctx));
        let steps = materialize_slice_params(ctx, rewriter, &self.slice_steps(ctx));

        let new_offset = offsets.iter().zip(source_descriptor.strides.iter()).fold(
            source_descriptor.offset,
            |current_offset, (offset, stride)| {
                let scaled_offset = IndexMulOp::new(ctx, *offset, *stride);
                rewriter.append_op(ctx, &scaled_offset);
                let sum = IndexAddOp::new(ctx, current_offset, scaled_offset.get_result(ctx));
                rewriter.append_op(ctx, &sum);
                sum.get_result(ctx)
            },
        );

        let dropped_dims = self.dropped_dims(ctx);

        let new_strides =
            source_descriptor
                .strides
                .iter()
                .zip(steps.iter())
                .map(|(stride, step)| {
                    let new_stride = IndexMulOp::new(ctx, *stride, *step);
                    rewriter.append_op(ctx, &new_stride);
                    new_stride.get_result(ctx)
                });

        // Remove the size and stride of each dropped dimension. See `layout::subview_layout`.
        let (kept_sizes, kept_strides) = sizes
            .into_iter()
            .zip(new_strides)
            .enumerate()
            .filter(|(dim, _)| !dropped_dims.contains(dim))
            .map(|(_, size_and_stride)| size_and_stride)
            .unzip();

        let result_descriptor = descriptor::pack_descriptor(
            ctx,
            rewriter,
            result_ty,
            descriptor::Descriptor {
                allocated_ptr: source_descriptor.allocated_ptr,
                aligned_ptr: source_descriptor.aligned_ptr,
                offset: new_offset,
                sizes: kept_sizes,
                strides: kept_strides,
            },
        )?;

        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result_descriptor]);
        Ok(())
    }
}

/// Replace [TransposeOp] with a new descriptor over the source storage,
/// with the sizes and strides permuted.
///
/// ```text
/// %t = memref.transpose %m [1, 0]
/// ```
///
/// becomes approximately:
///
/// ```text
/// %t = <descriptor {
///        allocated: <allocated pointer of %m>,
///        aligned: <aligned pointer of %m>,
///        offset: <offset of %m>,
///        sizes: [size1, size0],
///        strides: [stride1, stride0],
///      }>
/// ```
#[op_interface_impl]
impl ToCFDialect for TransposeOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let result_ty = TypedHandle::<RankedMemrefType>::from_handle(self.result_type(ctx), ctx)
            .expect("TransposeOp result must be a RankedMemrefType");
        let permutation = self.permutation(ctx);
        let source_descriptor = descriptor::unpack_descriptor(ctx, rewriter, self.source(ctx));
        let result_descriptor = descriptor::pack_descriptor(
            ctx,
            rewriter,
            result_ty,
            descriptor::Descriptor {
                sizes: permute(&source_descriptor.sizes, &permutation),
                strides: permute(&source_descriptor.strides, &permutation),
                ..source_descriptor
            },
        )?;
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result_descriptor]);
        Ok(())
    }
}

/// Ranked memref types are converted to LLVM struct types with details.
///
/// ```text
/// memref<?x4xf32>
/// ```
///
/// becomes:
///
/// ```text
/// llvm.struct <(llvm.ptr, llvm.ptr, i64, [2 x i64], [2 x i64])>
/// ```
#[type_interface_impl]
impl ToLLVMType for RankedMemrefType {
    fn convert(&self, ctx: &Context) -> Result<TypeHandle> {
        // Compute an LLVM struct type with the following fields:
        // * allocated pointer (ptr)
        // * aligned pointer (ptr)
        // * offset (i64)
        // * sizes (i64 array of length rank)
        // * strides (i64 array of length rank)
        let rank: u64 = self.rank().try_into().expect("Rank should fit into u64");
        let ptr = pliron_llvm::types::PointerType::get(ctx, 0);
        let i64 = pliron::builtin::types::IntegerType::get(ctx, 64, Signedness::Signless);
        let sizes_array = pliron_llvm::types::ArrayType::get(ctx, i64.into(), rank);
        let strides_array = sizes_array;
        let struct_ty = pliron_llvm::types::StructType::get_unnamed(
            ctx,
            (
                vec![
                    ptr.into(),
                    ptr.into(),
                    i64.into(),
                    sizes_array.into(),
                    strides_array.into(),
                ],
                StructLayout::Unpacked,
            ),
        );
        Ok(struct_ty.into())
    }
}

fn lower_llvm_load_op_to_llvm(
    load_op: &pliron_llvm::ops::LoadOp,
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
) -> Result<()> {
    let loaded_ty = load_op.get_result(ctx).get_type(ctx);
    let loaded_ty_ref = &*loaded_ty.deref(ctx);
    let to_memref_ty = type_cast::<dyn ToLLVMType>(loaded_ty_ref);
    let memref_ty = if let Some(to_memref_ty) = to_memref_ty {
        to_memref_ty.convert(ctx)?
    } else {
        loaded_ty
    };
    rewriter.set_value_type(ctx, load_op.get_result(ctx), memref_ty);
    Ok(())
}

/// Replace [ReshapeOp] with descriptor construction over the source storage.
/// The resulting descriptor reuses source allocated/aligned pointers and offset,
/// while recomputing sizes and strides for the new result shape.
///
/// ```text
/// %r = memref.reshape %m : memref<6xf32> to memref<2x3xf32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// %r = <descriptor {
///        allocated: <allocated pointer of %m>,
///        aligned: <aligned pointer of %m>,
///        offset: <offset of %m>,
///        sizes: [2, 3],
///        strides: [3, 1],
///      }>
/// ```
#[op_interface_impl]
impl ToCFDialect for ReshapeOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let source = self.get_source(ctx);
        let dynamic_dimensions = self.get_dynamic_dimensions(ctx);

        let result_memref_ty =
            TypedHandle::<RankedMemrefType>::from_handle(self.result_type(ctx), ctx)
                .expect("ReshapeOp result type must be RankedMemrefType");

        let (sizes, strides, _num_elems) =
            descriptor::compute_sizes_strides(ctx, rewriter, result_memref_ty, dynamic_dimensions);

        let allocated_ptr = descriptor::unpack_allocated_ptr(ctx, rewriter, source);
        let aligned_ptr = descriptor::unpack_aligned_ptr(ctx, rewriter, source);
        let offset = descriptor::unpack_offset(ctx, rewriter, source);

        let reshaped = descriptor::pack_descriptor(
            ctx,
            rewriter,
            result_memref_ty,
            descriptor::Descriptor {
                allocated_ptr,
                aligned_ptr,
                offset,
                sizes,
                strides,
            },
        )?;

        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![reshaped]);
        Ok(())
    }
}

/// Compute the data-layout of `op`.
/// It's either from an reachable module or the host if none exists.
fn data_layout(ctx: &Context, op: Ptr<Operation>) -> Result<DataLayout> {
    let module = Operation::get_op::<ModuleOp>(op, ctx)
        .or_else(|| find_ancestor_of_op_type::<ModuleOp>(ctx, op));
    match module {
        Some(module) => DataLayout::from_module_layout(ctx, module),
        None => DataLayout::host(),
    }
}

#[derive(Debug, thiserror::Error)]
pub enum GlobalOpConversionErr {
    #[error("memref.global of element type {0} cannot lower: the element type has no raw bytes")]
    UnsupportedElementType(String),
}

/// Replace [GlobalOp] with an [LlvmGlobalOp] holding the same data.
/// If the layout packing matches that of LLVM, the raw-buffer is wrapped with [BytesAttr].
/// and if not, each element is mapped to its own attribute and wraped with [AggregateAttr].
///
/// ```text
/// memref.global private constant @g dense<[1, 2, 3, 4]> : memref<2x2xi32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// llvm.global private constant @g : [16 x i8] = <bytes of 1, 2, 3, 4>
/// ```
#[op_interface_impl]
impl ToCFDialect for GlobalOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let memref_ty = self.memref_type(ctx);
        let (element_ty, num_elements) = {
            let memref_ty = memref_ty.deref(ctx);
            (
                memref_ty.element_type(),
                memref_ty
                    .num_elements()
                    .expect("The verifier establishes the static shape of memref.global"),
            )
        };
        let Ok(element) = DenseElementTypeHandle::from_handle(element_ty, ctx) else {
            return input_err!(
                self.loc(ctx),
                GlobalOpConversionErr::UnsupportedElementType(element_ty.disp(ctx).to_string())
            );
        };
        let element_size = element.deref(ctx).element_size();
        let mut layout = data_layout(ctx, self.get_operation())?;
        assert_eq!(
            element_size as u64,
            layout.type_store_size(ctx, element_ty)?,
            "the buffer of {} does not pack its elements as LLVM stores them",
            element_ty.disp(ctx)
        );
        let packs_exactly = layout.packs_exactly(ctx, element_ty)?;
        let array_ty = if packs_exactly {
            let i8_ty = IntegerType::get(ctx, 8, Signedness::Signless);
            ArrayType::get(ctx, i8_ty.into(), (num_elements * element_size) as u64)
        } else {
            ArrayType::get(ctx, element_ty, num_elements as u64)
        };

        let llvm_global = LlvmGlobalOp::new(ctx, self.get_symbol_name(ctx), array_ty.into());
        llvm_global.set_constant(ctx, self.is_constant(ctx));
        llvm_global.set_alignment(ctx, layout.abi_type_align(ctx, element_ty)?);

        // We delete this op right after, and thus move the initializer out.
        let initializer = self.take_initializer(ctx);

        // The absense of an initializer is assumed to indicate external linkage.
        // TODO: We may want to revisit this later and introduce an actual linkage attribute.
        let linkage = if initializer.is_none() {
            LinkageAttr::ExternalLinkage
        } else {
            LinkageAttr::PrivateLinkage
        };
        llvm_global.set_attr_llvm_global_linkage(ctx, linkage);

        if let Some(init) = initializer {
            let init = if init.is_all_zero() {
                Box::new(ZeroAttr(array_ty.into())) as AttrObj
            } else if packs_exactly {
                Box::new(BytesAttr::new(init.into_expanded_data(ctx))) as AttrObj
            } else {
                let element = element.deref(ctx);
                let elements = init
                    .into_expanded_data(ctx)
                    .chunks(element_size)
                    .map(|bytes| element.element_attr(ctx, bytes))
                    .collect();
                Box::new(AggregateAttr::new(elements, array_ty.into())) as AttrObj
            };
            llvm_global.set_initializer_value(ctx, init);
        }

        rewriter.append_op(ctx, &llvm_global);
        rewriter.replace_operation(ctx, self.get_operation(), llvm_global.get_operation());
        Ok(())
    }
}

/// Replace [GetGlobalOp] with
/// * The address of the LLVM global that holds the constant.
/// * A memref descriptor built around that address.
///
/// ```text
/// %m = memref.get_global @g : memref<2x2xi32>
/// ```
///
/// becomes approximately:
///
/// ```text
/// %p = llvm.addressof @g
/// %m = <descriptor {allocated: %p, aligned: %p, offset: 0, sizes: [2, 2], strides: [2, 1]}>
/// ```
#[op_interface_impl]
impl ToCFDialect for GetGlobalOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let memref_ty = TypedHandle::<RankedMemrefType>::from_handle(self.result_type(ctx), ctx)
            .expect("The result type of GetGlobalOp must be a RankedMemrefType");

        let address_of = AddressOfOp::new(ctx, self.global_name(ctx), 0);
        rewriter.append_op(ctx, &address_of);
        let global_ptr = address_of.get_result(ctx);

        assert!(memref_ty.deref(ctx).has_static_shape());
        let (sizes, strides, _num_elems) =
            descriptor::compute_sizes_strides(ctx, rewriter, memref_ty, vec![]);

        let offset = IndexConstantOp::new(ctx, 0);
        rewriter.append_op(ctx, &offset);

        let descriptor = descriptor::pack_descriptor(
            ctx,
            rewriter,
            memref_ty,
            descriptor::Descriptor {
                allocated_ptr: global_ptr,
                aligned_ptr: global_ptr,
                offset: offset.get_result(ctx),
                sizes,
                strides,
            },
        )?;

        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![descriptor]);
        Ok(())
    }
}

/// Implement [DialectConversion] for control-flow to CF conversion.
pub struct MemrefToCF;

impl DialectConversion for MemrefToCF {
    fn can_convert_op(&self, ctx: &Context, op: Ptr<Operation>) -> bool {
        op_impls::<dyn ToCFDialect>(&*Operation::get_op_dyn(op, ctx))
            || op_impls::<dyn RegionBranchOpInterface>(&*Operation::get_op_dyn(op, ctx))
            || Operation::get_op::<pliron_llvm::ops::LoadOp>(op, ctx).is_some()
    }

    fn can_convert_type(&self, ctx: &Context, ty: TypeHandle) -> bool {
        let ty = &*ty.deref(ctx);
        // Index types are converted in CFToLLVM
        type_impls::<dyn ToLLVMType>(ty) && !ty.is::<IndexType>()
    }

    fn convert_type(&mut self, ctx: &mut Context, ty: TypeHandle) -> Result<TypeHandle> {
        if !self.can_convert_type(ctx, ty) {
            return Ok(ty);
        }
        let ty_ref = &*ty.deref(ctx);
        let ty_converter = type_cast::<dyn ToLLVMType>(ty_ref)
            .expect("Convertible type must implement ToLLVMType");
        ty_converter.convert(ctx)
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        op: Ptr<Operation>,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        if op_impls::<dyn RegionBranchOpInterface>(&*Operation::get_op_dyn(op, ctx)) {
            // Update the results of region branch ops to the
            // converted types of the values that flow into them.
            let results: Vec<_> = op.deref(ctx).results().collect();
            for result in results {
                // RegionBranchOpInterface verifies that `result` and the values flowing into it have the same type.
                let converted = self.convert_type(ctx, result.get_type(ctx))?;
                rewriter.set_value_type(ctx, result, converted);
            }
            return Ok(());
        }
        if let Some(load_op) = Operation::get_op::<pliron_llvm::ops::LoadOp>(op, ctx) {
            return lower_llvm_load_op_to_llvm(&load_op, ctx, rewriter);
        }
        let op_dyn = Operation::get_op_dyn(op, ctx);
        let to_cf_op =
            op_cast::<dyn ToCFDialect>(&*op_dyn).expect("Matched Op must implement ToCFDialect");
        to_cf_op.rewrite(ctx, rewriter, operands_info)
    }
}

/// A cast changes only the static type, retaining the descriptor.
/// Uses of the result are replaced with the operand.
#[op_interface_impl]
impl ToCFDialect for MemrefCastOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        rewriter.replace_operation_with_values(
            ctx,
            self.get_operation(),
            vec![self.get_operand(ctx)],
        );
        Ok(())
    }
}
