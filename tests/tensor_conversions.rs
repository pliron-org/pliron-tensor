// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-tensor contributors

//! Test the tensor pipeline
//! - bufferization to memref
//! - Memref -> CF -> LLVM dialect
//! - execution of the result in a JIT.

use expect_test::expect_file;
use pliron::context::Context;

use pliron_llvm::llvm_sys::{
    core::{LLVMContext, LLVMModule},
    lljit::{LLVMLLJIT, SimpleJIT},
    target::initialize_native,
};

use pliron_tensor::tensor::{
    memory_management::{MallocFreeTMM, TensorMemoryManager},
    tracked_tmm::TrackedTMM,
};

mod common;
use common::{
    assert_module_round_trips, lookup_fn, lower_to_llvm_ir, parse_module,
    tensor::{
        Bf16, Operands, TestElement, arith_f32, arith_i32, arith_ui32, bufferize_module,
        check_binary_case, input_tensor, max_min_f32, max_min_i32, max_min_ui32, output_data,
        output_tensor, reduce_reference,
    },
};

/// Run `input_ir` through the full pipeline and return
/// (LLVMContext, lowered LLVM module, bufferized pliron IR)
fn compile<TMM: TensorMemoryManager>(
    ctx: &mut Context,
    tmm: &mut TMM,
    input_ir: &str,
) -> (LLVMContext, LLVMModule, String) {
    let (parsed_op, module_op) = parse_module(ctx, input_ir);
    let after_bufferization = bufferize_module(ctx, tmm, parsed_op);
    let llvm_ctx = LLVMContext::default();
    let llvm_ir = lower_to_llvm_ir(ctx, parsed_op, module_op, &llvm_ctx);
    (llvm_ctx, llvm_ir, after_bufferization)
}

/// Calls [compile] and returns the JIT object for the LLVM module.
/// The bufferized pliron IR is also returned as-is.
fn compile_and_jit<TMM: TensorMemoryManager>(
    ctx: &mut Context,
    tmm: &mut TMM,
    input_ir: &str,
) -> (SimpleJIT, String) {
    let (llvm_ctx, llvm_ir, after_bufferization) = compile(ctx, tmm, input_ir);
    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");
    (jit, after_bufferization)
}

/// The same as [compile_and_jit], but the runtime symbols of `tmm` are also
/// registered with the JIT. The bufferized pliron IR is also returned as-is.
fn compile_and_jit_with_runtime<TMM: TensorMemoryManager>(
    ctx: &mut Context,
    tmm: &mut TMM,
    input_ir: &str,
) -> (LLVMLLJIT, String) {
    let (parsed_op, module_op) = parse_module(ctx, input_ir);
    let after_bufferization = bufferize_module(ctx, tmm, parsed_op);
    let llvm_ctx = LLVMContext::default();
    let llvm_ir = lower_to_llvm_ir(ctx, parsed_op, module_op, &llvm_ctx);

    initialize_native().expect("Failed to initialize native target for LLVM execution");
    let jit = LLVMLLJIT::new_with_default_builder().expect("Failed to create LLJIT");
    tmm.register_runtime_symbols(&jit)
        .expect("Failed to register runtime symbols");
    jit.add_module(llvm_ctx, llvm_ir)
        .expect("Failed to add module to JIT");
    (jit, after_bufferization)
}

/// Look up `name` in `jit` and interpret it as a function of type `F`.
///
/// # Safety
/// `F` must be the type of the compiled function.
unsafe fn lookup_lljit_fn<F: Copy>(jit: &LLVMLLJIT, name: &str) -> F {
    const { assert!(size_of::<F>() == size_of::<u64>()) };
    let symbol_addr = jit.lookup_symbol(name).expect("Failed to lookup symbol");
    assert!(symbol_addr != 0);
    unsafe { std::mem::transmute_copy::<u64, F>(&symbol_addr) }
}

/// Every tensor operation must print in a form that parses back.
#[test]
fn test_tensor_ops_round_trip() {
    assert_module_round_trips(include_str!(
        "resources/test_tensor_ops_round_trip.input.plir"
    ));
}

#[test]
fn test_broadcast_splat_and_elementwise_cast_from_rust() {
    let ctx = &mut Context::new();
    let input_ir = include_str!("resources/test_broadcast_splat_cast.input.plir");
    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);

    expect_file!["resources/test_broadcast_splat_cast.expect.plir"].assert_eq(&after_bufferization);

    let input_data = [1.25f64, 2.5, 3.75, 4.0];
    let input = input_tensor(&[1, 1, 1, 4], &input_data);
    let mut output = output_tensor::<f32>(&[1, 2, 3, 4]).build_ir_descriptor();
    let function = unsafe {
        lookup_fn::<extern "C" fn(*const u8, f32, *mut u8) -> ()>(&jit, "test_broadcast_splat_cast")
    };
    function(
        input.build_ir_descriptor().as_ptr(),
        2.0,
        output.as_mut_ptr(),
    );

    assert_eq!(
        unsafe { output_data::<f32>(&output, 4) },
        [
            3.25, 4.5, 5.75, 6.0, 3.25, 4.5, 5.75, 6.0, 3.25, 4.5, 5.75, 6.0, 3.25, 4.5, 5.75, 6.0,
            3.25, 4.5, 5.75, 6.0, 3.25, 4.5, 5.75, 6.0
        ]
    );

    // A cast with a dynamic dimension must allocate its result with the input's size.
    let dynamic_data = [1.5f64, 2.5, 3.5, 4.5, 5.5, 6.5];
    let dynamic_input = input_tensor(&[3, 2], &dynamic_data);
    let mut dynamic_output = output_tensor::<f32>(&[3, 2]).build_ir_descriptor();
    let dynamic_cast =
        unsafe { lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_dynamic_cast") };
    dynamic_cast(
        dynamic_input.build_ir_descriptor().as_ptr(),
        dynamic_output.as_mut_ptr(),
    );
    assert_eq!(
        unsafe { output_data::<f32>(&dynamic_output, 2) },
        [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    );
}

/// `tensor.generate`, `tensor.extract` and the elementwise binary ops.
#[test]
fn test_elementwise_ops_from_rust() {
    let ctx = &mut Context::new();

    let input_ir = include_str!("resources/test_elementwise_ops_from_rust.input.plir");

    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);

    expect_file!["resources/test_elementwise_ops_from_rust.expect.plir"]
        .assert_eq(&after_bufferization);

    let generate_add = unsafe { lookup_fn::<fn(i64, i64) -> i64>(&jit, "test_generate_add") };
    for i in 0..16 {
        for j in 0..16 {
            assert_eq!(generate_add(i, j), (i + j) * 2);
        }
    }

    let int_lhs_data = [1u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let int_rhs_data = [16u64, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
    let int_lhs = input_tensor(&[4, 4], &int_lhs_data);
    let int_rhs = input_tensor(&[4, 4], &int_rhs_data);
    let mut int_res_ir_descr = output_tensor::<u64>(&[4, 4]).build_ir_descriptor();

    let add_int = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(&jit, "test_tensor_add_int")
    };
    add_int(
        int_lhs.build_ir_descriptor().as_ptr(),
        int_rhs.build_ir_descriptor().as_ptr(),
        int_res_ir_descr.as_mut_ptr(),
    );
    assert_eq!(
        unsafe { output_data::<u64>(&int_res_ir_descr, 2) },
        [17; 16]
    );

    let lhs_data = [
        1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ];
    let rhs_data = [
        16.0f64, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
    ];
    // The elementwise ops always allocate a new buffer for their result, so
    // `lhs` and `rhs` stay unchanged and both functions below can use them.
    let lhs = input_tensor(&[4, 4], &lhs_data);
    let rhs = input_tensor(&[4, 4], &rhs_data);

    let add_float = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_tensor_add_float",
        )
    };
    let mut add_res_ir_descr = output_tensor::<f64>(&[4, 4]).build_ir_descriptor();
    add_float(
        lhs.build_ir_descriptor().as_ptr(),
        rhs.build_ir_descriptor().as_ptr(),
        add_res_ir_descr.as_mut_ptr(),
    );
    assert_eq!(
        unsafe { output_data::<f64>(&add_res_ir_descr, 2) },
        [17.0; 16]
    );

    let all_binops = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_tensor_all_binops_float",
        )
    };
    let mut binops_res_ir_descr = output_tensor::<f64>(&[4, 4]).build_ir_descriptor();
    all_binops(
        lhs.build_ir_descriptor().as_ptr(),
        rhs.build_ir_descriptor().as_ptr(),
        binops_res_ir_descr.as_mut_ptr(),
    );
    let binops_res = unsafe { output_data::<f64>(&binops_res_ir_descr, 2) };
    for ((&a, &b), &c) in lhs_data.iter().zip(rhs_data.iter()).zip(binops_res.iter()) {
        let expected = ((a + b) * b) / a;
        assert!((c - expected).abs() < 1e-12);
    }

    let args = Operands::Arguments;
    // A NaN in either operand must give NaN, and -0.0 must be less than +0.0.
    check_binary_case(&jit, "test_tensor_max_min_f32", args, &max_min_f32());
    // bf16 must follow the same NaN and signed-zero rules as f32.
    let bf16_case = max_min_f32().map(Bf16::from_f32);
    check_binary_case(&jit, "test_tensor_max_min_bf16", args, &bf16_case);
    // Signless integers must use a signed comparison.
    check_binary_case(&jit, "test_tensor_max_min_i32", args, &max_min_i32());
    // Unsigned integers must use an unsigned comparison, so 2^31 and more are large values.
    check_binary_case(&jit, "test_tensor_max_min_ui32", args, &max_min_ui32());
    // The results must follow IEEE 754 for NaN, infinity and the sign of zero,
    // and must be rounded to f32.
    check_binary_case(&jit, "test_tensor_arith_f32", args, &arith_f32());
    // The results must wrap, and the division must be signed and round toward zero.
    check_binary_case(&jit, "test_tensor_arith_i32", args, &arith_i32());
    // The results must wrap, and the division must be unsigned.
    check_binary_case(&jit, "test_tensor_arith_ui32", args, &arith_ui32());
}

/// `tensor.matmul`, with static and with dynamic operand shapes, and
/// `tensor.batch_matmul`.
#[test]
fn test_matmul_from_rust() {
    let ctx = &mut Context::new();

    let input_ir = include_str!("resources/test_matmul_from_rust.input.plir");

    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);

    expect_file!["resources/test_matmul_from_rust.expect.plir"].assert_eq(&after_bufferization);

    let lhs_data = [1u64; 16];
    let rhs_data = [1u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let lhs = input_tensor(&[4, 4], &lhs_data);
    let rhs = input_tensor(&[4, 4], &rhs_data);

    // The first three matmul functions differ only in how static their operand shapes are.
    // The last one must also lower with unsigned elements.
    for name in [
        "test_matmul_all_static",
        "test_matmul_inner_dynamic",
        "test_matmul_all_dynamic",
        "test_matmul_unsigned",
    ] {
        let f = unsafe {
            lookup_fn::<extern "C" fn(*const u8, *const u8, *const u8, *mut u8) -> ()>(&jit, name)
        };

        // The accumulator may be written in place, so it is fresh for every call.
        let accum_data = [1u64; 16];
        let accum = input_tensor(&[4, 4], &accum_data);
        let mut res_ir_descr = output_tensor::<u64>(&[4, 4]).build_ir_descriptor();

        f(
            lhs.build_ir_descriptor().as_ptr(),
            rhs.build_ir_descriptor().as_ptr(),
            accum.build_ir_descriptor().as_ptr(),
            res_ir_descr.as_mut_ptr(),
        );

        assert_eq!(
            unsafe { output_data::<u64>(&res_ir_descr, 2) },
            [
                29u64, 33, 37, 41, 29, 33, 37, 41, 29, 33, 37, 41, 29, 33, 37, 41
            ],
            "{name} computed the wrong result"
        );
    }

    // Batch 0 lhs: [[1,2,3],[4,5,6]], rhs: [[1,2],[3,4],[5,6]]
    // result: [[22,28],[49,64]]
    // Batch 1 lhs: [[7,8,9],[10,11,12]], rhs: [[7,8],[9,10],[11,12]]
    // result: [[220,244],[301,334]]
    let batch_data = [1u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let batch_lhs = input_tensor(&[2, 2, 3], &batch_data);
    let batch_rhs = input_tensor(&[2, 3, 2], &batch_data);
    let batch_accum_data = [1u64, 1, 1, 1, 2, 2, 2, 2];
    let batch_accum = input_tensor(&[2, 2, 2], &batch_accum_data);
    let mut batch_res_ir_descr = output_tensor::<u64>(&[2, 2, 2]).build_ir_descriptor();

    let batch_matmul = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_batch_matmul",
        )
    };
    batch_matmul(
        batch_lhs.build_ir_descriptor().as_ptr(),
        batch_rhs.build_ir_descriptor().as_ptr(),
        batch_accum.build_ir_descriptor().as_ptr(),
        batch_res_ir_descr.as_mut_ptr(),
    );

    assert_eq!(
        unsafe { output_data::<u64>(&batch_res_ir_descr, 3) },
        [23u64, 29, 50, 65, 222, 246, 303, 336]
    );
}

/// [TrackedTMM] must account for every tensor that the IR allocates.
#[test]
fn test_tracked_tmm_from_rust() {
    let ctx = &mut Context::new();

    let input_ir = include_str!("resources/test_tracked_tmm_from_rust.input.plir");

    let mut tmm = TrackedTMM::new();
    let tmm_address = format!("{:p}", &tmm);
    let (jit, after_bufferization) = compile_and_jit_with_runtime(ctx, &mut tmm, input_ir);

    // Replace the actual address (to work around ASLR) with a deterministic string.
    expect_file!["resources/test_tracked_tmm_from_rust.expect.plir"]
        .assert_eq(&after_bufferization.replace(&tmm_address, "<tracked-tmm>"));

    // No tensor is allocated by the IR yet.
    assert_eq!(tmm.tracked_allocations().len(), 0);

    let add_lhs_data = [1u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let add_rhs_data = [16u64, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
    let add_lhs = input_tensor(&[4, 4], &add_lhs_data);
    let add_rhs = input_tensor(&[4, 4], &add_rhs_data);
    let mut add_res_ir_descr = output_tensor::<u64>(&[4, 4]).build_ir_descriptor();

    let add = unsafe {
        lookup_lljit_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_tensor_add_tracked",
        )
    };
    add(
        add_lhs.build_ir_descriptor().as_ptr(),
        add_rhs.build_ir_descriptor().as_ptr(),
        add_res_ir_descr.as_mut_ptr(),
    );

    // We have one tensor allocated for the result.
    assert_eq!(tmm.tracked_allocations().len(), 1);
    assert_eq!(
        unsafe { output_data::<u64>(&add_res_ir_descr, 2) },
        [17; 16]
    );

    let lhs_data = [1i64, 2, 3, 4, 5, 6, 7, 8, 2, 1, 0, 3, 4, 2, 1, 5];
    let rhs_data = [2i64, 1, 0, 1, 3, 2, 1, 0, 4, 1, 2, 3, 1, 0, 2, 1];
    let accum_data = [0i64; 16];
    let lhs = input_tensor(&[4, 4], &lhs_data);
    let rhs = input_tensor(&[4, 4], &rhs_data);
    let accum = input_tensor(&[4, 4], &accum_data);
    let mut res_ir_descr = output_tensor::<i64>(&[4, 4]).build_ir_descriptor();

    let complex = unsafe {
        lookup_lljit_fn::<extern "C" fn(*const u8, *const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_tensor_complex_tracked",
        )
    };
    complex(
        lhs.build_ir_descriptor().as_ptr(),
        rhs.build_ir_descriptor().as_ptr(),
        accum.build_ir_descriptor().as_ptr(),
        res_ir_descr.as_mut_ptr(),
    );

    assert!(
        tmm.tracked_allocations().len() >= 4,
        "expected tracked allocations for intermediates and final result"
    );

    let mut expected = [0i64; 16];
    for i in 0..4 {
        for j in 0..4 {
            let mut mat = 0i64;
            for k in 0..4 {
                mat += lhs_data[i * 4 + k] * rhs_data[k * 4 + j];
            }
            let sum = mat + lhs_data[i * 4 + j];
            let diff = sum - rhs_data[i * 4 + j];
            expected[i * 4 + j] = diff * lhs_data[i * 4 + j];
        }
    }
    assert_eq!(unsafe { output_data::<i64>(&res_ir_descr, 2) }, expected);

    // Two tensor.adds (in sequence) with a dynamic dimension must each make one tracked
    // allocation, and give the correct values.
    let num_allocations = tmm.tracked_allocations().len();
    let mut dynamic_res_ir_descr = output_tensor::<i64>(&[4, 4]).build_ir_descriptor();
    let add_dynamic = unsafe {
        lookup_lljit_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_tensor_add_dynamic_tracked",
        )
    };
    add_dynamic(
        lhs.build_ir_descriptor().as_ptr(),
        rhs.build_ir_descriptor().as_ptr(),
        dynamic_res_ir_descr.as_mut_ptr(),
    );
    assert_eq!(tmm.tracked_allocations().len(), num_allocations + 2);
    let expected: Vec<i64> = lhs_data
        .iter()
        .zip(&rhs_data)
        .map(|(l, r)| 2 * l + r)
        .collect();
    assert_eq!(
        unsafe { output_data::<i64>(&dynamic_res_ir_descr, 2) },
        expected
    );

    // tensor.conv must give the correct values, and deallocate its temporary buffers:
    // the gathered input elements and the identity copy of the sliced filter.
    let num_allocations = tmm.tracked_allocations().len();
    // The convolution writes the accumulator in place, so it must be in writable memory.
    let accum_data = vec![10i64, 20];
    let mut conv_res_ir_descr = output_tensor::<i64>(&[1, 1, 2]).build_ir_descriptor();
    let conv = unsafe {
        lookup_lljit_fn::<extern "C" fn(*const u8, *const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_conv_tracked",
        )
    };
    conv(
        input_tensor(&[1, 1, 3], &[1i64, 2, 3])
            .build_ir_descriptor()
            .as_ptr(),
        input_tensor(&[1, 1, 3], &[9i64, 4, 5])
            .build_ir_descriptor()
            .as_ptr(),
        input_tensor(&[1, 1, 2], &accum_data)
            .build_ir_descriptor()
            .as_ptr(),
        conv_res_ir_descr.as_mut_ptr(),
    );
    assert_eq!(tmm.tracked_allocations().len(), num_allocations);
    assert_eq!(
        unsafe { output_data::<i64>(&conv_res_ir_descr, 3) },
        // [10 + (1·4 + 2·5), 20 + (2·4 + 3·5)]
        [24, 43]
    );

    tmm.free_all();
    assert_eq!(tmm.tracked_allocations().len(), 0);
}

#[test]
fn test_successor_operand_aliasing_needs_copy() {
    let ctx = &mut Context::new();

    let input_ir = include_str!("resources/test_successor_operand_aliasing_needs_copy.input.plir");

    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);

    expect_file!["resources/test_successor_operand_aliasing_needs_copy.expect.plir"]
        .assert_eq(&after_bufferization);

    // Expected with correct bufferization:
    //   z is original x = [1, 2, 3, 4]
    //   y is x with index 0 updated to 10 => [10, 2, 3, 4]
    //   sum[0] = 1 + 10 = 11
    for name in ["test_aliasing_br", "test_aliasing_cond_br"] {
        let f = unsafe { lookup_fn::<fn(bool) -> i64>(&jit, name) };
        assert_eq!(f(false), 11, "{name} computed the wrong result");
    }
}

/// `tensor.extract_slice` lowered to `memref.subview`
#[test]
fn test_extract_slice() {
    let ctx = &mut Context::new();

    let input_ir = include_str!("resources/test_extract_slice.input.plir");

    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);

    // extract_slice only reads its source, so no slice needs a private buffer.
    expect_file!["resources/test_extract_slice.expect.plir"].assert_eq(&after_bufferization);

    let src_data: Vec<u64> = (0..200_u64).collect();
    let src = input_tensor(&[10, 20], &src_data);

    let extract_slice =
        unsafe { lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_extract_slice") };
    let mut out_ir_descr = output_tensor::<u64>(&[5, 10]).build_ir_descriptor();
    extract_slice(
        src.build_ir_descriptor().as_ptr(),
        out_ir_descr.as_mut_ptr(),
    );

    let mut expected = Vec::with_capacity(5 * 10);
    for i in 0..5_u64 {
        for j in 0..10_u64 {
            // src[i][2 + 2*j] for offsets [0, 2], sizes [5, 10], strides [1, 2].
            expected.push(i * 20 + 2 + 2 * j);
        }
    }
    assert_eq!(unsafe { output_data::<u64>(&out_ir_descr, 2) }, expected);

    let sequential = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_extract_slice_sequential")
    };
    let mut out_ir_descr = output_tensor::<u64>(&[3, 4]).build_ir_descriptor();
    sequential(
        src.build_ir_descriptor().as_ptr(),
        out_ir_descr.as_mut_ptr(),
    );

    let mut expected = Vec::with_capacity(3 * 4);
    for i in 0..3_u64 {
        for j in 0..4_u64 {
            // first[i1, j1] = src[1 + i1, 2 + 2*j1]
            // second[i, j] = first[1 + 2*i, 1 + 2*j] = src[2 + 2*i, 4 + 4*j]
            expected.push((2 + 2 * i) * 20 + (4 + 4 * j));
        }
    }
    assert_eq!(unsafe { output_data::<u64>(&out_ir_descr, 2) }, expected);

    let live_source = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *mut u8, *mut u8) -> ()>(
            &jit,
            "test_extract_slice_live_source",
        )
    };
    let mut out_first_ir_descr = output_tensor::<u64>(&[5, 10]).build_ir_descriptor();
    let mut out_second_ir_descr = output_tensor::<u64>(&[5, 10]).build_ir_descriptor();
    live_source(
        src.build_ir_descriptor().as_ptr(),
        out_first_ir_descr.as_mut_ptr(),
        out_second_ir_descr.as_mut_ptr(),
    );

    let mut expected_first = Vec::with_capacity(5 * 10);
    let mut expected_second = Vec::with_capacity(5 * 10);
    for i in 0..5_u64 {
        for j in 0..10_u64 {
            expected_first.push(i * 20 + j);
            expected_second.push((5 + i) * 20 + (10 + j));
        }
    }
    assert_eq!(
        unsafe { output_data::<u64>(&out_first_ir_descr, 2) },
        expected_first
    );
    assert_eq!(
        unsafe { output_data::<u64>(&out_second_ir_descr, 2) },
        expected_second
    );
}

#[test]
fn test_insert_slice() {
    let ctx = &mut Context::new();

    let input_ir = include_str!("resources/test_insert_slice.input.plir");

    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);

    // `tensor.insert_slice` must write in place only when its destination buffer isn't seen later.
    // A buffer must be allocated only where no existing buffer can be reused.
    expect_file!["resources/test_insert_slice.expect.plir"].assert_eq(&after_bufferization);

    let src_data: Vec<u64> = (100..150_u64).collect();
    let dst_data: Vec<u64> = (0..200_u64).collect();
    let src = input_tensor(&[5, 10], &src_data);
    let dst = input_tensor(&[10, 20], &dst_data);

    // The destination, with the source inserted and all other elements unchanged.
    let mut expected_updated = dst_data.clone();
    for i in 0..5_usize {
        for j in 0..10_usize {
            expected_updated[i * 20 + (2 + 2 * j)] = src_data[i * 10 + j];
        }
    }

    let insert_slice = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(&jit, "test_insert_slice")
    };
    let mut out_ir_descr = output_tensor::<u64>(&[10, 20]).build_ir_descriptor();
    insert_slice(
        src.build_ir_descriptor().as_ptr(),
        dst.build_ir_descriptor().as_ptr(),
        out_ir_descr.as_mut_ptr(),
    );
    assert_eq!(
        unsafe { output_data::<u64>(&out_ir_descr, 2) },
        expected_updated
    );

    // The in-place write above may have updated dst_data.
    let dst_data: Vec<u64> = (0..200_u64).collect();
    let dst = input_tensor(&[10, 20], &dst_data);

    let dest_live_after = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8, *mut u8) -> ()>(
            &jit,
            "test_insert_slice_dest_live_after",
        )
    };
    let mut out_updated_ir_descr = output_tensor::<u64>(&[10, 20]).build_ir_descriptor();
    let mut out_dst_ir_descr = output_tensor::<u64>(&[10, 20]).build_ir_descriptor();
    dest_live_after(
        src.build_ir_descriptor().as_ptr(),
        dst.build_ir_descriptor().as_ptr(),
        out_updated_ir_descr.as_mut_ptr(),
        out_dst_ir_descr.as_mut_ptr(),
    );

    assert_eq!(
        unsafe { output_data::<u64>(&out_updated_ir_descr, 2) },
        expected_updated,
        "updated tensor does not reflect the inserted slice"
    );
    assert_eq!(
        unsafe { output_data::<u64>(&out_dst_ir_descr, 2) },
        dst_data,
        "dst was mutated in place even though it was still live after the insert"
    );

    let t_data: Vec<u64> = (0..16_u64).collect();
    let small_data: Vec<u64> = vec![900, 901, 902, 903];
    let t = input_tensor(&[4, 4], &t_data);
    let small = input_tensor(&[2, 2], &small_data);

    let write_through_slice = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8, *mut u8) -> ()>(
            &jit,
            "test_write_through_slice_of_live_tensor",
        )
    };
    let mut out_u_ir_descr = output_tensor::<u64>(&[2, 2]).build_ir_descriptor();
    let mut out_t_ir_descr = output_tensor::<u64>(&[4, 4]).build_ir_descriptor();
    write_through_slice(
        t.build_ir_descriptor().as_ptr(),
        small.build_ir_descriptor().as_ptr(),
        out_u_ir_descr.as_mut_ptr(),
        out_t_ir_descr.as_mut_ptr(),
    );

    assert_eq!(
        unsafe { output_data::<u64>(&out_u_ir_descr, 2) },
        small_data,
        "the inserted slice is wrong"
    );
    assert_eq!(
        unsafe { output_data::<u64>(&out_t_ir_descr, 2) },
        t_data,
        "`t` was clobbered by a write through its slice"
    );

    // The loop body writes the loop-carried `acc` in place and then reads `dst`, the init of `acc`.
    // The write must not change `dst`.
    let loop_init_read_in_body = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_insert_slice_loop_init_read_in_body",
        )
    };
    let mut out_sum_ir_descr = output_tensor::<u64>(&[10, 20]).build_ir_descriptor();
    loop_init_read_in_body(
        src.build_ir_descriptor().as_ptr(),
        dst.build_ir_descriptor().as_ptr(),
        out_sum_ir_descr.as_mut_ptr(),
    );
    let expected_sum: Vec<u64> = expected_updated
        .iter()
        .zip(&dst_data)
        .map(|(updated, dst)| updated + dst)
        .collect();
    assert_eq!(
        unsafe { output_data::<u64>(&out_sum_ir_descr, 2) },
        expected_sum,
        "`dst` was clobbered by an in-place write to the loop-carried value"
    );

    // Both inserts must write into the one buffer of `tensor.empty`,
    // and together must fill it with the stacked rows of the sources.
    let insert_slices_into_empty = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_insert_slices_into_empty",
        )
    };
    for (top_rows, bottom_rows) in [(1, 3), (2, 1)] {
        let stacked_data: Vec<u64> = (0..2 * (top_rows + bottom_rows) as u64).collect();
        let (top_data, bottom_data) = stacked_data.split_at(2 * top_rows);
        let top = input_tensor(&[top_rows, 2], top_data);
        let bottom = input_tensor(&[bottom_rows, 2], bottom_data);
        let mut out_ir_descr =
            output_tensor::<u64>(&[top_rows + bottom_rows, 2]).build_ir_descriptor();
        insert_slices_into_empty(
            top.build_ir_descriptor().as_ptr(),
            bottom.build_ir_descriptor().as_ptr(),
            out_ir_descr.as_mut_ptr(),
        );
        assert_eq!(
            unsafe { output_data::<u64>(&out_ir_descr, 2) },
            stacked_data,
            "stacking {top_rows} and {bottom_rows} rows into an empty tensor"
        );
    }
}

#[test]
fn test_tensor_reshape_from_rust() {
    let ctx = &mut Context::new();

    let input_ir = include_str!("resources/test_tensor_reshape_from_rust.input.plir");

    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);
    expect_file!["resources/test_tensor_reshape_from_rust.expect.plir"]
        .assert_eq(&after_bufferization);

    let input_data = [1u64, 2, 3, 4, 5, 6];
    let input = input_tensor(&[2, 3], &input_data);
    let f = unsafe {
        lookup_fn::<extern "C" fn(*const u8, i64, i64) -> i64>(&jit, "test_tensor_reshape_extract")
    };

    // 2x3 row-major [1,2,3,4,5,6] reshaped to 3x2 is:
    // [[1,2], [3,4], [5,6]]
    assert_eq!(f(input.build_ir_descriptor().as_ptr(), 0, 0), 1);
    assert_eq!(f(input.build_ir_descriptor().as_ptr(), 1, 0), 3);
    assert_eq!(f(input.build_ir_descriptor().as_ptr(), 2, 1), 6);
}

/// Tiled matmul, in control-flow form and with `cf.for`.
///
/// 4x4 matrices, 2x2 tiles. An outer loop over row tiles of C and an inner loop
/// over column tiles, with the accumulator threaded through both loops as a
/// loop-carried value.
#[test]
fn test_tiled_matmul() {
    let ctx = &mut Context::new();

    let input_ir = include_str!("resources/test_tiled_matmul.input.plir");

    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);

    // Both forms bufferize the same way: `a` and `b` are only read, so their tiles
    // are plain subviews (no copies) even though both stay live across every
    // iteration. The accumulator tile of matmul gets its own buffer.
    expect_file!["resources/test_tiled_matmul.expect.plir"].assert_eq(&after_bufferization);

    let a_data: Vec<u64> = (1..=16_u64).collect();
    let b_data: Vec<u64> = (17..=32_u64).collect();
    let a = input_tensor(&[4, 4], &a_data);
    let b = input_tensor(&[4, 4], &b_data);

    // tensor.matmul accumulates, so the tiled nest computes C + A*B.
    let c_data: Vec<u64> = (0..16_u64).map(|x| x * 100).collect();
    let mut expected = c_data.clone();
    for i in 0..4_usize {
        for j in 0..4_usize {
            for k in 0..4_usize {
                expected[i * 4 + j] += a_data[i * 4 + k] * b_data[k * 4 + j];
            }
        }
    }

    for name in ["test_tiled_matmul_cf", "test_tiled_matmul_scf"] {
        let f = unsafe {
            lookup_fn::<extern "C" fn(*const u8, *const u8, *const u8, *mut u8) -> ()>(&jit, name)
        };

        // `c` is the loop-carried accumulator and is written in place.
        let c_data: Vec<u64> = (0..16_u64).map(|x| x * 100).collect();
        let c = input_tensor(&[4, 4], &c_data);
        let mut out_ir_descr = output_tensor::<u64>(&[4, 4]).build_ir_descriptor();

        f(
            a.build_ir_descriptor().as_ptr(),
            b.build_ir_descriptor().as_ptr(),
            c.build_ir_descriptor().as_ptr(),
            out_ir_descr.as_mut_ptr(),
        );

        assert_eq!(
            unsafe { output_data::<u64>(&out_ir_descr, 2) },
            expected,
            "{name} produced wrong values"
        );
    }
}

#[test]
fn test_constant_from_rust() {
    let ctx = &mut Context::new();

    let input_ir = include_str!("resources/test_constant_from_rust.input.plir");

    let (llvm_ctx, llvm_ir, after_bufferization) = compile(ctx, &mut MallocFreeTMM, input_ir);

    // - Each non-splat constant gets its own `memref.global`
    // - The accumulator of the matmul is written in place
    // - The constant's buffer is read-only, so its bufferization is not in-place.
    // - Each splat constant gets a new writable buffer filled with its element.
    expect_file!["resources/test_constant_from_rust.expect.plir"].assert_eq(&after_bufferization);

    expect_file!["resources/test_constant_from_rust.expect.ll"].assert_eq(&llvm_ir.to_string());

    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");

    let extract =
        unsafe { lookup_fn::<extern "C" fn(i64, i64) -> f64>(&jit, "test_constant_extract") };
    for i in 0..2i64 {
        for j in 0..3i64 {
            assert_eq!(extract(i, j), (i * 3 + j + 1) as f64);
        }
    }

    let add =
        unsafe { lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_constant_add") };
    let arg_data = [10.0f64, 20.0, 30.0, 40.0, 50.0, 60.0];
    let arg = input_tensor(&[2, 3], &arg_data);
    let mut add_res_ir_descr = output_tensor::<f64>(&[2, 3]).build_ir_descriptor();
    add(
        arg.build_ir_descriptor().as_ptr(),
        add_res_ir_descr.as_mut_ptr(),
    );
    assert_eq!(
        unsafe { output_data::<f64>(&add_res_ir_descr, 2) },
        [11.0, 22.0, 33.0, 44.0, 55.0, 66.0]
    );

    // The matmul writes to its accumulator, which is a constant here. It must write to
    // a copy (inserted by the bufferizer), and thus two calls must give the same result.
    let accumulate = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_constant_accumulator",
        )
    };
    let lhs_data = [1i64, 2, 3, 4];
    let rhs_data = [5i64, 6, 7, 8];
    let lhs = input_tensor(&[2, 2], &lhs_data);
    let rhs = input_tensor(&[2, 2], &rhs_data);
    // [[1,2],[3,4]] * [[5,6],[7,8]] = [[19,22],[43,50]], plus [[10,20],[30,40]].
    for call in 0..2 {
        let mut res_ir_descr = output_tensor::<i64>(&[2, 2]).build_ir_descriptor();
        accumulate(
            lhs.build_ir_descriptor().as_ptr(),
            rhs.build_ir_descriptor().as_ptr(),
            res_ir_descr.as_mut_ptr(),
        );
        assert_eq!(
            unsafe { output_data::<i64>(&res_ir_descr, 2) },
            [29i64, 42, 73, 90],
            "call {call} of test_constant_accumulator wrote to the constant"
        );
    }

    // The reduction writes to its splat accumulator, so each call must start from a
    // new buffer of zeros, and repeated calls must give the same result.
    let splat =
        unsafe { lookup_fn::<extern "C" fn(*mut u8, *mut u8) -> ()>(&jit, "test_constant_splat") };
    for call in 0..2 {
        let mut splat_res_ir_descr = output_tensor::<f64>(&[4, 4]).build_ir_descriptor();
        let mut sums_ir_descr = output_tensor::<f64>(&[4, 1]).build_ir_descriptor();
        splat(splat_res_ir_descr.as_mut_ptr(), sums_ir_descr.as_mut_ptr());
        assert_eq!(
            unsafe { output_data::<f64>(&splat_res_ir_descr, 2) },
            [1.0f64; 16]
        );
        assert_eq!(
            unsafe { output_data::<f64>(&sums_ir_descr, 2) },
            [4.0f64; 4],
            "call {call} of test_constant_splat reused the accumulator of an earlier call"
        );
    }
}

/// Layout inference, cast insertion, and the copy before `tensor.reshape`.
#[test]
fn test_reshape_layouts() {
    let input = include_str!("resources/test_reshape_layouts.input.plir");
    let ctx = &mut Context::new();
    let (jit, ir) = compile_and_jit(ctx, &mut MallocFreeTMM, input);
    assert_module_round_trips(input);
    assert_module_round_trips(&ir);
    expect_file!["resources/test_reshape_layouts.expect.plir"].assert_eq(&ir);
    let values: Vec<i64> = (0..12).collect();
    let descriptor = input_tensor(&[3, 4], &values).build_ir_descriptor();
    // A control value, and the four elements of the reshaped tensor.
    type Case = (i64, [i64; 4]);
    let cases: [(&str, &[Case]); 8] = [
        // A non-contiguous slice must be copied to an identity buffer before reshape.
        ("reshape_slice", &[(0, [1, 2, 5, 6])]),
        // The identity copy must read a dynamic slice dimension with memref.dim.
        ("reshape_dynamic_slice", &[(2, [1, 2, 5, 6])]),
        // A slice merged with an identity buffer must keep the common stride, both edges
        // must be cast, and reshape must copy the merged value.
        ("reshape_branch", &[(1, [1, 2, 5, 6]), (0, [99; 4])]),
        ("reshape_if", &[(1, [1, 2, 5, 6]), (0, [99; 4])]),
        // Two identity branch inputs must merge to identity, with no cast and no reshape copy.
        ("reshape_identity_branch", &[(1, [7; 4]), (0, [99; 4])]),
        // A value passed to two successors must be cast only in the slot whose type differs.
        (
            "reshape_two_targets",
            &[(0, [0, 1, 4, 5]), (1, [1, 2, 5, 6]), (2, [1, 2, 5, 6])],
        ),
        // Two different static offsets must merge to a dynamic offset, with a cast on each edge.
        (
            "reshape_two_static_targets",
            &[(0, [0, 1, 4, 5]), (1, [1, 2, 5, 6]), (2, [1, 2, 5, 6])],
        ),
        // The loop init and yield must be cast to the inferred loop-carried layout.
        (
            "reshape_loop",
            &[(0, [99; 4]), (1, [1, 2, 5, 6]), (2, [1, 2, 5, 6])],
        ),
    ];
    for (name, cases) in cases {
        let f = unsafe { lookup_fn::<extern "C" fn(*const u8, i64, i64) -> i64>(&jit, name) };
        for (control, expected) in cases {
            for (position, expected) in expected.iter().enumerate() {
                assert_eq!(
                    f(descriptor.as_ptr(), *control, position as i64),
                    *expected,
                    "{name}: control {control}, position {position}"
                );
            }
        }
    }
}

/// `tensor.transpose` must lower to a `memref.transpose` view of its source.
#[test]
fn test_transpose() {
    let input = include_str!("resources/test_transpose.input.plir");
    let ctx = &mut Context::new();
    let (jit, ir) = compile_and_jit(ctx, &mut MallocFreeTMM, input);
    assert_module_round_trips(&ir);
    expect_file!["resources/test_transpose.expect.plir"].assert_eq(&ir);

    let src_2x3: Vec<i64> = (0..6).collect();
    // The transpose of [[0, 1, 2], [3, 4, 5]].
    let transposed_2x3 = vec![0, 3, 1, 4, 2, 5];
    type UnaryFn = extern "C" fn(*const u8, *mut u8);

    // A transposed view must read the source elements in permuted order.
    // The view of a dynamic source must get its sizes from the source descriptor.
    for name in ["test_transpose_2d", "test_transpose_dynamic"] {
        let f = unsafe { lookup_fn::<UnaryFn>(&jit, name) };
        let mut out = output_tensor::<i64>(&[3, 2]).build_ir_descriptor();
        f(
            input_tensor(&[2, 3], &src_2x3)
                .build_ir_descriptor()
                .as_ptr(),
            out.as_mut_ptr(),
        );
        assert_eq!(
            unsafe { output_data::<i64>(&out, 2) },
            transposed_2x3,
            "{name}"
        );
    }

    // Result element [i, j, k] of permutation [2, 0, 1] must be source element [j, k, i].
    let src_2x3x4: Vec<i64> = (0..24).collect();
    let src = input_tensor(&[2, 3, 4], &src_2x3x4).build_ir_descriptor();
    let extract = unsafe {
        lookup_fn::<extern "C" fn(*const u8, i64, i64, i64) -> i64>(
            &jit,
            "test_transpose_3d_extract",
        )
    };
    for i in 0..4 {
        for j in 0..2 {
            for k in 0..3 {
                assert_eq!(
                    extract(src.as_ptr(), i, j, k),
                    j * 12 + k * 4 + i,
                    "transposed[{i}, {j}, {k}]"
                );
            }
        }
    }

    // An elementwise op must read its transposed operand through the view strides.
    let src_3x3: Vec<i64> = (0..9).collect();
    let add = unsafe { lookup_fn::<UnaryFn>(&jit, "test_transpose_add") };
    let mut out = output_tensor::<i64>(&[3, 3]).build_ir_descriptor();
    add(
        input_tensor(&[3, 3], &src_3x3)
            .build_ir_descriptor()
            .as_ptr(),
        out.as_mut_ptr(),
    );
    let expected: Vec<i64> = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i * 3 + j) + (j * 3 + i)))
        .collect();
    assert_eq!(unsafe { output_data::<i64>(&out, 2) }, expected);

    // Two inverse transposes must give an identity view that reshapes with no copy.
    // A reshape of one transpose must copy the transposed elements to an identity buffer.
    let cases = [
        ("test_transpose_twice_reshape", &src_2x3),
        ("test_transpose_reshape", &transposed_2x3),
    ];
    for (name, expected) in cases {
        let f = unsafe { lookup_fn::<UnaryFn>(&jit, name) };
        let mut out = output_tensor::<i64>(&[6]).build_ir_descriptor();
        f(
            input_tensor(&[2, 3], &src_2x3)
                .build_ir_descriptor()
                .as_ptr(),
            out.as_mut_ptr(),
        );
        assert_eq!(unsafe { output_data::<i64>(&out, 1) }, *expected, "{name}");
    }

    // The source must keep its values after a write through its transposed view.
    let write = unsafe {
        lookup_fn::<extern "C" fn(*const u8, i64, *mut u8, *mut u8)>(
            &jit,
            "test_transpose_write_live_source",
        )
    };
    let mut out_src = output_tensor::<i64>(&[2, 3]).build_ir_descriptor();
    let mut out_updated = output_tensor::<i64>(&[3, 2]).build_ir_descriptor();
    write(
        input_tensor(&[2, 3], &src_2x3)
            .build_ir_descriptor()
            .as_ptr(),
        99,
        out_src.as_mut_ptr(),
        out_updated.as_mut_ptr(),
    );
    assert_eq!(unsafe { output_data::<i64>(&out_src, 2) }, src_2x3);
    assert_eq!(
        unsafe { output_data::<i64>(&out_updated, 2) },
        vec![0, 3, 1, 4, 99, 5]
    );
}

/// Batch multiplication, convolution and pooling must read and write the correct elements.
#[test]
fn test_batch_matmul_conv_and_pool() {
    let input = include_str!("resources/test_batch_matmul_conv_and_pool.input.plir");
    let ctx = &mut Context::new();
    let (jit, ir) = compile_and_jit(ctx, &mut MallocFreeTMM, input);
    assert_module_round_trips(&ir);
    expect_file!["resources/test_batch_matmul_conv_and_pool.expect.plir"].assert_eq(&ir);
    let a_data: Vec<i64> = (1..=32).collect();
    let b_data: Vec<i64> = (33..=64).collect();
    let c_data: Vec<i64> = (0..32).collect();
    let mut expected = Vec::new();
    for batch in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                let position = batch * 16 + (i + 1) * 4 + j + 1;
                let value = c_data[position]
                    + (0..3)
                        .map(|k| {
                            a_data[batch * 16 + (i + 1) * 4 + k + 1]
                                * b_data[batch * 16 + k * 4 + j + 1]
                        })
                        .sum::<i64>();
                expected.push(value);
            }
        }
    }
    let a = input_tensor(&[2, 4, 4], &a_data).build_ir_descriptor();
    let b = input_tensor(&[2, 4, 4], &b_data).build_ir_descriptor();
    let c = input_tensor(&[2, 4, 4], &c_data).build_ir_descriptor();
    let mut output = output_tensor::<i64>(&[2, 2, 2]).build_ir_descriptor();
    let f = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *const u8, *mut u8)>(
            &jit,
            "test_batch_strided",
        )
    };
    f(a.as_ptr(), b.as_ptr(), c.as_ptr(), output.as_mut_ptr());
    assert_eq!(unsafe { output_data::<i64>(&output, 3) }, expected);

    let conv_fn = |name| unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *const u8, *mut u8)>(&jit, name)
    };
    // A grouped 2-D convolution with strides, dilations and a dynamic batch size
    // must add the products of each group's channels to the accumulator.
    let input = Tensor::new(&[2, 4, 5, 6], |i| (i as i64 * 7) % 23 - 11);
    let filter = Tensor::new(&[4, 2, 2, 3], |i| (i as i64 * 5) % 7 - 3);
    let accum = Tensor::new(&[2, 4, 3, 2], |i| i as i64);
    let expected = conv_reference(&input, &filter, &accum, (&[1, 2], &[2, 1]), 2);
    let mut output = output_tensor::<i64>(&accum.shape).build_ir_descriptor();
    conv_fn("test_conv")(
        input.descriptor().as_ptr(),
        filter.descriptor().as_ptr(),
        accum.descriptor().as_ptr(),
        output.as_mut_ptr(),
    );
    assert_eq!(
        unsafe { output_data::<i64>(&output, 4) },
        expected.data,
        "test_conv"
    );

    // A 1-D convolution whose input, filter and accumulator are slices
    // must read and write the elements of the slices.
    let input = Tensor::new(&[1, 3, 6], |i| (i as i64 * 3) % 11 - 5);
    let filter = Tensor::new(&[3, 2, 3], |i| (i as i64 * 5) % 7 - 3);
    let accum = Tensor::new(&[1, 3, 8], |i| 100 * i as i64);
    let expected = conv_reference(
        &input.slice(&[0, 1, 0], &[1, 2, 6]),
        &filter.slice(&[0, 0, 1], &[3, 2, 2]),
        &accum.slice(&[0, 0, 1], &[1, 3, 5]),
        (&[1], &[1]),
        1,
    );
    let mut output = output_tensor::<i64>(&expected.shape).build_ir_descriptor();
    conv_fn("test_conv_strided")(
        input.descriptor().as_ptr(),
        filter.descriptor().as_ptr(),
        accum.descriptor().as_ptr(),
        output.as_mut_ptr(),
    );
    assert_eq!(
        unsafe { output_data::<i64>(&output, 3) },
        expected.data,
        "test_conv_strided"
    );

    let pool_fn =
        |name| unsafe { lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8)>(&jit, name) };
    // A 2-D max pooling with strides, dilations and a dynamic batch size
    // must combine the initial value and the window elements of each output position.
    let input = Tensor::new(&[2, 2, 5, 5], |i| (i as i64 * 7) % 23 - 11);
    let init = Tensor::new(&[2, 2, 2, 3], |i| if i % 5 == 0 { 9 } else { i64::MIN });
    let expected = pool_reference(&input, &init, (&[2, 2], &[2, 1], &[1, 2]), i64::max);
    let mut output = output_tensor::<i64>(&init.shape).build_ir_descriptor();
    pool_fn("test_pool_max")(
        input.descriptor().as_ptr(),
        init.descriptor().as_ptr(),
        output.as_mut_ptr(),
    );
    assert_eq!(
        unsafe { output_data::<i64>(&output, 4) },
        expected.data,
        "test_pool_max"
    );

    // A 1-D sum pooling of an input slice must read the elements of the slice.
    let input = Tensor::new(&[1, 2, 7], |i| i as i64 * i as i64);
    let init = Tensor::new(&[1, 2, 2], |i| 1000 * i as i64);
    let expected = pool_reference(
        &input.slice(&[0, 0, 1], &[1, 2, 6]),
        &init,
        (&[3], &[3], &[1]),
        |a, b| a + b,
    );
    let mut output = output_tensor::<i64>(&init.shape).build_ir_descriptor();
    pool_fn("test_pool_sum_strided")(
        input.descriptor().as_ptr(),
        init.descriptor().as_ptr(),
        output.as_mut_ptr(),
    );
    assert_eq!(
        unsafe { output_data::<i64>(&output, 3) },
        expected.data,
        "test_pool_sum_strided"
    );
}

/// A row-major tensor of `i64` elements, for reference computations.
struct Tensor {
    shape: Vec<usize>,
    data: Vec<i64>,
}

impl Tensor {
    /// Create a tensor of `shape` with `element(i)` at row-major position `i`.
    fn new(shape: &[usize], element: impl Fn(usize) -> i64) -> Self {
        let size = shape.iter().product();
        Tensor {
            shape: shape.to_vec(),
            data: (0..size).map(element).collect(),
        }
    }

    /// Row-major position of `index`.
    fn position(&self, index: &[usize]) -> usize {
        index
            .iter()
            .zip(&self.shape)
            .fold(0, |position, (i, size)| position * size + i)
    }

    fn get(&self, index: &[usize]) -> i64 {
        self.data[self.position(index)]
    }

    /// All indices of the tensor, in row-major order.
    fn indices(&self) -> Vec<Vec<usize>> {
        all_indices(&self.shape)
    }

    /// The slice with unit steps at `offsets`, of shape `sizes`.
    fn slice(&self, offsets: &[usize], sizes: &[usize]) -> Self {
        let indices = all_indices(sizes);
        Tensor::new(sizes, |i| {
            let index: Vec<usize> = indices[i].iter().zip(offsets).map(|(i, o)| i + o).collect();
            self.get(&index)
        })
    }

    fn descriptor(&self) -> Vec<u8> {
        input_tensor(&self.shape, &self.data).build_ir_descriptor()
    }
}

/// All indices of `shape`, in row-major order.
fn all_indices(shape: &[usize]) -> Vec<Vec<usize>> {
    shape.iter().fold(vec![vec![]], |prefixes, &size| {
        prefixes
            .into_iter()
            .flat_map(|prefix| {
                (0..size).map(move |i| {
                    let mut index = prefix.clone();
                    index.push(i);
                    index
                })
            })
            .collect()
    })
}

/// Calculate the input index of `window_element` in the window of `output_index`,
/// in `input_channel`.
fn window_input_index(
    output_index: &[usize],
    input_channel: usize,
    window_element: &[usize],
    (strides, dilations): (&[usize], &[usize]),
) -> Vec<usize> {
    let mut index = vec![output_index[0], input_channel];
    for i in 0..window_element.len() {
        index.push(output_index[2 + i] * strides[i] + window_element[i] * dilations[i]);
    }
    index
}

/// Reference result of `tensor.conv`.
fn conv_reference(
    input: &Tensor,
    filter: &Tensor,
    accum: &Tensor,
    params: (&[usize], &[usize]),
    group: usize,
) -> Tensor {
    let group_size = filter.shape[0] / group;
    let group_channels = filter.shape[1];
    let window_elements = all_indices(&filter.shape[2..]);
    let outputs = accum.indices();
    Tensor::new(&accum.shape, |i| {
        let output = &outputs[i];
        let m = output[1];
        let channel_base = (m / group_size) * group_channels;
        let mut sum = accum.get(output);
        for c in 0..group_channels {
            for window_element in &window_elements {
                let input_index =
                    window_input_index(output, channel_base + c, window_element, params);
                let filter_index: Vec<usize> =
                    [m, c].iter().chain(window_element).copied().collect();
                sum += input.get(&input_index) * filter.get(&filter_index);
            }
        }
        sum
    })
}

/// Reference result of `tensor.pool`.
fn pool_reference(
    input: &Tensor,
    init: &Tensor,
    (window, strides, dilations): (&[usize], &[usize], &[usize]),
    combine: impl Fn(i64, i64) -> i64,
) -> Tensor {
    let window_elements = all_indices(window);
    let outputs = init.indices();
    Tensor::new(&init.shape, |i| {
        let output = &outputs[i];
        window_elements
            .iter()
            .fold(init.get(output), |acc, window_element| {
                let index =
                    window_input_index(output, output[1], window_element, (strides, dilations));
                combine(acc, input.get(&index))
            })
    })
}

/// Call `name` to reduce `reduced_dims` of `input` (of `shape`)
/// into `init`, and compare the result with [reduce_reference].
fn check_reduce<T: TestElement>(
    jit: &SimpleJIT,
    name: &str,
    (shape, input): (&[usize], &[T]),
    (reduced_dims, init): (&[usize], &[T]),
    combine: impl Fn(T, T) -> T,
) {
    let accum_shape: Vec<usize> = (0..shape.len())
        .map(|dim| {
            if reduced_dims.contains(&dim) {
                1
            } else {
                shape[dim]
            }
        })
        .collect();
    let expected = reduce_reference(shape, input, reduced_dims, init, combine);

    // The reduction may write `init` in place, so pass it a copy of the caller's slice.
    let init = init.to_vec();
    let input_descr = input_tensor(shape, input).build_ir_descriptor();
    let init_descr = input_tensor(&accum_shape, &init).build_ir_descriptor();
    let mut output = output_tensor::<T>(&accum_shape).build_ir_descriptor();
    let f = unsafe { lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(jit, name) };
    f(
        input_descr.as_ptr(),
        init_descr.as_ptr(),
        output.as_mut_ptr(),
    );

    let actual = unsafe { output_data::<T>(&output, shape.len()) };
    assert_eq!(
        actual.len(),
        expected.len(),
        "{name}: wrong number of elements"
    );
    for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            a.same(*e),
            "{name}, element {index}: got {a:?}, expected {e:?}"
        );
    }
}

/// `tensor.dim` with a constant and a dynamic index, and as the source of the
/// dynamic dimension sizes of `tensor.splat` and `tensor.broadcast`.
#[test]
fn test_tensor_dim() {
    let ctx = &mut Context::new();
    let input_ir = include_str!("resources/test_tensor_dim.input.plir");
    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);

    // Each `tensor.dim` must become a `memref.dim` of the tensor's buffer.
    expect_file!["resources/test_tensor_dim.expect.plir"].assert_eq(&after_bufferization);

    let input_data: Vec<f32> = (0..12).map(|i| ((i * 7) % 12) as f32).collect();
    let input = input_tensor(&[3, 4], &input_data).build_ir_descriptor();

    let dynamic_index = unsafe {
        lookup_fn::<extern "C" fn(*const u8, i64) -> i64>(&jit, "test_tensor_dim_dynamic_index")
    };
    // A `tensor.dim` with an index that is not a constant must return the runtime dimension size.
    assert_eq!(dynamic_index(input.as_ptr(), 0), 3);
    assert_eq!(dynamic_index(input.as_ptr(), 1), 4);

    // `tensor.dim` with constant indices must return the dynamic dimension size 3
    // and the static size 4, encoded as `dim0 * 1000 + dim1`.
    let const_index = unsafe {
        lookup_fn::<extern "C" fn(*const u8) -> i64>(&jit, "test_tensor_dim_const_index")
    };
    assert_eq!(const_index(input.as_ptr()), 3004);

    // `tensor.dim` of the results of elementwise ops and `tensor.generate` must
    // return the number of rows of the input.
    let through_ops = unsafe {
        lookup_fn::<extern "C" fn(*const u8) -> i64>(&jit, "test_tensor_dim_through_ops")
    };
    assert_eq!(through_ops(input.as_ptr()), 3);

    // Dimension sizes from `tensor.dim` must shape the splat and broadcast results so that
    // `result[i][j] = input[i][j] - max_k input[i][k]` holds for any number of rows.
    let dim_sizes = unsafe {
        lookup_fn::<extern "C" fn(*const u8, f32, *mut u8) -> ()>(&jit, "test_tensor_dim_sizes")
    };
    for rows in [1, 3] {
        let input = input_tensor(&[rows, 4], &input_data[..rows * 4]).build_ir_descriptor();
        let mut output = output_tensor::<f32>(&[rows, 4]).build_ir_descriptor();
        dim_sizes(input.as_ptr(), f32::NEG_INFINITY, output.as_mut_ptr());
        let expected: Vec<f32> = input_data[..rows * 4]
            .chunks(4)
            .flat_map(|row| {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                row.iter().map(move |x| x - max)
            })
            .collect();
        assert_eq!(unsafe { output_data::<f32>(&output, 2) }, expected);
    }
}

/// Elementwise unary float ops and `tensor.reduce`,
/// through bufferization and the lowering to LLVM.
#[test]
fn test_float_unary_and_reduce() {
    let ctx = &mut Context::new();
    let input_ir = include_str!("resources/test_float_unary_and_reduce.input.plir");
    let (jit, after_bufferization) = compile_and_jit(ctx, &mut MallocFreeTMM, input_ir);
    expect_file!["resources/test_float_unary_and_reduce.expect.plir"]
        .assert_eq(&after_bufferization);

    // tensor.exp must give the same values as `f32::exp`, including for -0.0,
    // infinities and NaN.
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let exp_input = [0.0f32, 1.0, -1.0, 10.0, -inf, inf, nan, -0.0];
    let exp_descr = input_tensor(&[8], &exp_input).build_ir_descriptor();
    let mut exp_output = output_tensor::<f32>(&[8]).build_ir_descriptor();
    let exp_f32 =
        unsafe { lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_exp_f32") };
    exp_f32(exp_descr.as_ptr(), exp_output.as_mut_ptr());
    let actual = unsafe { output_data::<f32>(&exp_output, 1) };
    for (x, a) in exp_input.iter().zip(actual) {
        assert!(a.same(x.exp()), "exp({x}): got {a}, expected {}", x.exp());
    }

    // tensor.exp with a dynamic dimension must allocate its result with the input's size.
    let exp_input = [-2.5f64, -1.0, 0.0, 0.5, 1.5, 3.0];
    let exp_descr = input_tensor(&[3, 2], &exp_input).build_ir_descriptor();
    let mut exp_output = output_tensor::<f64>(&[3, 2]).build_ir_descriptor();
    let exp_f64 = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_exp_f64_dynamic")
    };
    exp_f64(exp_descr.as_ptr(), exp_output.as_mut_ptr());
    let expected: Vec<f64> = exp_input.iter().map(|x| x.exp()).collect();
    assert_eq!(unsafe { output_data::<f64>(&exp_output, 2) }, expected);

    // A tensor.exp of a tensor.exp with a dynamic dimension must allocate its result
    // with the dimension size operand of the first result's allocation.
    let mut exp_output = output_tensor::<f64>(&[3, 2]).build_ir_descriptor();
    let exp_twice = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_exp_twice_dynamic")
    };
    exp_twice(exp_descr.as_ptr(), exp_output.as_mut_ptr());
    let expected: Vec<f64> = exp_input.iter().map(|x| x.exp().exp()).collect();
    assert_eq!(unsafe { output_data::<f64>(&exp_output, 2) }, expected);

    // tensor.log must give the same values as `f32::ln`, including for 0.0, -0.0,
    // negative values, infinities and NaN.
    let log_input = [0.0f32, 1.0, -1.0, 10.0, -inf, inf, nan, -0.0];
    let log_descr = input_tensor(&[8], &log_input).build_ir_descriptor();
    let mut log_output = output_tensor::<f32>(&[8]).build_ir_descriptor();
    let log_f32 =
        unsafe { lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_log_f32") };
    log_f32(log_descr.as_ptr(), log_output.as_mut_ptr());
    let actual = unsafe { output_data::<f32>(&log_output, 1) };
    for (x, a) in log_input.iter().zip(actual) {
        assert!(a.same(x.ln()), "log({x}): got {a}, expected {}", x.ln());
    }

    // tensor.sqrt with a dynamic dimension must give the same values as `f64::sqrt`,
    // including for -0.0 and negative values.
    let sqrt_input = [-4.0f64, -0.0, 0.0, 0.25, 2.0, 9.0];
    let sqrt_descr = input_tensor(&[3, 2], &sqrt_input).build_ir_descriptor();
    let mut sqrt_output = output_tensor::<f64>(&[3, 2]).build_ir_descriptor();
    let sqrt_f64 = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_sqrt_f64_dynamic")
    };
    sqrt_f64(sqrt_descr.as_ptr(), sqrt_output.as_mut_ptr());
    let actual = unsafe { output_data::<f64>(&sqrt_output, 2) };
    for (x, a) in sqrt_input.iter().zip(actual) {
        assert!(
            a.same(x.sqrt()),
            "sqrt({x}): got {a}, expected {}",
            x.sqrt()
        );
    }

    // Test tensor.erf
    let erf_input = [0.0f32, 0.5, -1.0, 2.0, -inf, inf, nan, -0.0];
    let erf_expected = [
        0.0f32,
        0.520_499_9,
        -0.842_700_8,
        0.995_322_3,
        -1.0,
        1.0,
        nan,
        -0.0,
    ];
    for (name, tolerance) in [("test_erf_f32", 2.0 * f32::EPSILON), ("test_erf_f16", 1e-3)] {
        let erf_descr = input_tensor(&[8], &erf_input).build_ir_descriptor();
        let mut erf_output = output_tensor::<f32>(&[8]).build_ir_descriptor();
        let erf = unsafe { lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, name) };
        erf(erf_descr.as_ptr(), erf_output.as_mut_ptr());
        let actual = unsafe { output_data::<f32>(&erf_output, 1) };
        for ((x, a), e) in erf_input.iter().zip(actual).zip(erf_expected) {
            let is_close =
                (a - e).abs() <= tolerance && a.is_sign_negative() == e.is_sign_negative();
            assert!(
                a.same(e) || is_close,
                "{name}: erf({x}): got {a}, expected {e}"
            );
        }
    }

    // tensor.erf with a dynamic dimension
    let erf_input = [0.0f64, 0.5, -1.0, 2.0, -0.5, 1.0];
    let erf_expected = [
        0.0f64,
        0.520_499_877_813_046_5,
        -0.842_700_792_949_714_9,
        0.995_322_265_018_952_7,
        -0.520_499_877_813_046_5,
        0.842_700_792_949_714_9,
    ];
    let erf_descr = input_tensor(&[3, 2], &erf_input).build_ir_descriptor();
    let mut erf_output = output_tensor::<f64>(&[3, 2]).build_ir_descriptor();
    let erf_f64 = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *mut u8) -> ()>(&jit, "test_erf_f64_dynamic")
    };
    erf_f64(erf_descr.as_ptr(), erf_output.as_mut_ptr());
    let actual = unsafe { output_data::<f64>(&erf_output, 2) };
    for ((x, a), e) in erf_input.iter().zip(actual).zip(erf_expected) {
        assert!(
            (a - e).abs() <= 2.0 * f64::EPSILON,
            "erf({x}): got {a}, expected {e}"
        );
    }

    // Each reduction kind must combine the initial value and the input elements
    // that map to each accumulator element.
    let shape = [2, 3, 4];
    let input: Vec<f32> = (0..24).map(|i| i as f32 * 0.5 - 5.25).collect();
    let f32_input = (&shape[..], &input[..]);
    // One reduced dimension.
    let init = [10.0f32, 20.0, 30.0, 40.0, -1.0, -2.0, -3.0, -4.0];
    check_reduce(
        &jit,
        "test_reduce_sum_f32",
        f32_input,
        (&[1], &init),
        |a, b| a + b,
    );
    // Two dimensions that are not next to each other. An initial value larger
    // than all input elements must be the result.
    let init = [-inf, -inf, 100.0];
    check_reduce(
        &jit,
        "test_reduce_max_f32",
        f32_input,
        (&[0, 2], &init),
        f32::max,
    );
    // All dimensions.
    check_reduce(
        &jit,
        "test_reduce_min_f32",
        f32_input,
        (&[0, 1, 2], &[inf]),
        f32::min,
    );
    // No dimension: each element is combined only with its initial value.
    let init: Vec<f32> = (0..24).map(|i| (i % 3) as f32 + 1.0).collect();
    check_reduce(
        &jit,
        "test_reduce_prod_f32",
        f32_input,
        (&[], &init),
        |a, b| a * b,
    );

    // Signless integers must use a signed comparison.
    let input = [-5i32, -1, -7, -3, 4, -9, 2, 0];
    let init = [i32::MIN, 3];
    check_reduce(
        &jit,
        "test_reduce_max_i32",
        (&[2, 4], &input),
        (&[1], &init),
        i32::max,
    );

    // Unsigned integers must use an unsigned comparison, so 2^31 and more are large values.
    let input = [1u32, 0x8000_0000, 7, u32::MAX, 5, 6, 2, 3];
    let ui32_input = (&[2, 4][..], &input[..]);
    check_reduce(
        &jit,
        "test_reduce_max_ui32",
        ui32_input,
        (&[1], &[0, 0]),
        u32::max,
    );
    let init = [u32::MAX, u32::MAX];
    check_reduce(
        &jit,
        "test_reduce_min_ui32",
        ui32_input,
        (&[1], &init),
        u32::min,
    );

    // A dynamic input dimension must give the loop bound of the reduction.
    let input = [1i64, 2, 3, 4, 5, 6, 7, 8, 9];
    let init = [100i64, 200, 300];
    let i64_input = (&[3, 3][..], &input[..]);
    check_reduce(
        &jit,
        "test_reduce_sum_i64_dynamic",
        i64_input,
        (&[0], &init),
        |a, b| a + b,
    );

    // When the initial value is used after the reduction, the reduction must not
    // write it in place: the result must be the row sums plus two times the initial value.
    let input = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let init = [10.0f32, 20.0];
    let input_descr = input_tensor(&[2, 3], &input).build_ir_descriptor();
    let init_descr = input_tensor(&[2, 1], &init).build_ir_descriptor();
    let mut output = output_tensor::<f32>(&[2, 1]).build_ir_descriptor();
    let f = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_reduce_init_used_later",
        )
    };
    f(
        input_descr.as_ptr(),
        init_descr.as_ptr(),
        output.as_mut_ptr(),
    );
    assert_eq!(unsafe { output_data::<f32>(&output, 2) }, [26.0, 55.0]);

    // The copy of a dynamic initial value that is used after the reduction must
    // take its dimension size from the allocation of the initial value. The result must
    // be the row sums plus four times the loaded value.
    let mut output = output_tensor::<f32>(&[2, 1]).build_ir_descriptor();
    let f = unsafe {
        lookup_fn::<extern "C" fn(*const u8, *const u8, *mut u8) -> ()>(
            &jit,
            "test_reduce_dynamic_init_used_later",
        )
    };
    f(
        input_descr.as_ptr(),
        init_descr.as_ptr(),
        output.as_mut_ptr(),
    );
    assert_eq!(unsafe { output_data::<f32>(&output, 2) }, [46.0, 95.0]);
}
