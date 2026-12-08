; ModuleID = 'test_module'
source_filename = "test_module"

@__constant_2x3xfp64_8B_0 = private constant [48 x i8] c"\00\00\00\00\00\00\F0?\00\00\00\00\00\00\00@\00\00\00\00\00\00\08@\00\00\00\00\00\00\10@\00\00\00\00\00\00\14@\00\00\00\00\00\00\18@", align 8
@__constant_2x3xfp64_8B_1 = private constant [48 x i8] c"\00\00\00\00\00\00\F0?\00\00\00\00\00\00\00@\00\00\00\00\00\00\08@\00\00\00\00\00\00\10@\00\00\00\00\00\00\14@\00\00\00\00\00\00\18@", align 8
@__constant_2x2xinteger_8B_2 = private constant [32 x i8] c"\0A\00\00\00\00\00\00\00\14\00\00\00\00\00\00\00\1E\00\00\00\00\00\00\00(\00\00\00\00\00\00\00", align 8

define double @test_constant_extract(i64 %0, i64 %1) {
entry_block2v1:
  %v528 = mul i64 %0, 3
  %v529 = add i64 0, %v528
  %v530 = mul i64 %1, 1
  %v531 = add i64 %v529, %v530
  %v75 = getelementptr double, ptr @__constant_2x3xfp64_8B_0, i64 %v531
  %res_v76 = load double, ptr %v75, align 8
  ret double %res_v76
}

define void @test_constant_add(ptr %0, ptr %1) {
entry_block3v1:
  %arg_v8 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %0, align 8
  %v110 = mul i64 ptrtoint (ptr getelementptr (double, ptr null, i32 1) to i64), 6
  %v111 = call ptr @malloc(i64 %v110)
  %v114 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %v111, 0
  %v115 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v114, ptr %v111, 1
  %v117 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v115, i64 0, 2
  %v123 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v117, [2 x i64] [i64 2, i64 3], 3
  %res_v129 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v123, [2 x i64] [i64 3, i64 1], 4
  %v130 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v129, 3
  %v131 = extractvalue [2 x i64] %v130, 0
  %v133 = extractvalue [2 x i64] %v130, 1
  br label %for_op_header_block28v1

for_op_header_block28v1:                          ; preds = %entry_split_block25v1, %entry_block3v1
  %v702 = phi i64 [ 0, %entry_block3v1 ], [ %v704, %entry_split_block25v1 ]
  %v703 = icmp ult i64 %v702, %v131
  br i1 %v703, label %entry_block13v1, label %entry_split_block27v1

entry_block13v1:                                  ; preds = %for_op_header_block28v1
  %iv_v560 = phi i64 [ %v702, %for_op_header_block28v1 ]
  br label %for_op_header_block26v1

for_op_header_block26v1:                          ; preds = %entry_block8v1, %entry_block13v1
  %v699 = phi i64 [ 0, %entry_block13v1 ], [ %v701, %entry_block8v1 ]
  %v700 = icmp ult i64 %v699, %v133
  br i1 %v700, label %entry_block12v1, label %entry_split_block25v1

entry_block12v1:                                  ; preds = %for_op_header_block26v1
  %iv_v559 = phi i64 [ %v699, %for_op_header_block26v1 ]
  br label %entry_block8v1

entry_block8v1:                                   ; preds = %entry_block12v1
  %v137 = phi i64 [ %iv_v560, %entry_block12v1 ]
  %v138 = phi i64 [ %iv_v559, %entry_block12v1 ]
  %v313 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %arg_v8, 1
  %v314 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %arg_v8, 4
  %v315 = extractvalue [2 x i64] %v314, 0
  %v317 = extractvalue [2 x i64] %v314, 1
  %v319 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %arg_v8, 2
  %v561 = mul i64 %v137, %v315
  %v562 = add i64 %v319, %v561
  %v563 = mul i64 %v138, %v317
  %v564 = add i64 %v562, %v563
  %v326 = getelementptr double, ptr %v313, i64 %v564
  %v327 = load double, ptr %v326, align 8
  %v565 = mul i64 %v137, 3
  %v566 = add i64 0, %v565
  %v567 = mul i64 %v138, 1
  %v568 = add i64 %v566, %v567
  %v341 = getelementptr double, ptr @__constant_2x3xfp64_8B_1, i64 %v568
  %v342 = load double, ptr %v341, align 8
  %v141 = fadd double %v327, %v342
  %v343 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v129, 1
  %v344 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v129, 4
  %v345 = extractvalue [2 x i64] %v344, 0
  %v347 = extractvalue [2 x i64] %v344, 1
  %v349 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v129, 2
  %v569 = mul i64 %v137, %v345
  %v570 = add i64 %v349, %v569
  %v571 = mul i64 %v138, %v347
  %v572 = add i64 %v570, %v571
  %v356 = getelementptr double, ptr %v343, i64 %v572
  store double %v141, ptr %v356, align 8
  %v701 = add i64 %iv_v559, 1
  br label %for_op_header_block26v1

entry_split_block25v1:                            ; preds = %for_op_header_block26v1
  %v704 = add i64 %iv_v560, 1
  br label %for_op_header_block28v1

entry_split_block27v1:                            ; preds = %for_op_header_block28v1
  store { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v129, ptr %1, align 8
  ret void
}

define void @test_constant_accumulator(ptr %0, ptr %1, ptr %2) {
entry_block4v1:
  %lhs_v14 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %0, align 8
  %rhs_v15 = load { ptr, ptr, i64, [2 x i64], [2 x i64] }, ptr %1, align 8
  %v175 = mul i64 ptrtoint (ptr getelementptr (i64, ptr null, i32 1) to i64), 4
  %v176 = call ptr @malloc(i64 %v175)
  %v179 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %v176, 0
  %v180 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v179, ptr %v176, 1
  %v182 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v180, i64 0, 2
  %v188 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v182, [2 x i64] [i64 2, i64 2], 3
  %res_v194 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v188, [2 x i64] [i64 2, i64 1], 4
  %v195 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 3
  %v196 = extractvalue [2 x i64] %v195, 0
  %v198 = extractvalue [2 x i64] %v195, 1
  br label %for_op_header_block32v1

for_op_header_block32v1:                          ; preds = %entry_split_block29v1, %entry_block4v1
  %v709 = phi i64 [ 0, %entry_block4v1 ], [ %v711, %entry_split_block29v1 ]
  %v710 = icmp ult i64 %v709, %v196
  br i1 %v710, label %entry_block15v1, label %entry_split_block31v1

entry_block15v1:                                  ; preds = %for_op_header_block32v1
  %iv_v601 = phi i64 [ %v709, %for_op_header_block32v1 ]
  br label %for_op_header_block30v1

for_op_header_block30v1:                          ; preds = %entry_block9v1, %entry_block15v1
  %v706 = phi i64 [ 0, %entry_block15v1 ], [ %v708, %entry_block9v1 ]
  %v707 = icmp ult i64 %v706, %v198
  br i1 %v707, label %entry_block14v1, label %entry_split_block29v1

entry_block14v1:                                  ; preds = %for_op_header_block30v1
  %iv_v600 = phi i64 [ %v706, %for_op_header_block30v1 ]
  br label %entry_block9v1

entry_block9v1:                                   ; preds = %entry_block14v1
  %v202 = phi i64 [ %iv_v601, %entry_block14v1 ]
  %v203 = phi i64 [ %iv_v600, %entry_block14v1 ]
  %v602 = mul i64 %v202, 2
  %v603 = add i64 0, %v602
  %v604 = mul i64 %v203, 1
  %v605 = add i64 %v603, %v604
  %v370 = getelementptr i64, ptr @__constant_2x2xinteger_8B_2, i64 %v605
  %v371 = load i64, ptr %v370, align 4
  %v372 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 1
  %v373 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 4
  %v374 = extractvalue [2 x i64] %v373, 0
  %v376 = extractvalue [2 x i64] %v373, 1
  %v378 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 2
  %v606 = mul i64 %v202, %v374
  %v607 = add i64 %v378, %v606
  %v608 = mul i64 %v203, %v376
  %v609 = add i64 %v607, %v608
  %v385 = getelementptr i64, ptr %v372, i64 %v609
  store i64 %v371, ptr %v385, align 4
  %v708 = add i64 %iv_v600, 1
  br label %for_op_header_block30v1

entry_split_block29v1:                            ; preds = %for_op_header_block30v1
  %v711 = add i64 %iv_v601, 1
  br label %for_op_header_block32v1

entry_split_block31v1:                            ; preds = %for_op_header_block32v1
  %v205 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 3
  %v206 = extractvalue [2 x i64] %v205, 0
  %v208 = extractvalue [2 x i64] %v205, 1
  %v210 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %lhs_v14, 3
  %v211 = extractvalue [2 x i64] %v210, 0
  %v213 = extractvalue [2 x i64] %v210, 1
  br label %for_op_header_block38v1

for_op_header_block38v1:                          ; preds = %entry_split_block35v1, %entry_split_block31v1
  %v718 = phi i64 [ 0, %entry_split_block31v1 ], [ %v720, %entry_split_block35v1 ]
  %v719 = icmp ult i64 %v718, %v206
  br i1 %v719, label %entry_block18v1, label %entry_split_split_block37v1

entry_block18v1:                                  ; preds = %for_op_header_block38v1
  %iv_v616 = phi i64 [ %v718, %for_op_header_block38v1 ]
  br label %for_op_header_block36v1

for_op_header_block36v1:                          ; preds = %entry_split_block33v1, %entry_block18v1
  %v715 = phi i64 [ 0, %entry_block18v1 ], [ %v717, %entry_split_block33v1 ]
  %v716 = icmp ult i64 %v715, %v208
  br i1 %v716, label %entry_block17v1, label %entry_split_block35v1

entry_block17v1:                                  ; preds = %for_op_header_block36v1
  %iv_v615 = phi i64 [ %v715, %for_op_header_block36v1 ]
  br label %for_op_header_block34v1

for_op_header_block34v1:                          ; preds = %entry_block10v1, %entry_block17v1
  %v712 = phi i64 [ 0, %entry_block17v1 ], [ %v714, %entry_block10v1 ]
  %v713 = icmp ult i64 %v712, %v213
  br i1 %v713, label %entry_block16v1, label %entry_split_block33v1

entry_block16v1:                                  ; preds = %for_op_header_block34v1
  %iv_v614 = phi i64 [ %v712, %for_op_header_block34v1 ]
  br label %entry_block10v1

entry_block10v1:                                  ; preds = %entry_block16v1
  %v217 = phi i64 [ %iv_v616, %entry_block16v1 ]
  %v218 = phi i64 [ %iv_v615, %entry_block16v1 ]
  %v219 = phi i64 [ %iv_v614, %entry_block16v1 ]
  %v386 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 1
  %v387 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 4
  %v388 = extractvalue [2 x i64] %v387, 0
  %v390 = extractvalue [2 x i64] %v387, 1
  %v392 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 2
  %v617 = mul i64 %v217, %v388
  %v618 = add i64 %v392, %v617
  %v619 = mul i64 %v218, %v390
  %v620 = add i64 %v618, %v619
  %v399 = getelementptr i64, ptr %v386, i64 %v620
  %v400 = load i64, ptr %v399, align 4
  %v401 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %lhs_v14, 1
  %v402 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %lhs_v14, 4
  %v403 = extractvalue [2 x i64] %v402, 0
  %v405 = extractvalue [2 x i64] %v402, 1
  %v407 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %lhs_v14, 2
  %v621 = mul i64 %v217, %v403
  %v622 = add i64 %v407, %v621
  %v623 = mul i64 %v219, %v405
  %v624 = add i64 %v622, %v623
  %v414 = getelementptr i64, ptr %v401, i64 %v624
  %v415 = load i64, ptr %v414, align 4
  %v416 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %rhs_v15, 1
  %v417 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %rhs_v15, 4
  %v418 = extractvalue [2 x i64] %v417, 0
  %v420 = extractvalue [2 x i64] %v417, 1
  %v422 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %rhs_v15, 2
  %v625 = mul i64 %v219, %v418
  %v626 = add i64 %v422, %v625
  %v627 = mul i64 %v218, %v420
  %v628 = add i64 %v626, %v627
  %v429 = getelementptr i64, ptr %v416, i64 %v628
  %v430 = load i64, ptr %v429, align 4
  %v223 = mul i64 %v415, %v430
  %v224 = add i64 %v400, %v223
  %v431 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 1
  %v432 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 4
  %v433 = extractvalue [2 x i64] %v432, 0
  %v435 = extractvalue [2 x i64] %v432, 1
  %v437 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, 2
  %v629 = mul i64 %v217, %v433
  %v630 = add i64 %v437, %v629
  %v631 = mul i64 %v218, %v435
  %v632 = add i64 %v630, %v631
  %v444 = getelementptr i64, ptr %v431, i64 %v632
  store i64 %v224, ptr %v444, align 4
  %v714 = add i64 %iv_v614, 1
  br label %for_op_header_block34v1

entry_split_block33v1:                            ; preds = %for_op_header_block34v1
  %v717 = add i64 %iv_v615, 1
  br label %for_op_header_block36v1

entry_split_block35v1:                            ; preds = %for_op_header_block36v1
  %v720 = add i64 %iv_v616, 1
  br label %for_op_header_block38v1

entry_split_split_block37v1:                      ; preds = %for_op_header_block38v1
  store { ptr, ptr, i64, [2 x i64], [2 x i64] } %res_v194, ptr %2, align 8
  ret void
}

define void @test_constant_splat(ptr %0, ptr %1) {
entry_block5v1:
  %v234 = mul i64 ptrtoint (ptr getelementptr (double, ptr null, i32 1) to i64), 16
  %v235 = call ptr @malloc(i64 %v234)
  %v238 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %v235, 0
  %v239 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v238, ptr %v235, 1
  %v241 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v239, i64 0, 2
  %v247 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v241, [2 x i64] [i64 4, i64 4], 3
  %ones_v253 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v247, [2 x i64] [i64 4, i64 1], 4
  %v254 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %ones_v253, 3
  %v255 = extractvalue [2 x i64] %v254, 0
  %v257 = extractvalue [2 x i64] %v254, 1
  br label %for_op_header_block42v1

for_op_header_block42v1:                          ; preds = %entry_split_block39v1, %entry_block5v1
  %v724 = phi i64 [ 0, %entry_block5v1 ], [ %v726, %entry_split_block39v1 ]
  %v725 = icmp ult i64 %v724, %v255
  br i1 %v725, label %entry_block20v1, label %entry_split_block41v1

entry_block20v1:                                  ; preds = %for_op_header_block42v1
  %iv_v651 = phi i64 [ %v724, %for_op_header_block42v1 ]
  br label %for_op_header_block40v1

for_op_header_block40v1:                          ; preds = %entry_block11v1, %entry_block20v1
  %v721 = phi i64 [ 0, %entry_block20v1 ], [ %v723, %entry_block11v1 ]
  %v722 = icmp ult i64 %v721, %v257
  br i1 %v722, label %entry_block19v1, label %entry_split_block39v1

entry_block19v1:                                  ; preds = %for_op_header_block40v1
  %iv_v650 = phi i64 [ %v721, %for_op_header_block40v1 ]
  br label %entry_block11v1

entry_block11v1:                                  ; preds = %entry_block19v1
  %v261 = phi i64 [ %iv_v651, %entry_block19v1 ]
  %v262 = phi i64 [ %iv_v650, %entry_block19v1 ]
  %v445 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %ones_v253, 1
  %v446 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %ones_v253, 4
  %v447 = extractvalue [2 x i64] %v446, 0
  %v449 = extractvalue [2 x i64] %v446, 1
  %v451 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %ones_v253, 2
  %v652 = mul i64 %v261, %v447
  %v653 = add i64 %v451, %v652
  %v654 = mul i64 %v262, %v449
  %v655 = add i64 %v653, %v654
  %v458 = getelementptr double, ptr %v445, i64 %v655
  store double 1.000000e+00, ptr %v458, align 8
  %v723 = add i64 %iv_v650, 1
  br label %for_op_header_block40v1

entry_split_block39v1:                            ; preds = %for_op_header_block40v1
  %v726 = add i64 %iv_v651, 1
  br label %for_op_header_block42v1

entry_split_block41v1:                            ; preds = %for_op_header_block42v1
  store { ptr, ptr, i64, [2 x i64], [2 x i64] } %ones_v253, ptr %0, align 8
  %v272 = mul i64 ptrtoint (ptr getelementptr (double, ptr null, i32 1) to i64), 4
  %v273 = call ptr @malloc(i64 %v272)
  %v276 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } undef, ptr %v273, 0
  %v277 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v276, ptr %v273, 1
  %v279 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v277, i64 0, 2
  %v285 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v279, [2 x i64] [i64 4, i64 1], 3
  %zeros_v291 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %v285, [2 x i64] [i64 1, i64 1], 4
  %v292 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 3
  %v293 = extractvalue [2 x i64] %v292, 0
  %v295 = extractvalue [2 x i64] %v292, 1
  br label %for_op_header_block46v1

for_op_header_block46v1:                          ; preds = %entry_split_block43v1, %entry_split_block41v1
  %v730 = phi i64 [ 0, %entry_split_block41v1 ], [ %v732, %entry_split_block43v1 ]
  %v731 = icmp ult i64 %v730, %v293
  br i1 %v731, label %entry_block22v1, label %entry_split_split_block45v1

entry_block22v1:                                  ; preds = %for_op_header_block46v1
  %iv_v674 = phi i64 [ %v730, %for_op_header_block46v1 ]
  br label %for_op_header_block44v1

for_op_header_block44v1:                          ; preds = %entry_block6v3, %entry_block22v1
  %v727 = phi i64 [ 0, %entry_block22v1 ], [ %v729, %entry_block6v3 ]
  %v728 = icmp ult i64 %v727, %v295
  br i1 %v728, label %entry_block21v1, label %entry_split_block43v1

entry_block21v1:                                  ; preds = %for_op_header_block44v1
  %iv_v673 = phi i64 [ %v727, %for_op_header_block44v1 ]
  br label %entry_block6v3

entry_block6v3:                                   ; preds = %entry_block21v1
  %v299 = phi i64 [ %iv_v674, %entry_block21v1 ]
  %v300 = phi i64 [ %iv_v673, %entry_block21v1 ]
  %v459 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 1
  %v460 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 4
  %v461 = extractvalue [2 x i64] %v460, 0
  %v463 = extractvalue [2 x i64] %v460, 1
  %v465 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 2
  %v675 = mul i64 %v299, %v461
  %v676 = add i64 %v465, %v675
  %v677 = mul i64 %v300, %v463
  %v678 = add i64 %v676, %v677
  %v472 = getelementptr double, ptr %v459, i64 %v678
  store double 0.000000e+00, ptr %v472, align 8
  %v729 = add i64 %iv_v673, 1
  br label %for_op_header_block44v1

entry_split_block43v1:                            ; preds = %for_op_header_block44v1
  %v732 = add i64 %iv_v674, 1
  br label %for_op_header_block46v1

entry_split_split_block45v1:                      ; preds = %for_op_header_block46v1
  %v301 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %ones_v253, 3
  %v302 = extractvalue [2 x i64] %v301, 0
  %v304 = extractvalue [2 x i64] %v301, 1
  br label %for_op_header_block50v1

for_op_header_block50v1:                          ; preds = %entry_split_block47v1, %entry_split_split_block45v1
  %v736 = phi i64 [ 0, %entry_split_split_block45v1 ], [ %v738, %entry_split_block47v1 ]
  %v737 = icmp ult i64 %v736, %v302
  br i1 %v737, label %entry_block24v1, label %entry_split_split_split_block49v1

entry_block24v1:                                  ; preds = %for_op_header_block50v1
  %iv_v684 = phi i64 [ %v736, %for_op_header_block50v1 ]
  br label %for_op_header_block48v1

for_op_header_block48v1:                          ; preds = %entry_block7v3, %entry_block24v1
  %v733 = phi i64 [ 0, %entry_block24v1 ], [ %v735, %entry_block7v3 ]
  %v734 = icmp ult i64 %v733, %v304
  br i1 %v734, label %entry_block23v1, label %entry_split_block47v1

entry_block23v1:                                  ; preds = %for_op_header_block48v1
  %iv_v683 = phi i64 [ %v733, %for_op_header_block48v1 ]
  br label %entry_block7v3

entry_block7v3:                                   ; preds = %entry_block23v1
  %v308 = phi i64 [ %iv_v684, %entry_block23v1 ]
  %v309 = phi i64 [ %iv_v683, %entry_block23v1 ]
  %v473 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 1
  %v474 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 4
  %v475 = extractvalue [2 x i64] %v474, 0
  %v477 = extractvalue [2 x i64] %v474, 1
  %v479 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 2
  %v685 = mul i64 %v308, %v475
  %v686 = add i64 %v479, %v685
  %v687 = mul i64 0, %v477
  %v688 = add i64 %v686, %v687
  %v486 = getelementptr double, ptr %v473, i64 %v688
  %v487 = load double, ptr %v486, align 8
  %v488 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %ones_v253, 1
  %v489 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %ones_v253, 4
  %v490 = extractvalue [2 x i64] %v489, 0
  %v492 = extractvalue [2 x i64] %v489, 1
  %v494 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %ones_v253, 2
  %v689 = mul i64 %v308, %v490
  %v690 = add i64 %v494, %v689
  %v691 = mul i64 %v309, %v492
  %v692 = add i64 %v690, %v691
  %v501 = getelementptr double, ptr %v488, i64 %v692
  %v502 = load double, ptr %v501, align 8
  %v312 = fadd double %v487, %v502
  %v503 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 1
  %v504 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 4
  %v505 = extractvalue [2 x i64] %v504, 0
  %v507 = extractvalue [2 x i64] %v504, 1
  %v509 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, 2
  %v693 = mul i64 %v308, %v505
  %v694 = add i64 %v509, %v693
  %v695 = mul i64 0, %v507
  %v696 = add i64 %v694, %v695
  %v516 = getelementptr double, ptr %v503, i64 %v696
  store double %v312, ptr %v516, align 8
  %v735 = add i64 %iv_v683, 1
  br label %for_op_header_block48v1

entry_split_block47v1:                            ; preds = %for_op_header_block48v1
  %v738 = add i64 %iv_v684, 1
  br label %for_op_header_block50v1

entry_split_split_split_block49v1:                ; preds = %for_op_header_block50v1
  store { ptr, ptr, i64, [2 x i64], [2 x i64] } %zeros_v291, ptr %1, align 8
  ret void
}

declare ptr @malloc(i64)
