// RUN: proteus-opt --spa-analysis="lattice-dump=true pass-stage=forward" %s | FileCheck %s --check-prefix=FORWARD
// RUN: proteus-opt --spa-analysis="lattice-dump=true pass-stage=lateral" %s | FileCheck %s --check-prefix=LATERAL
// RUN: proteus-opt --spa-analysis="lattice-dump=true pass-stage=backward" %s | FileCheck %s --check-prefix=BACKWARD

// FORWARD-LABEL: func.func @transposed_matmul
// LATERAL-LABEL: func.func @transposed_matmul
// BACKWARD-LABEL: func.func @transposed_matmul
func.func @transposed_matmul(
    // LATERAL: {proteus.lattice = [{size = 5 : i64, words = array<i64: 21>}, {size = 3 : i64, words = array<i64: 5>}]}
    // BACKWARD: {proteus.lattice = [{size = 5 : i64, words = array<i64: 21>}, {size = 3 : i64, words = array<i64: 1>}]}
    %lhs : tensor<5x3xf32> {proteus.lattice = [{size = 5 : i64, words = array<i64: 31>}, {size = 3 : i64, words = array<i64: 5>}]},
    // LATERAL: {proteus.lattice = [{size = 4 : i64, words = array<i64: 13>}, {size = 5 : i64, words = array<i64: 21>}]}
    // BACKWARD: {proteus.lattice = [{size = 4 : i64, words = array<i64: 5>}, {size = 5 : i64, words = array<i64: 21>}]}
    %rhs : tensor<4x5xf32> {proteus.lattice = [{size = 4 : i64, words = array<i64: 13>}, {size = 5 : i64, words = array<i64: 21>}]},
    %init : tensor<3x4xf32> {proteus.lattice = [{size = 3 : i64, words = array<i64: 0>}, {size = 4 : i64, words = array<i64: 0>}]}
) -> tensor<3x4xf32> {
  // FORWARD: linalg.matmul {{.*}}proteus.lattice = [{size = 3 : i64, words = array<i64: 1>}, {size = 4 : i64, words = array<i64: 5>}]
  %0 = linalg.matmul indexing_maps = [affine_map<(m, n, k) -> (k, m)>,
                     affine_map<(m, n, k) -> (n, k)>,
                     affine_map<(m, n, k) -> (m, n)>] {
    proteus.lattice = [{size = 3 : i64, words = array<i64: 3>}, {size = 4 : i64, words = array<i64: 7>}]
  } ins(%lhs, %rhs : tensor<5x3xf32>, tensor<4x5xf32>) outs(%init : tensor<3x4xf32>) -> tensor<3x4xf32>
  return %0 : tensor<3x4xf32>
}
