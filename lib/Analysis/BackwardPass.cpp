#include "Analysis/BackwardPass.h"

#include "Analysis/SparsityEngine.h"
#include "Analysis/Utilities.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "llvm/ADT/TypeSwitch.h"

void proteus::BackwardPass::run(mlir::Block *block, SparsityEngine &analysis) {
  auto worklist = getWorklist(block);

  while (!worklist.empty()) {
    analysis.setCandidateValue(worklist.pop_back_val());

    auto *current = analysis.getState(analysis.getCandidateValue());
    if (!current)
      continue;

    std::optional<SparsityLattice> joined;
    for (mlir::Operation *user : analysis.getCandidateValue().getUsers()) {
      auto candidate = visit(*user, analysis);
      if (!candidate) {
        continue;
      }
      joined = joined ? SparsityLattice::join(*joined, *candidate) : candidate;
    }

    if (!joined) {
      continue;
    }

    auto merged = SparsityLattice::meet(*current, *joined);
    if (merged != *current) {
      *current = merged;

      // TODO: We probably don't need this because changes in operands are
      // completely independent in the backward pass and also there is no loops
      // or if statements currenlty in the IR that we are working with for
      // (mlir::Operation *user : analysis.getCandidateValue().getUsers()) {
      //   for (mlir::Value operand : user->getOperands()) {
      //     if (mlir::isa<mlir::RankedTensorType>(operand.getType())) {
      //       worklist.push_back(operand);
      //     }
      //   }
      // }
    }
  }
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visit(mlir::Operation &op, SparsityEngine &analysis) {
  if (op.getNumResults() != 1) {
    return *analysis.getState(analysis.getCandidateValue());
  }

  // Based on the mlir operation we dispatch the appropriate transfer function
  return mlir::TypeSwitch<mlir::Operation *,
                          std::optional<proteus::SparsityLattice>>(&op)
      .Case<mlir::linalg::ContractionOpInterface, mlir::linalg::AddOp,
            mlir::linalg::TransposeOp, mlir::linalg::BroadcastOp,
            mlir::linalg::ConvolutionOpInterface, mlir::tensor::PadOp,
            mlir::tensor::ConcatOp, mlir::tensor::ExpandShapeOp,
            mlir::tensor::ExtractSliceOp, mlir::tensor::CollapseShapeOp>(
          [&](auto typedOp) -> std::optional<proteus::SparsityLattice> {
            return visitOp(typedOp, analysis);
          })
      .Case<mlir::linalg::AbsOp, mlir::linalg::CeilOp, mlir::linalg::FloorOp,
            mlir::linalg::NegFOp, mlir::linalg::DivOp,
            mlir::linalg::DivUnsignedOp, mlir::linalg::CopyOp,
            mlir::linalg::TanhOp, mlir::linalg::SquareOp, mlir::linalg::SqrtOp>(
          [&](auto) -> SparsityLattice {
            return visitPassthroughOp(op, analysis);
          })
      .Default(
          [&](mlir::Operation *) -> std::optional<proteus::SparsityLattice> {
            return *analysis.getState(analysis.getCandidateValue());
          });
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::linalg::ContractionOpInterface &op,
                               SparsityEngine &analysis) {
  auto candidate = *analysis.getState(analysis.getCandidateValue());
  auto linalgOp = mlir::cast<mlir::linalg::LinalgOp>(op.getOperation());
  auto maps = linalgOp.getIndexingMapsArray();

  auto *res = analysis.getState(op->getResult(0));
  if (!res)
    return candidate;

  // Only parallel dimensions unique to an input can be attributed to it.
  // A sparse output batch may originate from either input.
  for (unsigned operand = 0; operand < 2; ++operand) {
    if (analysis.getCandidateValue() != op->getOperand(operand))
      continue;

    for (unsigned dim = 0; dim < candidate.rank(); ++dim) {
      auto expr = maps[operand].getResult(dim);
      if (auto outputDim = maps[2].getResultPosition(expr)) {
        if (!maps[1 - operand].getResultPosition(expr))
          candidate[dim] &= (*res)[*outputDim];
      }
    }
  }

  return candidate;
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::linalg::AddOp &op,
                               SparsityEngine &analysis) {

  auto *res = analysis.getState(op.getResult(0));
  auto candidate = *analysis.getState(analysis.getCandidateValue());

  for (std::size_t i = 0; i < candidate.rank(); i++) {
    candidate[i] &= (*res)[i];
  }

  return candidate;
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::linalg::TransposeOp &op,
                               SparsityEngine &analysis) {

  auto *res = analysis.getState(op->getResult(0));
  auto candidate = *analysis.getState(analysis.getCandidateValue());

  llvm::ArrayRef<int64_t> perm = op.getPermutation();
  for (std::size_t i = 0; i < candidate.rank(); i++) {
    candidate[perm[i]] &= (*res)[i];
  }

  return candidate;
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::linalg::BroadcastOp &op,
                               SparsityEngine &analysis) {

  auto *res = analysis.getState(op->getResult(0));
  auto candidate = *analysis.getState(analysis.getCandidateValue());

  auto broadcastDims = op.getDimensions();
  std::size_t inputDim = 0;
  for (std::size_t i = 0; i < res->rank(); ++i) {
    if (llvm::is_contained(broadcastDims, i)) {
      continue;
    }
    candidate[inputDim++] &= (*res)[i];
  }

  return candidate;
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::tensor::PadOp &op,
                               SparsityEngine &analysis) {
  return *analysis.getState(analysis.getCandidateValue());
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::tensor::ConcatOp &op,
                               SparsityEngine &analysis) {
  return *analysis.getState(analysis.getCandidateValue());
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::linalg::ConvolutionOpInterface &op,
                               SparsityEngine &analysis) {
  auto candidate = *analysis.getState(analysis.getCandidateValue());
  if (analysis.getCandidateValue() != op.image())
    return candidate;

  auto *res = analysis.getState(op->getResult(0));
  if (!res || !analysis.getState(op.filter()))
    return candidate;

  auto axes = getConvolutionAxes(op);
  if (mlir::failed(axes))
    return candidate;

  for (const auto &axis : *axes) {
    auto &src = candidate[axis.inputDim];
    const auto &dst = (*res)[axis.outputDim];
    llvm::BitVector vec(src.size(), true);

    for (unsigned fiber = 0; fiber < dst.size(); ++fiber) {
      if (dst[fiber])
        continue;

      for (int64_t tap = 0; tap < axis.kernelSize; ++tap) {
        int64_t pos = axis.inputIndex(fiber, tap);
        if (pos >= 0 && pos < src.size())
          vec.reset(pos);
      }
    }

    src &= vec;
  }

  return candidate;
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::tensor::ExpandShapeOp &op,
                               SparsityEngine &analysis) {
  return *analysis.getState(analysis.getCandidateValue());
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::tensor::ExtractSliceOp &op,
                               SparsityEngine &analysis) {
  return *analysis.getState(analysis.getCandidateValue());
}

std::optional<proteus::SparsityLattice>
proteus::BackwardPass::visitOp(mlir::tensor::CollapseShapeOp &op,
                               SparsityEngine &analysis) {
  return *analysis.getState(analysis.getCandidateValue());
}

proteus::SparsityLattice
proteus::BackwardPass::visitPassthroughOp(mlir::Operation &op,
                                          SparsityEngine &analysis) {

  auto *src = analysis.getState(op.getOperand(0));
  auto *res = analysis.getState(op.getResult(0));

  SparsityLattice candidate = *src;

  for (std::size_t i = 0; i < res->rank(); i++) {
    candidate[i] &= (*res)[i];
  }

  return candidate;
}

llvm::SmallVector<mlir::Value>
proteus::BackwardPass::getWorklist(mlir::Block *block) {
  llvm::SmallVector<mlir::Value> worklist;

  for (auto &op : block->getOperations()) {
    if (auto dpsOp = mlir::dyn_cast<mlir::DestinationStyleOpInterface>(op)) {
      for (auto operand : dpsOp.getDpsInputs()) {
        if (mlir::isa<mlir::RankedTensorType>(operand.getType())) {
          worklist.push_back(operand);
        }
      }
    }
  }

  return worklist;
}
