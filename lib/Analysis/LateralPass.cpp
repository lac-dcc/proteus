#include "Analysis/LateralPass.h"

#include "Analysis/SeedPass.h"
#include "Analysis/SparsityEngine.h"
#include "Analysis/SparsityLattice.h"

#include "mlir/IR/Value.h"
#include "llvm/ADT/TypeSwitch.h"

void proteus::LateralPass::run(mlir::Block *block, SparsityEngine &analysis) {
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

      for (mlir::Operation *user : analysis.getCandidateValue().getUsers()) {
        for (mlir::Value operand : user->getOperands()) {
          if (operand != analysis.getCandidateValue()) {
            worklist.push_back(operand);
          }
        }
      }
    }
  }
}

std::optional<proteus::SparsityLattice>
proteus::LateralPass::visit(mlir::Operation &op, SparsityEngine &analysis) {
  // Based on the mlir operation we dispatch the appropriate transfer function
  return mlir::TypeSwitch<mlir::Operation *, std::optional<SparsityLattice>>(
             &op)
      .Case<mlir::linalg::ContractionOpInterface>(
          [&](auto typedOp) { return visitOp(typedOp, analysis); })
      .Default(
          [&](mlir::Operation *defaultOp) -> std::optional<SparsityLattice> {
            if (defaultOp->getNumResults() == 0) {
              return std::nullopt;
            }
            return *analysis.getState(analysis.getCandidateValue());
          });
}

std::optional<proteus::SparsityLattice>
proteus::LateralPass::visitOp(mlir::linalg::ContractionOpInterface &op,
                              SparsityEngine &analysis) {
  auto value = analysis.getCandidateValue();
  if (op.lhs() == op.rhs() || (value != op.lhs() && value != op.rhs()))
    return std::nullopt;

  auto candidate = *analysis.getState(value);
  auto linalgOp = mlir::cast<mlir::linalg::LinalgOp>(op.getOperation());
  auto maps = linalgOp.getIndexingMapsArray();

  unsigned operand = value == op.lhs() ? 0 : 1;
  const auto *other = analysis.getState(op->getOperand(1 - operand));
  if (!other)
    return candidate;

  // Only shared reduction loops couple the two input slices.
  for (unsigned dim = 0; dim < candidate.rank(); ++dim) {
    auto expr = maps[operand].getResult(dim);
    if (maps[2].getResultPosition(expr))
      continue;
    if (auto otherDim = maps[1 - operand].getResultPosition(expr))
      candidate[dim] &= (*other)[*otherDim];
  }

  return candidate;
}

llvm::SmallVector<mlir::Value>
proteus::LateralPass::getWorklist(mlir::Block *block) {
  llvm::SmallVector<mlir::Value> worklist;

  for (auto &op : block->getOperations()) {
    if (auto contraction =
            mlir::dyn_cast<mlir::linalg::ContractionOpInterface>(&op)) {
      worklist.push_back(contraction.lhs());
      worklist.push_back(contraction.rhs());
    }
  }

  return worklist;
}
