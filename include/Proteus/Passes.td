include "mlir/Pass/PassBase.td"

def AddProbeCallsPass : Pass<"add-probe-calls", "mlir::func::FuncOp"> {
  let summary = "Plants probe.observe/probe.report on proteus.lattice-annotated results";
  let dependentDialects = ["mlir::probe::ProbeDialect"];
}

def SparsityPropagationAnalysis : Pass<"spa-analysis", "mlir::func::FuncOp"> {
  let summary = "Tensor Slice Sparsity Propagation Analysis";
  let options = [
    Option<"latticeDump", "lattice-dump", "bool", "false",
           "Debug utility for showcasing lattices on results.">,
    Option<"stateDump", "state-dump", "bool", "false",
           "Debug utility for showcasing DenseMap Lattice state.">,
    Option<"printZeros", "print-zeros", "bool", "false",
           "Print a per-value zero-count table after analysis.">,
    Option<"passStage", "pass-stage", "std::string", "\"backward\"",
           "Stop after this pass: seed, forward, lateral, backward.">,
    Option<"timePasses", "time-passes", "bool", "false",
           "Print a per-pass timing breakdown (Seed/Forward/Lateral/Backward) after analysis.">,
    Option<"seedLattice", "seed-lattice", "std::string", "\"\"",
           "Raw `proteus.lattice` ArrayAttr text (the same syntax produced by "
           "lattice-dump=true) to seed onto the entry block's argument 0, "
           "overriding any attribute already present and the fully-dense default.">
  ];
}

def SparsityRewritePass : Pass<"spa-rewrite", "mlir::func::FuncOp"> {
  let summary = "Rewrites proteus.lattice annotated ops to exploit proven sparsity";
  let options = [
    Option<"target", "target", "std::string", "\"scf\"",
           "Rewrite target between linalg or scf (default).">,
    Option<"countRewrites", "count-rewrites", "bool", "false",
           "Print, per rewrite rule, how many ops it rewrote in this func.">,
    Option<"timeRewrite", "time-rewrite", "bool", "false",
           "Print a timing breakdown for the rewrite pass.">
  ];
}
