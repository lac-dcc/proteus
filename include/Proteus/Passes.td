include "mlir/Pass/PassBase.td"

def AddProbeCallsPass : Pass<"add-probe-calls", "mlir::func::FuncOp"> {
  let summary = "Plants probe.observe/probe.report on proteus.lattice-annotated results";
  let dependentDialects = ["mlir::probe::ProbeDialect"];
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
