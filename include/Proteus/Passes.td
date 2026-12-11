include "mlir/Pass/PassBase.td"

def AddProbeCallsPass : Pass<"add-probe-calls", "mlir::func::FuncOp"> {
  let summary = "Plants probe.observe/probe.report on proteus.lattice-annotated results";
  let dependentDialects = ["mlir::probe::ProbeDialect"];
}
