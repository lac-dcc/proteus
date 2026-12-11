#pragma once

#include "mlir/Pass/Pass.h"

namespace proteus {

#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "Proteus/Passes.h.inc"

} // namespace proteus
