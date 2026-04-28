"""
    JuMP2Sdpagmp

High-precision SDP solver pipeline: JuMP → `.mof.json` → `.dat-s` → `sdpa_gmp`
→ `BigFloat` solution keyed by the original JuMP variables.

User-facing entry point: [`optimize_via_JuMP2Sdpagmp`](@ref) — see its
docstring for kwargs and the [`SDPAGMPResult`](@ref) it returns. Binary
discovery and lazy build are handled by `locate_sdpa_gmp_binary` and
`ensure_built` (see `binary.jl` and `build_from_tarball.jl`).

For low-level / manual workflows, the exporter (`export_datsparse_generic`),
parser (`parse_sdpa_out`), parameter writer (`write_param_sdpa` /
`SDPAGMPOptions`), and bridge helpers are also exported.
"""
module JuMP2Sdpagmp

using MathOptInterface
using LinearAlgebra
using Printf
using Dates
using Scratch: @get_scratch!
import JuMP

const MOI = MathOptInterface

include("exporter.jl")
include("parser.jl")
include("options.jl")
include("build_from_tarball.jl")  # defines ensure_built(); binary.jl calls it
include("binary.jl")
include("solver_runner.jl")
include("bridge.jl")
include("result.jl")
include("entrypoint.jl")

export optimize_via_JuMP2Sdpagmp, SDPAGMPResult
export SDPAGMPOptions, write_param_sdpa
export export_datsparse_generic, parse_sdpa_out
export VarRefG, PSDEntryG, LPEntryG, FreeSplitG

end # module JuMP2Sdpagmp
