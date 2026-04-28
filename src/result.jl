# The `SDPAGMPResult` struct returned by `optimize_via_JuMP2Sdpagmp`.
#
# Three indexing overloads let the user pull values back in the shape they
# wrote the model in:
#
#   r[v]          → BigFloat            (v is a JuMP.VariableRef)
#   r[arr]        → array of BigFloat   (arr is a collection of VariableRefs)
#   r[:X]         → container of BigFloat keyed by the JuMP binding name
#
# The container_values dict is populated for plain Array, Vector,
# LinearAlgebra.Symmetric, and JuMP.Containers.DenseAxisArray containers of
# VariableRefs. SparseAxisArrays emit a warning and are skipped in v0.1.

"""
    SDPAGMPResult

The structured return value of `optimize_via_JuMP2Sdpagmp`. All BigFloat
fields were parsed at `precision_bits` MPFR precision.

Key fields:
- `phase`: termination status (`:optimal`, `:infeasible`, `:feasible`, etc.)
- `primal_obj`, `dual_obj`: sense-corrected objective values. For a
  `MIN_SENSE` model these have already been negated relative to SDPA's
  raw report.
- `scalar_values[v]`: primal value of a specific JuMP.VariableRef.
- `container_values[:X]`: primal values of `@variable(model, X[...], ...)`,
  reassembled into the original container shape.
- `yMat_X`: the raw primal iterate blocks (matrices for PSD, vectors for LP).
- `xMat_Z`: the DUAL slack blocks (named `xMat` in SDPA's output — NOT the primal).
"""
struct SDPAGMPResult
    phase           :: Symbol
    sense           :: MOI.OptimizationSense
    precision_bits  :: Int

    primal_obj      :: BigFloat
    dual_obj        :: BigFloat
    raw_primal_obj  :: BigFloat
    raw_dual_obj    :: BigFloat

    xVec            :: Vector{BigFloat}
    xMat_Z          :: Vector{Array{BigFloat}}
    yMat_X          :: Vector{Array{BigFloat}}

    blockstruct     :: Vector{Int}
    varrefs         :: Dict{MOI.VariableIndex, VarRefG}
    scalar_values   :: Dict{JuMP.VariableRef, BigFloat}
    container_values :: Dict{Symbol, Any}

    solver_info     :: Dict{Symbol, String}
    artifact_dir    :: String
end

# --- per-VarRefG primal value extraction ---------------------------------

"""
    primal_value(ref::VarRefG, yMat_X, blockstruct) :: BigFloat

Look up the primal value of a single variable given its `VarRefG`
classification from the exporter and the parsed `yMat_X` blocks.
"""
function primal_value(ref::VarRefG, yMat_X::Vector{<:Array{BigFloat}},
                      blockstruct::Vector{Int})
    if ref isa PSDEntryG
        M = yMat_X[ref.block_idx] :: AbstractMatrix{BigFloat}
        return M[ref.row, ref.col]
    elseif ref isa LPEntryG
        @assert blockstruct[end] < 0 "LP block expected as last entry"
        lp = yMat_X[end] :: AbstractVector{BigFloat}
        return lp[ref.lp_pos]
    elseif ref isa FreeSplitG
        @assert blockstruct[end] < 0 "LP block expected as last entry"
        lp = yMat_X[end] :: AbstractVector{BigFloat}
        return lp[ref.p_lp_pos] - lp[ref.q_lp_pos]
    else
        throw(ArgumentError("unknown VarRefG subtype: $(typeof(ref))"))
    end
end

# --- container reassembly ------------------------------------------------

# Dispatched on the container type from JuMP.object_dictionary. Returns
# `nothing` for types we don't know how to reassemble (e.g., constraints
# the user named, expressions, SparseAxisArrays).

_reassemble(obj, scalar_values) = nothing   # fallback

_reassemble(v::JuMP.VariableRef, scalar_values::Dict) = scalar_values[v]

function _reassemble(arr::AbstractArray, scalar_values::Dict)
    eltype(arr) <: JuMP.VariableRef || return nothing
    result = similar(arr, BigFloat)
    for idx in eachindex(arr)
        result[idx] = scalar_values[arr[idx]]
    end
    return result
end

function _reassemble(arr::LinearAlgebra.Symmetric, scalar_values::Dict)
    eltype(arr) <: JuMP.VariableRef || return nothing
    p = parent(arr)
    M = similar(p, BigFloat)
    for j in axes(M, 2), i in axes(M, 1)
        M[i, j] = scalar_values[arr[i, j]]
    end
    return LinearAlgebra.Symmetric(M, arr.uplo == 'U' ? :U : :L)
end

function _reassemble(arr::JuMP.Containers.DenseAxisArray, scalar_values::Dict)
    eltype(arr) <: JuMP.VariableRef || return nothing
    # Operate on the underlying .data array (which has plain Int axes) and
    # rewrap with the original axis labels so user-facing indexing
    # (e.g., r[:x][:foo]) still works on non-Int axes.
    M = similar(arr.data, BigFloat)
    for I in CartesianIndices(arr.data)
        M[I] = scalar_values[arr.data[I]]
    end
    return JuMP.Containers.DenseAxisArray(M, arr.axes...)
end

function _reassemble(sp::JuMP.Containers.SparseAxisArray, scalar_values::Dict)
    @warn "SparseAxisArray container not reassembled in v0.1; use scalar_values" typeof=typeof(sp)
    return nothing
end

# --- getindex overloads --------------------------------------------------

Base.getindex(r::SDPAGMPResult, v::JuMP.VariableRef) = r.scalar_values[v]

function Base.getindex(r::SDPAGMPResult, arr::AbstractArray{<:JuMP.VariableRef})
    result = similar(arr, BigFloat)
    for idx in eachindex(arr)
        result[idx] = r.scalar_values[arr[idx]]
    end
    return result
end

function Base.getindex(r::SDPAGMPResult, arr::LinearAlgebra.Symmetric{<:JuMP.VariableRef})
    p = parent(arr)
    M = similar(p, BigFloat)
    for j in axes(M, 2), i in axes(M, 1)
        M[i, j] = r.scalar_values[arr[i, j]]
    end
    return LinearAlgebra.Symmetric(M, arr.uplo == 'U' ? :U : :L)
end

Base.getindex(r::SDPAGMPResult, name::Symbol) = r.container_values[name]

# --- show ---------------------------------------------------------------

function Base.show(io::IO, ::MIME"text/plain", r::SDPAGMPResult)
    println(io, "SDPAGMPResult")
    println(io, "  phase:        ", r.phase)
    println(io, "  sense:        ", r.sense)
    println(io, "  precision:    ", r.precision_bits, " bits")
    println(io, "  primal_obj:   ", Float64(r.primal_obj))
    println(io, "  dual_obj:     ", Float64(r.dual_obj))
    println(io, "  blockstruct:  ", r.blockstruct)
    println(io, "  scalars:      ", length(r.scalar_values), " variables")
    if !isempty(r.container_values)
        println(io, "  containers:   ", sort(collect(keys(r.container_values))))
    end
    if haskey(r.solver_info, :iteration)
        println(io, "  iterations:   ", r.solver_info[:iteration])
    end
    print(io, "  artifact_dir: ", r.artifact_dir)
end
