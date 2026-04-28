# The full pipeline. Wires bridge + exporter + solver runner + parser +
# result into a single call.
#
#   model (JuMP)
#     ├─ with_unique_names: stamp unique names so MOF round-trip preserves identity
#     ├─ write_to_file(.mof.json)
#     ├─ _to_moi_model(.mof.json) → moi_src
#     ├─ build_name_to_moi(moi_src)
#     ├─ export_datsparse_generic(moi_src, .dat-s) → varrefs, blockstruct, n_eq
#     ├─ write_param_sdpa(opts, param.sdpa)
#     ├─ locate_sdpa_gmp_binary()
#     ├─ run_sdpa_gmp(...) → .out
#     ├─ setprecision + parse_sdpa_out → (primal_obj, dual_obj, xVec, xMat_Z, yMat_X)
#     ├─ extract_phase, parse_solver_metadata
#     ├─ sense correction (MIN_SENSE → negate)
#     ├─ primal_value loop (for every JuMP variable)
#     ├─ _reassemble loop (for every JuMP.object_dictionary entry)
#     └─ SDPAGMPResult

"""
    optimize_via_JuMP2Sdpagmp(model::JuMP.Model; kwargs...) -> SDPAGMPResult

Solve the SDP described by `model` using `sdpa_gmp` at arbitrary MPFR
precision. Returns a [`SDPAGMPResult`](@ref) that preserves the user's
JuMP variable identities so the solution can be looked up by VariableRef
or by container name.

# Exporter options (see `export_datsparse_generic`)

  - `normalize::Union{Nothing,Tuple{Int,<:Real}} = nothing` — add
    `trace(block_idx) = value` to pick a non-trivial vertex.
  - `free_reg::Real = 0.0` — ε·Σ(p+q) regularizer on free-variable splits.

# Solver options (written into `param.sdpa`)

  - `maxIteration::Int = 200`
  - `epsilonStar::Float64 = 1.0e-30`
  - `lambdaStar::Float64 = 1.0e4`
  - `omegaStar::Float64 = 2.0`
  - `lowerBound::Float64 = -1.0e5`
  - `upperBound::Float64 = 1.0e5`
  - `betaStar::Float64 = 0.1`
  - `betaBar::Float64 = 0.3`
  - `gammaStar::Float64 = 0.9`
  - `epsilonDash::Float64 = 1.0e-30`
  - `precision::Int = 200` — MPFR bits. Drives both `param.sdpa` and the
    Julia `BigFloat` precision at parse time.

# Runtime options

  - `sdpa_gmp_path::Union{Nothing,AbstractString} = nothing` — explicit
    binary path; overrides the locator chain.
  - `work_dir::Union{Nothing,AbstractString} = nothing` — directory for
    `.mof.json`, `.dat-s`, `param.sdpa`, `.out`, `solver.log`. Defaults to
    the directory containing the calling Julia file, or `pwd()` when there is
    no calling file (REPL, notebook, or `julia -e`).
  - `keep_artifacts::Bool = true` — if `false` AND `work_dir` was omitted,
    generated artifact files are deleted after a successful solve. Directories
    and user-provided work_dir contents are always preserved.
  - `verbose::Bool = true` — if `true`, tee SDPA-GMP's merged stdout/stderr
    to Julia's current `stdout` while also writing `solver.log`.

# Termination

Returns an `SDPAGMPResult` for every terminating phase (including
`:infeasible`, `:no_info`, etc.). Inspect `result.phase` to detect
non-optimal outcomes. Throws on subprocess failure or invalid inputs.
"""
function optimize_via_JuMP2Sdpagmp(
    model :: JuMP.Model;
    # exporter options
    normalize      :: Union{Nothing, Tuple{Int, <:Real}} = nothing,
    free_reg       :: Real    = 0.0,
    # param.sdpa options
    maxIteration   :: Int     = 200,
    epsilonStar    :: Float64 = 1.0e-30,
    lambdaStar     :: Float64 = 1.0e4,
    omegaStar      :: Float64 = 2.0,
    lowerBound     :: Float64 = -1.0e5,
    upperBound     :: Float64 = 1.0e5,
    betaStar       :: Float64 = 0.1,
    betaBar        :: Float64 = 0.3,
    gammaStar      :: Float64 = 0.9,
    epsilonDash    :: Float64 = 1.0e-30,
    precision      :: Int     = 200,
    # runtime options
    sdpa_gmp_path  :: Union{Nothing, AbstractString} = nothing,
    work_dir       :: Union{Nothing, AbstractString} = nothing,
    keep_artifacts :: Bool    = true,
    verbose        :: Bool    = true,
)
    # 1. Resolve the working directory.
    workdir = _resolve_artifact_dir(work_dir)
    cleanup_on_success = (!keep_artifacts) && (work_dir === nothing)

    mof_path   = joinpath(workdir, "problem.mof.json")
    dats_path  = joinpath(workdir, "problem.dat-s")
    param_path = joinpath(workdir, "param.sdpa")
    out_path   = joinpath(workdir, "problem.out")
    log_path   = joinpath(workdir, "solver.log")
    generated_artifacts = (mof_path, dats_path, param_path, out_path, log_path)

    try
        return with_unique_names(model) do jumpref_to_name
            # 2. Write MOF and reload as MOI model.
            JuMP.write_to_file(model, mof_path)
            moi_src = _to_moi_model(mof_path)
            sense = MOI.get(moi_src, MOI.ObjectiveSense())
            name_to_moi = build_name_to_moi(moi_src)

            # 3. Export .dat-s.
            varrefs, blockstruct, _, obj_constant = export_datsparse_generic(
                moi_src, dats_path;
                normalize = normalize,
                free_reg  = free_reg,
            )

            # 4. Write param.sdpa.
            opts = SDPAGMPOptions(
                maxIteration = maxIteration,
                epsilonStar  = epsilonStar,
                lambdaStar   = lambdaStar,
                omegaStar    = omegaStar,
                lowerBound   = lowerBound,
                upperBound   = upperBound,
                betaStar     = betaStar,
                betaBar      = betaBar,
                gammaStar    = gammaStar,
                epsilonDash  = epsilonDash,
                precision    = precision,
            )
            write_param_sdpa(opts, param_path)

            # 5. Locate binary and run.
            binary = locate_sdpa_gmp_binary(; explicit_path = sdpa_gmp_path)
            run_sdpa_gmp(binary, dats_path, out_path, param_path;
                         stdout_log = log_path,
                         tee_to_stdout = verbose)

            # 6. Parse output at requested precision. setprecision(BigFloat, bits)
            #    with a do-block restores the previous precision on exit.
            raw_primal, raw_dual, xVec, xMat_Z, yMat_X =
                setprecision(BigFloat, precision) do
                    parse_sdpa_out(out_path, blockstruct)
                end
            phase = extract_phase(out_path)
            solver_info = parse_solver_metadata(out_path)

            # 7. Sense correction. The exporter negates F_0 under MIN_SENSE,
            #    so SDPA's reported primal is the negation of the user's min.
            #    The objective constant is added back identically for both
            #    senses (min ⟨C,X⟩ + c and max ⟨C,X⟩ + c both add c).
            primal_obj = (sense == MOI.MIN_SENSE ? -raw_primal : raw_primal) + obj_constant
            dual_obj   = (sense == MOI.MIN_SENSE ? -raw_dual   : raw_dual)   + obj_constant

            # 8. Reconstruct per-VariableRef primal values.
            scalar_values = Dict{JuMP.VariableRef, BigFloat}()
            for v in JuMP.all_variables(model)
                ref = resolve_varref_g(v, jumpref_to_name, name_to_moi, varrefs)
                scalar_values[v] = primal_value(ref, yMat_X, blockstruct)
            end

            # 9. Reassemble containers from object_dictionary.
            container_values = Dict{Symbol, Any}()
            for (sym, obj) in JuMP.object_dictionary(model)
                reassembled = _reassemble(obj, scalar_values)
                reassembled === nothing || (container_values[sym] = reassembled)
            end

            # 10. Pack it all up.
            return SDPAGMPResult(
                phase, sense, precision,
                primal_obj, dual_obj, raw_primal, raw_dual,
                xVec, xMat_Z, yMat_X,
                blockstruct, varrefs, scalar_values, container_values,
                solver_info, workdir,
            )
        end
    catch
        if cleanup_on_success
            # Hold on to the artifact dir so the user can diagnose.
            @error "optimize_via_JuMP2Sdpagmp failed; artifacts preserved at $workdir"
            cleanup_on_success = false
        end
        rethrow()
    finally
        cleanup_on_success && _cleanup_generated_artifacts(generated_artifacts)
    end
end

function _resolve_artifact_dir(work_dir::Union{Nothing, AbstractString})
    workdir = work_dir === nothing ? _default_artifact_dir() : abspath(String(work_dir))
    mkpath(workdir)
    return workdir
end

function _default_artifact_dir()
    source = Base.source_path()
    if source !== nothing && !isempty(source)
        return dirname(abspath(source))
    end
    if !isempty(PROGRAM_FILE) && isfile(PROGRAM_FILE)
        return dirname(abspath(PROGRAM_FILE))
    end
    return pwd()
end

function _cleanup_generated_artifacts(paths)
    for path in paths
        isfile(path) && rm(path; force = true)
    end
    return nothing
end
