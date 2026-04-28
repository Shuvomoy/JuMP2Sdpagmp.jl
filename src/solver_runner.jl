# Invoke the sdpa_gmp binary and extract a few diagnostic fields from the
# resulting .out file.

"""
    run_sdpa_gmp(binary, dat_s, out, param; stdout_log=nothing, tee_to_stdout=false)

Invoke `sdpa_gmp -ds <dat_s> -o <out> -p <param>`. Blocks until the
subprocess exits; throws on non-zero exit.

If `stdout_log` is given, the child process's stdout + stderr are merged into
that file (created fresh); otherwise they're discarded. If
`tee_to_stdout=true`, that same merged stream is also written to Julia's
current `stdout` as the solver runs. Paths with spaces are passed as structured
command arguments and are supported.

Returns `out` (the path to the produced `.out` file).
"""
function run_sdpa_gmp(
    binary :: AbstractString,
    dat_s  :: AbstractString,
    out    :: AbstractString,
    param  :: AbstractString;
    stdout_log :: Union{Nothing, AbstractString} = nothing,
    tee_to_stdout :: Bool = false,
)
    isfile(binary) || throw(ArgumentError("sdpa_gmp binary not found: $binary"))
    isfile(dat_s)  || throw(ArgumentError("dat-s input not found: $dat_s"))
    isfile(param)  || throw(ArgumentError("param.sdpa not found: $param"))

    cmd = Cmd([binary, "-ds", dat_s, "-o", out, "-p", param])

    if stdout_log === nothing && !tee_to_stdout
        run(pipeline(cmd; stdout=devnull, stderr=devnull))
    else
        sinks = IO[]
        tee_to_stdout && push!(sinks, stdout)

        if stdout_log === nothing
            _run_with_tee(cmd, sinks)
        else
            open(stdout_log, "w") do log_io
                pushfirst!(sinks, log_io)
                _run_with_tee(cmd, sinks)
            end
        end
    end

    isfile(out) || error("sdpa_gmp exited 0 but did not produce $out")
    return out
end

function _run_with_tee(cmd::Cmd, sinks::Vector{IO})
    merged = Pipe()
    proc = run(pipeline(cmd; stdout=merged, stderr=merged), wait=false)
    close(merged.in)
    try
        _fanout_stream(merged, sinks)
        wait(proc)
    finally
        close(merged)
    end
    success(proc) || throw(ProcessFailedException(proc))
    return nothing
end

function _fanout_stream(src::IO, sinks::Vector{IO})
    buf = Vector{UInt8}(undef, 8192)
    while !eof(src)
        n = readbytes!(src, buf, length(buf))
        n == 0 && continue
        for sink in sinks
            write(sink, view(buf, 1:n))
            flush(sink)
        end
    end
    return nothing
end

# --- phase parsing -------------------------------------------------------

"""
    extract_phase(out_path) :: Symbol

Scan the `.out` file for `phase.value = …` and map it to a Julia Symbol:

  | SDPA tag | Returned Symbol     |
  |----------|---------------------|
  | `pdOPT`  | `:optimal`          |
  | `pdINF`  | `:infeasible`       |
  | `pdFEAS` | `:feasible`         |
  | `pFEAS`  | `:primal_feasible`  |
  | `dFEAS`  | `:dual_feasible`    |
  | `noINFO` | `:no_info`          |
  | `pUNBD`  | `:primal_unbounded` |
  | `dUNBD`  | `:dual_unbounded`   |
  | other    | `Symbol(lowercase(…))` |

Returns `:unknown` if no `phase.value` line is present.
"""
function extract_phase(out_path::AbstractString)
    isfile(out_path) || throw(ArgumentError("out file not found: $out_path"))
    for line in eachline(out_path)
        m = match(r"^\s*phase\.value\s*=\s*(\S+)", line)
        m === nothing && continue
        return _phase_to_symbol(m.captures[1])
    end
    return :unknown
end

function _phase_to_symbol(s::AbstractString)
    s == "pdOPT"  && return :optimal
    s == "pdINF"  && return :infeasible
    s == "pdFEAS" && return :feasible
    s == "pFEAS"  && return :primal_feasible
    s == "dFEAS"  && return :dual_feasible
    s == "noINFO" && return :no_info
    s == "pUNBD"  && return :primal_unbounded
    s == "dUNBD"  && return :dual_unbounded
    return Symbol(lowercase(s))
end

# --- solver metadata -----------------------------------------------------

"""
    parse_solver_metadata(out_path) :: Dict{Symbol, String}

Extract the diagnostic scalars sdpa_gmp reports alongside the solution.
Values are kept as raw strings (preserving MPFR precision); convert via
`parse(BigFloat, s)` or `parse(Int, s)` on the caller side as needed.

Captured fields (missing keys are silently omitted):

  - `:iteration`, `:mu`, `:relative_gap`, `:gap`, `:digits`
  - `:p_feas_error`, `:d_feas_error`, `:relative_eps`
  - `:main_loop_time`, `:total_time`, `:file_read_time`
"""
function parse_solver_metadata(out_path::AbstractString)
    isfile(out_path) || throw(ArgumentError("out file not found: $out_path"))
    meta = Dict{Symbol, String}()
    patterns = (
        (:iteration,      r"^\s*Iteration\s*=\s*(\S+)"),
        (:mu,             r"^\s*mu\s*=\s*(\S+)"),
        (:relative_gap,   r"^\s*relative\s+gap\s*=\s*(\S+)"),
        (:gap,            r"^\s*gap\s*=\s*(\S+)"),
        (:digits,         r"^\s*digits\s*=\s*(\S+)"),
        (:p_feas_error,   r"^\s*p\.feas\.error\s*=\s*(\S+)"),
        (:d_feas_error,   r"^\s*d\.feas\.error\s*=\s*(\S+)"),
        (:relative_eps,   r"^\s*relative\s+eps\s*=\s*(\S+)"),
        (:main_loop_time, r"^\s*main\s+loop\s+time\s*=\s*(\S+)"),
        (:total_time,     r"^\s*total\s+time\s*=\s*(\S+)"),
        (:file_read_time, r"^\s*file\s+read\s+time\s*=\s*(\S+)"),
    )
    for line in eachline(out_path)
        for (k, pat) in patterns
            haskey(meta, k) && continue  # first hit wins
            m = match(pat, line)
            m === nothing || (meta[k] = String(m.captures[1]))
        end
    end
    return meta
end
