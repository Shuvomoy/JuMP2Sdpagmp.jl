# Solver parameters for the 2009 `sdpa_gmp` binary. The binary reads these
# from a plain-text file with a rigid line order — the integer/float on each
# line is parsed positionally, the rest of the line is a descriptive comment
# it ignores. `write_param_sdpa` emits that exact layout.

"""
    SDPAGMPOptions(; kwargs...)

Kwarg-struct mirroring the `param.sdpa` fields that the 2009 `sdpa_gmp`
binary parses line-by-line. `precision` is the MPFR bit width for all
internal arithmetic: 200 bits ≈ 60 decimal digits, 600 bits ≈ 180 digits.

Defaults match the bundled `param.sdpa` from `sdpa-gmp-7.1.3`.

See also [`write_param_sdpa`](@ref).
"""
Base.@kwdef struct SDPAGMPOptions
    maxIteration :: Int     = 200
    epsilonStar  :: Float64 = 1.0e-30
    lambdaStar   :: Float64 = 1.0e4
    omegaStar    :: Float64 = 2.0
    lowerBound   :: Float64 = -1.0e5
    upperBound   :: Float64 = 1.0e5
    betaStar     :: Float64 = 0.1
    betaBar      :: Float64 = 0.3
    gammaStar    :: Float64 = 0.9
    epsilonDash  :: Float64 = 1.0e-30
    precision    :: Int     = 200
end

function _validate_options(o::SDPAGMPOptions)
    o.maxIteration > 0 ||
        throw(ArgumentError("maxIteration must be positive, got $(o.maxIteration)"))
    o.epsilonStar > 0 ||
        throw(ArgumentError("epsilonStar must be > 0, got $(o.epsilonStar)"))
    o.lambdaStar > 0 ||
        throw(ArgumentError("lambdaStar must be > 0, got $(o.lambdaStar)"))
    o.omegaStar > 1 ||
        throw(ArgumentError("omegaStar must be > 1, got $(o.omegaStar)"))
    o.lowerBound < o.upperBound ||
        throw(ArgumentError("lowerBound ($(o.lowerBound)) must be < upperBound ($(o.upperBound))"))
    (0 <= o.betaStar < 1) ||
        throw(ArgumentError("betaStar must be in [0, 1), got $(o.betaStar)"))
    (0 <= o.betaBar < 1) ||
        throw(ArgumentError("betaBar must be in [0, 1), got $(o.betaBar)"))
    o.betaStar <= o.betaBar ||
        throw(ArgumentError("betaStar ($(o.betaStar)) must be ≤ betaBar ($(o.betaBar))"))
    (0 < o.gammaStar < 1) ||
        throw(ArgumentError("gammaStar must be in (0, 1), got $(o.gammaStar)"))
    o.epsilonDash > 0 ||
        throw(ArgumentError("epsilonDash must be > 0, got $(o.epsilonDash)"))
    o.precision >= 64 ||
        throw(ArgumentError("precision must be ≥ 64 bits, got $(o.precision)"))
    return nothing
end

# Julia's `string(::Float64)` emits e.g. "1.0e-30", "10000.0", "2.0" — all
# parseable by the 2009 binary's `fscanf("%lf", ...)`. The bundled param.sdpa
# uses uppercase E, but the scanf format is case-insensitive so lowercase is
# equivalent. We don't try to match the bundled whitespace exactly.
_fmt(x::AbstractFloat) = string(x)

"""
    write_param_sdpa(opts::SDPAGMPOptions, path::AbstractString) → path

Write `opts` to a `param.sdpa` file in the exact 11-line order the `sdpa_gmp`
binary requires. Validates invariants before writing; throws `ArgumentError`
on violation (the binary itself silently produces garbage on bad input).
"""
function write_param_sdpa(opts::SDPAGMPOptions, path::AbstractString)
    _validate_options(opts)
    open(path, "w") do io
        println(io, opts.maxIteration,     "\tunsigned int maxIteration;")
        println(io, _fmt(opts.epsilonStar), "\tdouble 0.0 < epsilonStar;")
        println(io, _fmt(opts.lambdaStar),  "\tdouble 0.0 < lambdaStar;")
        println(io, _fmt(opts.omegaStar),   "\tdouble 1.0 < omegaStar;")
        println(io, _fmt(opts.lowerBound),  "\tdouble lowerBound;")
        println(io, _fmt(opts.upperBound),  "\tdouble upperBound;")
        println(io, _fmt(opts.betaStar),    "\tdouble 0.0 <= betaStar <  1.0;")
        println(io, _fmt(opts.betaBar),     "\tdouble 0.0 <= betaBar  <  1.0, betaStar <= betaBar;")
        println(io, _fmt(opts.gammaStar),   "\tdouble 0.0 < gammaStar  <  1.0;")
        println(io, _fmt(opts.epsilonDash), "\tdouble 0.0 < epsilonDash;")
        println(io, opts.precision,         "\tprecision")
    end
    return path
end
