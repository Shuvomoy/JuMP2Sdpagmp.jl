using Test
using JuMP2Sdpagmp: SDPAGMPOptions, write_param_sdpa

# Extract the first whitespace-delimited token from each non-blank line.
# The 2009 sdpa_gmp binary parses params positionally by line number, so
# comparing first tokens is the right semantic check.
function _first_tokens(path)
    tokens = String[]
    for line in eachline(path)
        m = match(r"^\s*(\S+)", line)
        m === nothing && continue
        push!(tokens, m.captures[1])
    end
    return tokens
end

@testset "options: defaults match bundled param.sdpa" begin
    tmp = tempname() * ".sdpa"
    write_param_sdpa(SDPAGMPOptions(), tmp)

    fixture = joinpath(@__DIR__, "fixtures", "param.sdpa")
    @test isfile(fixture)

    ours = _first_tokens(tmp)
    ref  = _first_tokens(fixture)

    @test length(ref) == 11
    @test length(ours) == 11

    # Semantic equality: parse each token as Float64 and compare.
    for i in 1:11
        @test parse(Float64, ours[i]) == parse(Float64, ref[i])
    end
end

@testset "options: custom values round-trip" begin
    tmp = tempname() * ".sdpa"
    write_param_sdpa(
        SDPAGMPOptions(; precision = 512, maxIteration = 500, epsilonStar = 1.0e-50),
        tmp,
    )

    tokens = _first_tokens(tmp)
    @test length(tokens) == 11
    @test parse(Int, tokens[1]) == 500                # maxIteration
    @test parse(Float64, tokens[2]) == 1.0e-50        # epsilonStar
    @test parse(Int, tokens[end]) == 512              # precision
end

@testset "options: validation throws ArgumentError" begin
    dummy = tempname() * ".sdpa"

    @test_throws ArgumentError write_param_sdpa(
        SDPAGMPOptions(; omegaStar = 0.5), dummy
    )
    @test_throws ArgumentError write_param_sdpa(
        SDPAGMPOptions(; precision = 32), dummy
    )
    @test_throws ArgumentError write_param_sdpa(
        SDPAGMPOptions(; betaStar = 0.3, betaBar = 0.05), dummy
    )
    @test_throws ArgumentError write_param_sdpa(
        SDPAGMPOptions(; maxIteration = 0), dummy
    )
    @test_throws ArgumentError write_param_sdpa(
        SDPAGMPOptions(; lowerBound = 1.0, upperBound = -1.0), dummy
    )
    @test_throws ArgumentError write_param_sdpa(
        SDPAGMPOptions(; gammaStar = 1.5), dummy
    )
    @test_throws ArgumentError write_param_sdpa(
        SDPAGMPOptions(; epsilonStar = 0.0), dummy
    )
end

@testset "options: defaults construct cleanly" begin
    opts = SDPAGMPOptions()
    @test opts.maxIteration == 200
    @test opts.precision == 200
    @test opts.omegaStar == 2.0
end
