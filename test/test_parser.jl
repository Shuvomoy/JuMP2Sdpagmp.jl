using Test
using JuMP2Sdpagmp: parse_sdpa_out

# Minimal valid `.out` body for blockstruct = [2] (one 2x2 PSD block). Used
# as a template — tests strip the line they want to be missing.
const _PARSER_OUT_TEMPLATE = """
objValPrimal = 1.0
objValDual = 1.0
xVec =
{1.0}
xMat =
{{{2.0,0.0},{0.0,2.0}}}
yMat =
{{{0.5,0.0},{0.0,0.5}}}
"""

function _write_out_without(line_prefix)
    body = join(
        (l for l in split(_PARSER_OUT_TEMPLATE, '\n') if !startswith(strip(l), line_prefix)),
        '\n',
    )
    tmp = tempname() * ".out"
    write(tmp, body)
    return tmp
end

@testset "parser: missing objValPrimal throws" begin
    tmp = _write_out_without("objValPrimal")
    @test_throws ErrorException parse_sdpa_out(tmp, [2])
end

@testset "parser: missing objValDual throws" begin
    tmp = _write_out_without("objValDual")
    @test_throws ErrorException parse_sdpa_out(tmp, [2])
end

@testset "parser: complete .out parses cleanly" begin
    tmp = tempname() * ".out"
    write(tmp, _PARSER_OUT_TEMPLATE)
    primalobj, dualobj, xVec, xMat, yMat = parse_sdpa_out(tmp, [2])
    @test primalobj == BigFloat("1.0")
    @test dualobj   == BigFloat("1.0")
    @test xVec      == [BigFloat("1.0")]
    @test size(xMat[1]) == (2, 2)
    @test size(yMat[1]) == (2, 2)
end
