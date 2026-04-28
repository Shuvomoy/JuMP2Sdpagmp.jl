using Test
using JuMP2Sdpagmp

@testset "JuMP2Sdpagmp" begin
    @testset "module loads" begin
        @test isdefined(JuMP2Sdpagmp, :export_datsparse_generic)
        @test isdefined(JuMP2Sdpagmp, :parse_sdpa_out)
        @test isdefined(JuMP2Sdpagmp, :SDPAGMPOptions)
        @test isdefined(JuMP2Sdpagmp, :write_param_sdpa)
        @test isdefined(JuMP2Sdpagmp, :VarRefG)
        @test isdefined(JuMP2Sdpagmp, :PSDEntryG)
        @test isdefined(JuMP2Sdpagmp, :LPEntryG)
        @test isdefined(JuMP2Sdpagmp, :FreeSplitG)
    end

    include("test_options.jl")
    include("test_binary.jl")
    include("test_binary_smoke.jl")
    include("test_parser.jl")
    include("test_exporter_roundtrip.jl")
    include("test_end_to_end.jl")
end
