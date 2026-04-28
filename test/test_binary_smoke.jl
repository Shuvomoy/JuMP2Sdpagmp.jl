using Test
using JuMP2Sdpagmp
using JuMP2Sdpagmp: run_sdpa_gmp, extract_phase, parse_solver_metadata,
                     locate_sdpa_gmp_binary,
                     SDPAGMPOptions, write_param_sdpa, parse_sdpa_out

# Try to locate a binary; if not present, skip the whole live-run testset.
_binary = try
    locate_sdpa_gmp_binary(; allow_build = false)
catch
    nothing
end

if _binary === nothing
    @info "test_binary_smoke: skipped — no sdpa_gmp binary available"
else
    @testset "binary smoke: example1.dat-s from path with spaces" begin
        scratch = mktempdir(tempdir(); prefix = "JuMP2Sdpagmp binary smoke space ")
        dat_s = joinpath(scratch, "example1.dat-s")
        param = joinpath(scratch, "param.sdpa")
        out   = joinpath(scratch, "example1.out")
        log   = joinpath(scratch, "solver.log")
        @test occursin(" ", scratch)

        # Extract the bundled example from the tarball.
        tarball = abspath(joinpath(@__DIR__, "..", "deps", "sdpa-gmp-7.1.3.tar.gz"))
        @test isfile(tarball)
        open(dat_s, "w") do io
            run(pipeline(`tar -xOf $tarball sdpa-gmp-7.1.3/example1.dat-s`; stdout=io))
        end
        @test isfile(dat_s)

        # Write a default param.sdpa.
        write_param_sdpa(SDPAGMPOptions(), param)
        @test isfile(param)

        # Run the solver.
        run_sdpa_gmp(_binary, dat_s, out, param; stdout_log = log)
        @test isfile(out)
        @test isfile(log)

        # Phase should be optimal.
        @test extract_phase(out) === :optimal

        # Parse output.
        blockstruct = [2]   # example1 has one 2x2 PSD block
        primal, dual, xVec, xMat_Z, yMat_X = parse_sdpa_out(out, blockstruct)

        @test abs(Float64(primal) - (-41.9)) < 1e-3
        @test abs(Float64(primal - dual)) < 1e-10

        # yMat_X is the primal X iterate (per the legacy-naming note in parser.jl).
        @test length(yMat_X) == 1
        @test yMat_X[1] isa Matrix{BigFloat}
        @test size(yMat_X[1]) == (2, 2)

        # Sanity-check solver metadata.
        meta = parse_solver_metadata(out)
        @test haskey(meta, :iteration)
        @test parse(Int, meta[:iteration]) > 0
        @test haskey(meta, :mu)
        @test haskey(meta, :main_loop_time)
    end

    @testset "extract_phase: missing file → throws, missing phase → :unknown" begin
        @test_throws ArgumentError extract_phase("/nonexistent/path.out")

        tmp = tempname() * ".out"
        write(tmp, "no phase line here\nanother line\n")
        @test extract_phase(tmp) === :unknown
    end
end
