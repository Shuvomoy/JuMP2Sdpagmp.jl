using Test
using JuMP2Sdpagmp

const JJ = JuMP2Sdpagmp

function _write_fake_sdpa_gmp(dir::AbstractString)
    script = joinpath(dir, "fake_sdpa_gmp")
    write(script, """#!/bin/sh
out=""
while [ "\$#" -gt 0 ]; do
    if [ "\$1" = "-o" ]; then
        out="\$2"
        shift 2
        continue
    fi
    shift
done

[ -n "\$out" ] || exit 2

printf 'fake solver stdout\\n'
printf 'fake solver stderr\\n' >&2
printf 'objValPrimal = +0\\nobjValDual = +0\\nphase.value = pdOPT\\n' > "\$out"
""")
    chmod(script, 0o755)
    return script
end

@testset "binary: _is_executable" begin
    @test JJ._is_executable("/bin/sh")
    @test !JJ._is_executable("/this/path/should/not/exist/anywhere")
    # An existing non-executable regular file (Project.toml) should be rejected.
    @test !JJ._is_executable(joinpath(@__DIR__, "..", "Project.toml"))
end

@testset "binary: safety guard _assert_inside_scratch" begin
    scratch = JJ._scratch_root()
    # Inside → no throw
    @test JJ._assert_inside_scratch(joinpath(scratch, "sdpa-gmp-7.1.3"), scratch) === nothing
    @test JJ._assert_inside_scratch(scratch, scratch) === nothing
    # Outside → throws ErrorException
    @test_throws ErrorException JJ._assert_inside_scratch(dirname(JJ._DOCUMENTED_LOCAL_BINARY), scratch)
    @test_throws ErrorException JJ._assert_inside_scratch("/tmp", scratch)
end

@testset "binary: locate_sdpa_gmp_binary rejects bad explicit path" begin
    @test_throws ArgumentError JJ.locate_sdpa_gmp_binary(
        explicit_path = "/this/path/should/not/exist/anywhere",
    )
end

@testset "binary: locate_sdpa_gmp_binary honors JULIA_SDPA_GMP_PATH" begin
    old = get(ENV, "JULIA_SDPA_GMP_PATH", nothing)
    try
        ENV["JULIA_SDPA_GMP_PATH"] = "/bin/sh"  # executable, just not sdpa_gmp
        @test JJ.locate_sdpa_gmp_binary() == "/bin/sh"

        ENV["JULIA_SDPA_GMP_PATH"] = "/nonexistent/path"
        @test_throws ErrorException JJ.locate_sdpa_gmp_binary()
    finally
        if old === nothing
            delete!(ENV, "JULIA_SDPA_GMP_PATH")
        else
            ENV["JULIA_SDPA_GMP_PATH"] = old
        end
    end
end

@testset "binary: run_sdpa_gmp accepts spaced paths and tees output" begin
    scratch = mktempdir(tempdir(); prefix = "JuMP2Sdpagmp fake solver space ")
    binary = _write_fake_sdpa_gmp(scratch)
    dat_s = joinpath(scratch, "fake.dat-s")
    param = joinpath(scratch, "fake.param")
    out = joinpath(scratch, "fake.out")
    log = joinpath(scratch, "solver.log")
    captured_path = joinpath(scratch, "captured.stdout")

    write(dat_s, "fake dat-s\n")
    write(param, "fake param\n")

    open(captured_path, "w") do io
        redirect_stdout(io) do
            JJ.run_sdpa_gmp(binary, dat_s, out, param;
                            stdout_log = log,
                            tee_to_stdout = true)
        end
    end

    printed = read(captured_path, String)
    logged = read(log, String)

    @test occursin(" ", scratch)
    @test isfile(out)
    @test printed == logged
    @test occursin("fake solver stdout", printed)
    @test occursin("fake solver stderr", printed)
end

@testset "binary: locate finds documented local install or skips" begin
    # If the user's canonical install is present, the locator must find it
    # (in the absence of env/kwarg/scratch override). If not present, skip.
    local_path = JJ._DOCUMENTED_LOCAL_BINARY
    if isfile(local_path) && JJ._is_executable(local_path)
        # Clear any overrides, disable build fallback so we test just the
        # discovery side without triggering a rebuild.
        old = get(ENV, "JULIA_SDPA_GMP_PATH", nothing)
        try
            delete!(ENV, "JULIA_SDPA_GMP_PATH")
            found = JJ.locate_sdpa_gmp_binary(; allow_build = false)
            # Either the scratch build OR the documented local install is a
            # valid result. Both are real binaries.
            @test JJ._is_executable(found)
            @test found == JJ._scratch_binary() || found == local_path
        finally
            old === nothing || (ENV["JULIA_SDPA_GMP_PATH"] = old)
        end
    else
        @info "skipping: documented local install not present at $local_path"
    end
end
