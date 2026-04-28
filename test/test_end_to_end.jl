using Test
using JuMP
using JuMP2Sdpagmp
using LinearAlgebra: Symmetric
import MathOptInterface as MOI

# Only run if we can locate a binary (same guard as test_binary_smoke.jl).
_e2e_binary = try
    JuMP2Sdpagmp.locate_sdpa_gmp_binary(; allow_build = false)
catch
    nothing
end

if _e2e_binary === nothing
    @info "test_end_to_end: skipped — no sdpa_gmp binary available"
else
    _tmp_workdir(label) = mktempdir(tempdir(); prefix = label)

    @testset "end-to-end: min 0 s.t. tr(X) = 5, X ∈ S^13_+" begin
        m = Model()
        @variable(m, X[1:13, 1:13], PSD)
        @constraint(m, sum(X[i, i] for i in 1:13) == 5)
        @objective(m, Min, 0)

        r = optimize_via_JuMP2Sdpagmp(m; precision = 300, keep_artifacts = false,
                                      work_dir = _tmp_workdir("JuMP2Sdpagmp trace e2e "),
                                      verbose = false)

        @test r.phase in (:optimal, :feasible)
        @test r.sense === MOI.MIN_SENSE
        @test r.precision_bits == 300

        # Analytic optimum: the unique PSD matrix with tr(X)=5 minimizing the
        # analytic-center objective is (5/13)·I.
        target = BigFloat(5) / BigFloat(13)
        tol_diag = BigFloat("1e-50")    # X diagonals converge to the Schur eps
        tol_off  = BigFloat("1e-40")    # X off-diagonals similar
        tol_obj  = BigFloat("1e-25")    # objValPrimal/Dual residual tracks epsilonStar (1e-30)

        # Per-VariableRef lookup.
        @test abs(r[X[1, 1]] - target) < tol_diag
        @test abs(r[X[13, 13]] - target) < tol_diag

        # Container lookup: r[:X] is a Symmetric{BigFloat, Matrix{BigFloat}}.
        @test haskey(r.container_values, :X)
        Xsol = r[:X]
        @test Xsol isa Symmetric
        @test size(Xsol) == (13, 13)

        for i in 1:13
            @test abs(Xsol[i, i] - target) < tol_diag
        end
        for i in 1:13, j in 1:13
            i == j && continue
            @test abs(Xsol[i, j]) < tol_off
        end

        # Indexing-by-array-of-VariableRefs returns shape-matching BigFloats.
        diag_vars = [X[i, i] for i in 1:13]
        diag_vals = r[diag_vars]
        @test length(diag_vals) == 13
        @test all(abs(v - target) < tol_diag for v in diag_vals)

        # Raw fields carry SDPA's own convention; the sense-corrected fields
        # match the user's minimize objective (which is 0 here).
        @test abs(r.primal_obj) < tol_obj
        @test abs(r.primal_obj - r.dual_obj) < tol_obj

        # Solver metadata should be populated.
        @test haskey(r.solver_info, :iteration)
        @test parse(Int, r.solver_info[:iteration]) > 0
    end

    @testset "end-to-end: keep_artifacts = true preserves work_dir" begin
        m = Model()
        @variable(m, x >= 0)
        @variable(m, y >= 0)
        @constraint(m, x + y == 1)
        @objective(m, Min, x + 2y)

        user_dir = _tmp_workdir("JuMP2Sdpagmp preserved artifacts ")
        r = optimize_via_JuMP2Sdpagmp(m; work_dir = user_dir,
                                      keep_artifacts = true, verbose = false)

        @test isdir(r.artifact_dir)
        @test r.artifact_dir == user_dir
        @test isfile(joinpath(r.artifact_dir, "problem.mof.json"))
        @test isfile(joinpath(r.artifact_dir, "problem.dat-s"))
        @test isfile(joinpath(r.artifact_dir, "problem.out"))
        @test isfile(joinpath(r.artifact_dir, "param.sdpa"))
        @test isfile(joinpath(r.artifact_dir, "solver.log"))
    end

    @testset "end-to-end: default verbose tees solver log to stdout" begin
        m = Model()
        @variable(m, x >= 0)
        @constraint(m, x == 1)
        @objective(m, Min, x)

        captured_path = joinpath(mktempdir(), "captured.stdout")
        user_dir = _tmp_workdir("JuMP2Sdpagmp verbose artifacts ")
        r = open(captured_path, "w") do io
            redirect_stdout(io) do
                optimize_via_JuMP2Sdpagmp(m; work_dir = user_dir,
                                          keep_artifacts = true)
            end
        end

        printed = read(captured_path, String)
        logged = read(joinpath(r.artifact_dir, "solver.log"), String)

        @test printed == logged
        @test !isempty(printed)
    end

    @testset "end-to-end: objective constant carries through to primal_obj/dual_obj" begin
        # min x + 7 s.t. x = 1 → optimum is 8. Old code dropped the +7 with a
        # warning, returning ≈ 1 instead. Verifies B2.
        m = Model()
        @variable(m, x >= 0)
        @constraint(m, x == 1)
        @objective(m, Min, x + 7.0)

        r = optimize_via_JuMP2Sdpagmp(m; keep_artifacts = false,
                                      work_dir = _tmp_workdir("JuMP2Sdpagmp objective constant "),
                                      verbose = false)

        @test r.phase in (:optimal, :feasible)
        # Tolerance: defaults give ~1e-25 residual at 200 bits.
        @test isapprox(Float64(r.primal_obj), 8.0; atol = 1e-6)
        @test isapprox(Float64(r.dual_obj),   8.0; atol = 1e-6)
        # raw_* should still report SDPA's un-shifted objective (≈ 1).
        @test isapprox(Float64(-r.raw_primal_obj), 1.0; atol = 1e-6)
    end

    @testset "end-to-end: DenseAxisArray container reassembly" begin
        # Old code's _reassemble(::AbstractArray) called similar(arr, BigFloat),
        # which is not supported on JuMP's DenseAxisArray with non-Int axes.
        # Verifies C1.
        m = Model()
        @variable(m, x[a in [:foo, :bar]] >= 0)
        @constraint(m, x[:foo] + x[:bar] == 1)
        @objective(m, Min, x[:foo] + 2 * x[:bar])

        r = optimize_via_JuMP2Sdpagmp(m; keep_artifacts = false,
                                      work_dir = _tmp_workdir("JuMP2Sdpagmp dense axis "),
                                      verbose = false)

        @test haskey(r.container_values, :x)
        xsol = r[:x]
        @test xsol isa JuMP.Containers.DenseAxisArray
        # Cheaper to put all mass on x[:foo].
        @test isapprox(Float64(xsol[:foo]), 1.0; atol = 1e-6)
        @test isapprox(Float64(xsol[:bar]), 0.0; atol = 1e-6)
        # Axis labels preserved.
        @test collect(only(axes(xsol))) == [:foo, :bar]
    end

    @testset "end-to-end: user-provided work_dir with spaces" begin
        m = Model()
        @variable(m, X[1:2, 1:2], PSD)
        @constraint(m, X[1, 1] + X[2, 2] == 2)
        @objective(m, Min, 0)

        user_dir = _tmp_workdir("JuMP2Sdpagmp spaced work dir ")
        r = optimize_via_JuMP2Sdpagmp(m; work_dir = user_dir,
                                      keep_artifacts = false, verbose = false)

        @test occursin(" ", user_dir)
        @test r.artifact_dir == user_dir
        @test isfile(joinpath(user_dir, "problem.dat-s"))
        @test r[:X][1, 1] ≈ BigFloat(1) rtol = BigFloat("1e-40")
    end

    @testset "end-to-end: default work_dir is caller script directory" begin
        script_dir = _tmp_workdir("JuMP2Sdpagmp caller script space ")
        script = joinpath(script_dir, "caller default artifacts.jl")
        write(script, """
using JuMP
using JuMP2Sdpagmp

model = Model()
@variable(model, x >= 0)
@constraint(model, x == 1)
@objective(model, Min, x)

result = optimize_via_JuMP2Sdpagmp(model; verbose = false)
expected = dirname(abspath(@__FILE__))
result.artifact_dir == expected ||
    error("artifact_dir mismatch: " * repr(result.artifact_dir) * " != " * repr(expected))
for file in ("problem.mof.json", "problem.dat-s", "problem.out", "param.sdpa", "solver.log")
    isfile(joinpath(expected, file)) || error("missing artifact: " * file)
end
println(result.artifact_dir)
""")

        repo = abspath(joinpath(@__DIR__, ".."))
        output = read(`$(Base.julia_cmd()) --project=$repo $script`, String)
        @test last(split(chomp(output), '\n')) == script_dir
    end

    @testset "end-to-end: default keep_artifacts false removes generated files" begin
        script_dir = _tmp_workdir("JuMP2Sdpagmp cleanup script space ")
        script = joinpath(script_dir, "caller cleanup artifacts.jl")
        write(script, """
using JuMP
using JuMP2Sdpagmp

model = Model()
@variable(model, x >= 0)
@constraint(model, x == 1)
@objective(model, Min, x)

result = optimize_via_JuMP2Sdpagmp(model; keep_artifacts = false, verbose = false)
expected = dirname(abspath(@__FILE__))
result.artifact_dir == expected ||
    error("artifact_dir mismatch: " * repr(result.artifact_dir) * " != " * repr(expected))
isdir(expected) || error("caller directory was removed")
for file in ("problem.mof.json", "problem.dat-s", "problem.out", "param.sdpa", "solver.log")
    !isfile(joinpath(expected, file)) || error("artifact was not cleaned: " * file)
end
println(result.artifact_dir)
""")

        repo = abspath(joinpath(@__DIR__, ".."))
        output = read(`$(Base.julia_cmd()) --project=$repo $script`, String)
        @test last(split(chomp(output), '\n')) == script_dir
    end
end
