using Test
using JuMP
using JuMP2Sdpagmp
using JuMP2Sdpagmp: export_datsparse_generic,
                     VarRefG, PSDEntryG, LPEntryG, FreeSplitG,
                     _to_moi_model,
                     with_unique_names, build_name_to_moi, resolve_varref_g
import MathOptInterface as MOI

@testset "bridge: JuMP → MOF → MOI → exporter round-trip" begin
    m = Model()
    @variable(m, X[1:3, 1:3], PSD)
    @variable(m, y >= 0)
    @constraint(m, sum(X[i, i] for i in 1:3) + y == 5)
    @objective(m, Min, 0)

    workdir = mktempdir()
    mof_path   = joinpath(workdir, "problem.mof.json")
    dat_s_path = joinpath(workdir, "problem.dat-s")

    with_unique_names(m) do jumpref_to_name
        JuMP.write_to_file(m, mof_path)
        moi_src = _to_moi_model(mof_path)
        name_to_moi = build_name_to_moi(moi_src)

        varrefs, blockstruct, n_eq = export_datsparse_generic(moi_src, dat_s_path)

        # Structural assertions: one 3×3 PSD block, one 1-element LP block
        @test blockstruct == [3, -1]
        @test length(varrefs) == 7   # 6 upper-triangle X entries + 1 scalar y
        @test n_eq == 1              # tr(X) + y = 5

        # y → LPEntryG(1)
        y_ref = resolve_varref_g(y, jumpref_to_name, name_to_moi, varrefs)
        @test y_ref isa LPEntryG
        @test y_ref.lp_pos == 1

        # X[i,j] → PSDEntryG(1, i, j) for upper-triangle entries
        X11 = resolve_varref_g(X[1, 1], jumpref_to_name, name_to_moi, varrefs)
        @test X11 isa PSDEntryG
        @test (X11.block_idx, X11.row, X11.col) == (1, 1, 1)

        X33 = resolve_varref_g(X[3, 3], jumpref_to_name, name_to_moi, varrefs)
        @test X33 isa PSDEntryG
        @test (X33.block_idx, X33.row, X33.col) == (1, 3, 3)

        X23 = resolve_varref_g(X[2, 3], jumpref_to_name, name_to_moi, varrefs)
        @test X23 isa PSDEntryG
        @test (X23.block_idx, X23.row, X23.col) == (1, 2, 3)

        # Symmetric entry: X[3,2] is the same VariableRef as X[2,3] in a PSD
        # container, so resolves to the same VarRefG.
        X32 = resolve_varref_g(X[3, 2], jumpref_to_name, name_to_moi, varrefs)
        @test X32 === X23
    end

    # .dat-s file should have been written
    @test isfile(dat_s_path)
end

@testset "bridge: duplicate names detected up front" begin
    m = Model()
    @variable(m, a)
    @variable(m, b)
    JuMP.set_name(a, "dup")
    JuMP.set_name(b, "dup")
    @test_throws ArgumentError with_unique_names(m) do _
        error("should have thrown before reaching the callback body")
    end
end

@testset "bridge: blank names synthesized, then restored" begin
    m = Model()
    v = @variable(m)       # anonymous → JuMP.name(v) == ""
    @test JuMP.name(v) == ""

    captured = Ref("")
    with_unique_names(m) do jumpref_to_name
        captured[] = jumpref_to_name[v]
    end
    @test startswith(captured[], "_autov_")
    @test JuMP.name(v) == ""   # restored
end

@testset "bridge: names restored even on callback exception" begin
    m = Model()
    @variable(m, x, base_name = "xxx")
    @test JuMP.name(x) == "xxx"
    try
        with_unique_names(m) do _
            error("simulated failure")
        end
    catch
        # expected
    end
    @test JuMP.name(x) == "xxx"   # restored
end

@testset "bridge: resolve_varref_g error paths" begin
    m = Model()
    @variable(m, a >= 0)
    @variable(m, b >= 0)
    @constraint(m, a + b == 1)

    workdir = mktempdir()
    mof_path   = joinpath(workdir, "problem.mof.json")
    dat_s_path = joinpath(workdir, "problem.dat-s")

    with_unique_names(m) do jumpref_to_name
        JuMP.write_to_file(m, mof_path)
        moi_src = _to_moi_model(mof_path)
        name_to_moi = build_name_to_moi(moi_src)
        varrefs, _, _ = export_datsparse_generic(moi_src, dat_s_path)

        # Inject a bogus name for `a` — name_to_moi can't resolve it.
        mangled = copy(jumpref_to_name)
        mangled[a] = "does_not_exist_in_model"
        @test_throws ArgumentError resolve_varref_g(a, mangled, name_to_moi, varrefs)

        # VariableRef not in jumpref_to_name at all.
        bogus_m = Model()
        @variable(bogus_m, q)
        @test_throws ArgumentError resolve_varref_g(q, jumpref_to_name, name_to_moi, varrefs)
    end
end

@testset "exporter: rejects quadratic / unsupported objectives" begin
    # Quadratic objective — SDPA-sparse can't encode it.
    m = Model()
    @variable(m, x[1:2] >= 0)
    @constraint(m, sum(x) == 1)
    @objective(m, Min, x[1]^2 + x[2]^2)

    workdir = mktempdir()
    mof_path = joinpath(workdir, "problem.mof.json")

    JuMP.write_to_file(m, mof_path)
    moi_src = _to_moi_model(mof_path)

    @test_throws ArgumentError export_datsparse_generic(
        moi_src, joinpath(workdir, "problem.dat-s"),
    )

    # End-to-end: optimize_via_JuMP2Sdpagmp surfaces the same error.
    m2 = Model()
    @variable(m2, X[1:3, 1:3], PSD)
    for i in 1:3
        @constraint(m2, X[i, i] == 1)
    end
    y = vec(X)
    @objective(m2, Min, 0.5 * y' * y)
    e2e_workdir = mktempdir()
    @test_throws ArgumentError optimize_via_JuMP2Sdpagmp(
        m2; precision = 200, work_dir = e2e_workdir,
    )
end

@testset "exporter: FEASIBILITY_SENSE (no @objective) is accepted" begin
    # A model with no objective set should produce F_0 = 0 without throwing.
    m = Model()
    @variable(m, X[1:2, 1:2], PSD)
    @constraint(m, X[1, 1] == 1)
    @constraint(m, X[2, 2] == 1)
    # Note: no @objective call → sense stays FEASIBILITY_SENSE.

    workdir = mktempdir()
    mof_path = joinpath(workdir, "problem.mof.json")
    JuMP.write_to_file(m, mof_path)
    moi_src = _to_moi_model(mof_path)
    varrefs, blockstruct, _ = export_datsparse_generic(
        moi_src, joinpath(workdir, "problem.dat-s"),
    )
    @test blockstruct == [2]
    @test length(varrefs) == 3
end

@testset "exporter: rejects nonzero variable lower bound" begin
    # x ≥ 5 is silently downgraded to x ≥ 0 in the old code (only a @warn);
    # combined with x + y == 5, min x, the pipeline returned x ≈ 0, which is
    # the optimum of the wrong problem. Reject up front instead.
    m = Model()
    @variable(m, x >= 5)
    @variable(m, y >= 0)
    @constraint(m, x + y == 5)
    @objective(m, Min, x)

    workdir = mktempdir()
    mof_path   = joinpath(workdir, "problem.mof.json")
    dat_s_path = joinpath(workdir, "problem.dat-s")

    with_unique_names(m) do _
        JuMP.write_to_file(m, mof_path)
        moi_src = _to_moi_model(mof_path)
        @test_throws ArgumentError export_datsparse_generic(moi_src, dat_s_path)
    end
end

@testset "exporter: rejects models with no equality constraints (mDim = 0)" begin
    # sdpa_gmp's .out omits `xVec =` when mDim = 0, which crashes the parser
    # downstream. Reject before invoking the binary.
    m = Model()
    @variable(m, x >= 0)
    @objective(m, Min, x)

    workdir = mktempdir()
    mof_path   = joinpath(workdir, "problem.mof.json")
    dat_s_path = joinpath(workdir, "problem.dat-s")

    with_unique_names(m) do _
        JuMP.write_to_file(m, mof_path)
        moi_src = _to_moi_model(mof_path)
        @test_throws ArgumentError export_datsparse_generic(moi_src, dat_s_path)
    end
end

@testset "exporter: returns objective constant as 4th tuple element" begin
    m = Model()
    @variable(m, x >= 0)
    @constraint(m, x == 1)
    @objective(m, Min, x + 7.0)

    workdir = mktempdir()
    mof_path   = joinpath(workdir, "problem.mof.json")
    dat_s_path = joinpath(workdir, "problem.dat-s")

    with_unique_names(m) do _
        JuMP.write_to_file(m, mof_path)
        moi_src = _to_moi_model(mof_path)
        result = export_datsparse_generic(moi_src, dat_s_path)
        @test length(result) == 4
        _, _, _, obj_constant = result
        @test obj_constant == 7.0
    end
end

@testset "exporter: rejects inconsistent dependent equalities" begin
    # x = 0 alongside 2x = 1 has rank 1 but RHS [0, 1]. The QR drop will
    # discard one of the two rows; either way the kept row is inconsistent
    # with the dropped one. Old code only warned when the *dropped* row had
    # nonzero RHS — and would silently produce x = 0.5 from the kept row.
    m = Model()
    @variable(m, x)
    @constraint(m, x == 0)
    @constraint(m, 2x == 1)
    @objective(m, Min, 0)

    workdir = mktempdir()
    mof_path   = joinpath(workdir, "problem.mof.json")
    dat_s_path = joinpath(workdir, "problem.dat-s")

    with_unique_names(m) do _
        JuMP.write_to_file(m, mof_path)
        moi_src = _to_moi_model(mof_path)
        @test_throws ArgumentError export_datsparse_generic(moi_src, dat_s_path)
    end
end

@testset "exporter: accepts consistent dependent equalities" begin
    # x + y = 1 and 2x + 2y = 2 are the same constraint. Rank-deficient drop
    # should fire (n_eq goes from 2 to 1) but the consistency check must NOT
    # throw — both equalities are equivalent and the RHS values agree.
    m = Model()
    @variable(m, x >= 0)
    @variable(m, y >= 0)
    @constraint(m, x + y == 1)
    @constraint(m, 2x + 2y == 2)
    @objective(m, Min, 0)

    workdir = mktempdir()
    mof_path   = joinpath(workdir, "problem.mof.json")
    dat_s_path = joinpath(workdir, "problem.dat-s")

    with_unique_names(m) do _
        JuMP.write_to_file(m, mof_path)
        moi_src = _to_moi_model(mof_path)
        varrefs, blockstruct, n_eq = export_datsparse_generic(moi_src, dat_s_path)
        @test n_eq == 1
    end
end

@testset "bridge: build_name_to_moi rejects duplicate MOI names" begin
    # Construct an MOI model by hand with duplicate names to confirm the
    # reloaded-side check fires if something upstream allowed the collision.
    moi = MOI.Utilities.Model{Float64}()
    v1 = MOI.add_variable(moi)
    v2 = MOI.add_variable(moi)
    MOI.set(moi, MOI.VariableName(), v1, "dup")
    MOI.set(moi, MOI.VariableName(), v2, "dup")
    @test_throws ArgumentError build_name_to_moi(moi)
end
