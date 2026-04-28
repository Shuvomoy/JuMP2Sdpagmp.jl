# Generic MathOptInterface model → SDPA-sparse (`.dat-s`) exporter.
#
# Drop-in replacement for `mof_to_datsparse.jl` that works on ANY MOI model,
# not just ShuvoLMI. Specifically:
#
#   - Enumerates PSD blocks dynamically from `VectorOfVariables in
#     PositiveSemidefiniteConeTriangle` constraints (no hardcoded names).
#   - Pools nonneg scalars, fixed scalars, and the p/q halves of free-scalar
#     splits into a single LP block (negative blockstruct entry in SDPA-sparse).
#   - Preserves the user's `ScalarAffineFunction` objective (just maps its
#     terms into `k = 0` entries, with sign flip when the MOI sense is MIN).
#   - Optional ε·Σ(p+q) regularizer on top of the user's objective, to break
#     recession for feasibility problems (`min 0`) with free variables.
#   - Optional `trace(block_k) = value` normalization to pick a non-trivial
#     vertex when feasible.
#   - Rank-deficient row filter via pivoted QR on the constraint Jacobian
#     (drops linearly dependent equalities that would singularize SDPA's
#     Schur complement).
#
# Lives inside the JuMP2Sdpagmp module, which provides `using MathOptInterface`,
# `using LinearAlgebra`, and `const MOI = MathOptInterface` at the module level.

# --- Classification types ------------------------------------------------

abstract type VarRefG end

struct PSDEntryG <: VarRefG
    block_idx::Int   # 1..number of PSD blocks
    row::Int
    col::Int         # row ≤ col (column-major upper triangle)
end

struct LPEntryG <: VarRefG
    lp_pos::Int      # 1..lp_len
end

struct FreeSplitG <: VarRefG
    p_lp_pos::Int
    q_lp_pos::Int
end

# Accept either a MOI.ModelLike or a path to a .mof.json file.
function _to_moi_model(input)
    if input isa AbstractString
        src = MOI.FileFormats.MOF.Model()
        MOI.read_from_file(src, input)
        return src
    else
        return input
    end
end

# Within-block column-major upper-triangle position: (i, j) with i ≤ j.
_within_block_pos(i, j) = div(j * (j - 1), 2) + i

"""
    export_datsparse_generic(src, out_path; normalize=nothing, free_reg=0.0)

Convert `src` (a MOI model or a path to a `.mof.json`) to SDPA-sparse
format, writing to `out_path`.

Keyword arguments:
  - `normalize` — `nothing` or `(block_idx::Int, value::Real)`. If given, adds
    one extra equality `trace(block_idx) = value`. Helps pick a non-trivial
    vertex on feasibility problems whose analytic center is at the origin.
  - `free_reg` — coefficient ε for the additive regularization term
    `ε · Σ(p + q)` over the split-free-variable halves. Default 0 means no
    regularization. Recommended: `0.0` when the model has a nonzero MOI
    objective, `1e-3` when it's `min 0` and there exist free variables.

Returns `(varrefs, blockstruct, n_equalities, obj_constant)`. `obj_constant`
is the additive constant from a `ScalarAffineFunction` objective (zero for
a `VariableIndex` objective or when the affine function has no constant);
SDPA-sparse cannot encode it in `F_0`, so callers should add it back to the
returned objective values after the sense correction.
"""
function export_datsparse_generic(
    src_in,
    out_path::AbstractString;
    normalize::Union{Nothing, Tuple{Int, <:Real}} = nothing,
    free_reg::Real = 0.0,
)
    src = _to_moi_model(src_in)

    # 1. Enumerate PSD blocks --------------------------------------------------
    # Each `VectorOfVariables in PositiveSemidefiniteConeTriangle` becomes a
    # block. Order follows MOI's iteration order over ListOfConstraintIndices.
    psd_cis = MOI.get(
        src, MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.PositiveSemidefiniteConeTriangle}()
    )
    psd_block_sizes = Int[]
    psd_block_vars  = Vector{Vector{MOI.VariableIndex}}()
    for ci in psd_cis
        f = MOI.get(src, MOI.ConstraintFunction(), ci)
        s = MOI.get(src, MOI.ConstraintSet(), ci)
        n = MOI.side_dimension(s)
        push!(psd_block_sizes, n)
        push!(psd_block_vars, collect(f.variables))
    end

    varrefs = Dict{MOI.VariableIndex, VarRefG}()
    for (k, vars) in enumerate(psd_block_vars)
        n = psd_block_sizes[k]
        @assert length(vars) == binomial(n + 1, 2) "PSD block $k: expected $(binomial(n+1,2)) vars, got $(length(vars))"
        # JuMP-written MOF gives variables in column-major upper-triangle order:
        # positions (1,1), (1,2), (2,2), (1,3), (2,3), (3,3), (1,4), ...
        idx = 1
        for j = 1:n, i = 1:j
            varrefs[vars[idx]] = PSDEntryG(k, i, j)
            idx += 1
        end
    end

    # 2. Classify scalars ------------------------------------------------------
    nonneg_vars = Set{MOI.VariableIndex}()
    for ci in MOI.get(
        src, MOI.ListOfConstraintIndices{MOI.VariableIndex, MOI.GreaterThan{Float64}}()
    )
        f = MOI.get(src, MOI.ConstraintFunction(), ci)
        s = MOI.get(src, MOI.ConstraintSet(), ci)
        # Refuse nonzero lower bounds: SDPA-sparse only encodes ≥ 0. Silently
        # downgrading would solve a different problem (e.g., x ≥ 5, x + y = 5,
        # min x → returns x = 0). Manual fix: rewrite as v_shifted = v - L ≥ 0
        # in the JuMP model, propagating the shift through every constraint
        # touching the variable.
        s.lower == 0.0 || throw(ArgumentError(
            "nonzero lower bound (lower = $(s.lower)) on a variable is not supported; " *
            "rewrite as v_shifted = v - $(s.lower) ≥ 0 with corresponding constraint shifts"
        ))
        push!(nonneg_vars, f)
    end
    fixed_vars = Dict{MOI.VariableIndex, Float64}()
    for ci in MOI.get(
        src, MOI.ListOfConstraintIndices{MOI.VariableIndex, MOI.EqualTo{Float64}}()
    )
        f = MOI.get(src, MOI.ConstraintFunction(), ci)
        s = MOI.get(src, MOI.ConstraintSet(), ci)
        fixed_vars[f] = s.value
    end

    all_vars = MOI.get(src, MOI.ListOfVariableIndices())
    lp_pos = 0

    # 2a. Nonneg scalars → LP positions.
    for v in all_vars
        if !haskey(varrefs, v) && v in nonneg_vars
            lp_pos += 1
            varrefs[v] = LPEntryG(lp_pos)
        end
    end
    # 2b. Fixed scalars → LP positions + an explicit equality x = value added below.
    fixed_equalities = Tuple{LPEntryG, Float64}[]
    for v in all_vars
        if !haskey(varrefs, v) && haskey(fixed_vars, v)
            lp_pos += 1
            lp = LPEntryG(lp_pos)
            varrefs[v] = lp
            push!(fixed_equalities, (lp, fixed_vars[v]))
        end
    end
    # 2c. Free scalars → (p, q) split into two LP positions each.
    n_free = 0
    for v in all_vars
        if !haskey(varrefs, v)
            p_pos = (lp_pos += 1; lp_pos)
            q_pos = (lp_pos += 1; lp_pos)
            varrefs[v] = FreeSplitG(p_pos, q_pos)
            n_free += 1
        end
    end
    lp_len = lp_pos

    # 3. Build constraint entries ---------------------------------------------
    # entries :: (constraint_index, block, i, j) → Float64 coefficient
    entries = Dict{Tuple{Int, Int, Int, Int}, Float64}()
    rhs = Float64[]
    psd_block_count = length(psd_block_sizes)
    lp_block_idx = psd_block_count + 1  # LP block comes after PSD blocks

    function _add_term(k::Int, ref::VarRefG, coeff::Float64)
        if ref isa PSDEntryG
            # JuMP / MOF writes coefficients in ScalarAffine form where each
            # symmetric pair (X[i,j], X[j,i]) has been pre-combined into
            # `c · X[i,j]` with `c = A[i,j] + A[j,i] = 2·A[i,j]` (for i < j).
            # SDPA's inner-product convention ALREADY doubles off-diagonal
            # entries of A_k when computing tr(A_k · X), so we must write
            # `A_k[i,j] = A[i,j] = coeff / 2` for i < j. Diagonals are fine
            # as-is: MOF coefficient A[i,i] corresponds 1:1 to A_k[i,i].
            effective = ref.row == ref.col ? coeff : coeff / 2
            key = (k, ref.block_idx, ref.row, ref.col)
            entries[key] = get(entries, key, 0.0) + effective
        elseif ref isa LPEntryG
            key = (k, lp_block_idx, ref.lp_pos, ref.lp_pos)
            entries[key] = get(entries, key, 0.0) + coeff
        elseif ref isa FreeSplitG
            entries[(k, lp_block_idx, ref.p_lp_pos, ref.p_lp_pos)] =
                get(entries, (k, lp_block_idx, ref.p_lp_pos, ref.p_lp_pos), 0.0) + coeff
            entries[(k, lp_block_idx, ref.q_lp_pos, ref.q_lp_pos)] =
                get(entries, (k, lp_block_idx, ref.q_lp_pos, ref.q_lp_pos), 0.0) - coeff
        end
    end

    # 3a. ScalarAffineFunction-in-EqualTo constraints.
    k = 0
    for ci in MOI.get(
        src, MOI.ListOfConstraintIndices{MOI.ScalarAffineFunction{Float64}, MOI.EqualTo{Float64}}()
    )
        f = MOI.get(src, MOI.ConstraintFunction(), ci)
        s = MOI.get(src, MOI.ConstraintSet(), ci)
        k += 1
        for t in f.terms
            _add_term(k, varrefs[t.variable], t.coefficient)
        end
        push!(rhs, s.value - f.constant)
    end

    # 3b. Fixed-scalar equalities (Variable-in-EqualTo).
    for (lp, val) in fixed_equalities
        k += 1
        _add_term(k, lp, 1.0)
        push!(rhs, val)
    end

    # 3c. Objective (k = 0). Read the MOI objective and emit its terms.
    # SDPA-sparse cannot represent a constant offset in F_0, so we capture the
    # constant here and return it; the caller (entrypoint.jl) adds it back to
    # primal_obj / dual_obj after the sense correction.
    sense = MOI.get(src, MOI.ObjectiveSense())
    obj_constant = 0.0
    if sense == MOI.FEASIBILITY_SENSE
        # No objective to emit — F_0 stays zero.
    else
        obj_type = MOI.get(src, MOI.ObjectiveFunctionType())
        if obj_type === MOI.ScalarAffineFunction{Float64}
            obj_f = MOI.get(src, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}())
            obj_constant = Float64(obj_f.constant)
            for t in obj_f.terms
                _add_term(0, varrefs[t.variable], Float64(t.coefficient))
            end
        elseif obj_type === MOI.VariableIndex
            v = MOI.get(src, MOI.ObjectiveFunction{MOI.VariableIndex}())
            _add_term(0, varrefs[v], 1.0)
        else
            throw(ArgumentError("""
            export_datsparse_generic does not support objective function type $obj_type.
            SDPA-sparse encodes only linear objectives. Supported types:
              - MathOptInterface.ScalarAffineFunction{Float64}
              - MathOptInterface.VariableIndex
            For a quadratic or nonlinear objective, introduce an epigraph variable
            `t` and encode `objective(x) ≤ t` as an LMI/cone constraint, then
            minimize `t` (linear) instead.
            """))
        end
    end
    # MIN_SENSE gets handled by the sign flip in the writer below.

    # 3d. Optional free-variable split regularization.
    if free_reg != 0.0 && n_free > 0
        for (_, ref) in varrefs
            ref isa FreeSplitG || continue
            _add_term(0, LPEntryG(ref.p_lp_pos), Float64(free_reg))
            _add_term(0, LPEntryG(ref.q_lp_pos), Float64(free_reg))
        end
    end

    # 3e. Optional normalization constraint.
    if normalize !== nothing
        (nblock, nvalue) = normalize
        1 ≤ nblock ≤ psd_block_count || error("normalize: block index $nblock out of range (PSD block count = $psd_block_count)")
        n = psd_block_sizes[nblock]
        k += 1
        for i = 1:n
            _add_term(k, PSDEntryG(nblock, i, i), 1.0)
        end
        push!(rhs, Float64(nvalue))
    end

    # 4. Drop rank-deficient rows ---------------------------------------------
    total_cols = sum(binomial(n + 1, 2) for n in psd_block_sizes; init=0) + lp_len
    psd_offsets = Vector{Int}(undef, psd_block_count + 1)
    psd_offsets[1] = 0
    for k2 = 1:psd_block_count
        psd_offsets[k2 + 1] = psd_offsets[k2] + binomial(psd_block_sizes[k2] + 1, 2)
    end

    A = zeros(Float64, k, total_cols)
    for ((kk, bl, i, j), v) in entries
        kk == 0 && continue
        if bl ≤ psd_block_count
            col = psd_offsets[bl] + _within_block_pos(i, j)
        else
            # LP block
            col = psd_offsets[end] + i
        end
        A[kk, col] += v
    end

    keep_rows = collect(1:k)
    if k ≥ 2
        F = qr(A', ColumnNorm())
        Aabs = maximum(abs, A; init=1.0)
        tol = size(A, 1) * max(Aabs, 1.0) * 1e-12
        rk = count(>(tol), abs.(diag(F.R)))
        if rk < k
            keep_rows = sort(F.p[1:rk])
            drop_rows = sort(F.p[rk + 1:end])
            @info "Dropping rank-deficient equality rows" n_kept=rk n_dropped=length(drop_rows) dropped=drop_rows

            # Each dropped row is in the row span of the kept rows by construction.
            # Verify the same linear combination reproduces its RHS — otherwise the
            # equality system is inconsistent and the model is infeasible. The
            # naive "nonzero dropped RHS ⇒ warn" heuristic is both too strict
            # (consistent rescalings have nonzero RHS) and too lax (e.g. dropping
            # x = 0 alongside 2x = 1: dropped RHS is 0 but kept row implies
            # x = 0.5).
            A_kept = A[keep_rows, :]
            b_kept = rhs[keep_rows]
            bscale = max(maximum(abs, rhs; init=1.0), 1.0)
            inconsistent = Int[]
            for r in drop_rows
                α = A_kept' \ A[r, :]
                residual = abs(dot(α, b_kept) - rhs[r])
                residual > bscale * 1e-8 && push!(inconsistent, r)
            end
            isempty(inconsistent) || throw(ArgumentError(
                "equality constraints are inconsistent — model is infeasible. " *
                "Dropped rows $inconsistent lie in the row span of the kept rows " *
                "but their RHS values do not match the corresponding linear combination " *
                "(residual exceeds $(bscale * 1e-8))."
            ))
        end
    end
    row_map = Dict(old => new for (new, old) in enumerate(keep_rows))
    new_m = length(keep_rows)

    # sdpa_gmp's parser requires mDim ≥ 1 — its `.out` omits the `xVec =`
    # section entirely when mDim = 0, which then crashes our parser.
    # Rather than work around it post-hoc, refuse the model up front with a
    # constructive error.
    new_m > 0 || throw(ArgumentError(
        "model has no equality constraints; sdpa_gmp requires mDim ≥ 1. " *
        "Add at least one equality (or use the `normalize = (block_idx, value)` " *
        "kwarg to add a `trace(block) = value` normalization)"
    ))

    blockstruct = vcat(psd_block_sizes, lp_len > 0 ? [-lp_len] : Int[])

    # 5. Write the .dat-s -----------------------------------------------------
    # SDPA-sparse encodes the SDP in "D-form":
    #     (D)  max ⟨F_0, X⟩  s.t.  ⟨F_k, X⟩ = b_k, X ⪰ 0
    #     (P)  min b^T y      s.t.  F_0 - Σ y_k F_k ⪰ 0   (block-diagonal)
    # SDPA reports `objValPrimal` = optimal value of (P) = -max of (D).
    # To make SDPA's optimum match the user's MIN, we pass F_0 negated; then
    # (D) becomes max -⟨I,X⟩ = -min ⟨I,X⟩ and the user recovers their min via
    # `-objValPrimal`. (For MAX_SENSE, pass F_0 as-is.)
    sign_flip_obj = sense == MOI.MIN_SENSE
    open(out_path, "w") do io
        println(io, new_m)
        println(io, length(blockstruct))
        println(io, join((string(b) for b in blockstruct), ' '))
        println(io, join((string(rhs[r]) for r in keep_rows), ' '))
        for ((kk, b, i, j), v) in sort(collect(entries), by = x -> (x[1][1], x[1][2], x[1][3], x[1][4]))
            v == 0.0 && continue
            new_k = kk == 0 ? 0 : get(row_map, kk, -1)
            new_k == -1 && continue
            val = (new_k == 0 && sign_flip_obj) ? -v : v
            println(io, "$new_k $b $i $j $val")
        end
    end

    @info "Wrote generic SDPA-sparse file" out_path n_psd_blocks=psd_block_count psd_sizes=psd_block_sizes lp_len=lp_len n_constraints=new_m
    varrefs, blockstruct, new_m, obj_constant
end
