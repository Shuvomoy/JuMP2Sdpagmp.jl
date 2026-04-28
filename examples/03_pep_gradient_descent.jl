# High-precision PEP SDP for gradient descent on smooth convex functions.
#
# Performance Estimation Problems (PEPs) compute tight worst-case rates for
# first-order methods by solving a small SDP. This example reproduces the
# PEP for one step of gradient descent with stepsize 3/(2L) on L-smooth
# convex functions, with parameters
#
#     L = 1, m = 0 (no strong convexity), R = 1 (initial distance to optimum)
#
# The dual SDP is
#
#   min  τ·R²
#   s.t. (f_1 − f_{-1}) + Σ_{i≠j} λ_{ij}·(f_i − f_j) = 0            (∈ ℝ³)
#        − Σ_{i≠j} λ_{ij}·M_{ij} + τ·(x_0 − x_{-1}) ⊙ (x_0 − x_{-1}) = Z  (4×4)
#        Z ⪰ 0,  λ ≥ 0,  τ ≥ 0
#
# where M_{ij} = −g_j ⊙ (x_i − x_j) − (1/(2L))·(g_i − g_j) ⊙ (g_i − g_j) is
# the smooth-convex interpolation operator (Taylor, Hendrickx, Glineur 2017).
#
# The analytic optimum is τ* = 1/8 with three active multipliers at
# exactly 1/2 each. JuMP2Sdpagmp recovers both to 60+ decimal digits,
# exposing the rational structure that a Float64 solver would leave buried
# at ~1e-9 noise.
#
# Run from the repo root:
#   julia --project=. examples/03_pep_gradient_descent.jl

using JuMP, LinearAlgebra
using JuMP2Sdpagmp

# --- parameters ---------------------------------------------------------
const L = 1
const R = 1

# --- helpers ------------------------------------------------------------
# symmetric outer product
⊙(a, b) = (a * b' + b * a') / 2

# standard basis vector in ℝⁿ
function e_i(n, i)
    v = zeros(n)
    v[i] = 1
    return v
end

# Problem data keyed by time index k ∈ {-1, 0, 1}. Uses Dicts instead of
# OffsetArrays so this example has no extra dependencies beyond the
# package's own Project.toml.
function data_generator(L)
    f = Dict{Int, Vector{Float64}}(
        -1 => e_i(3, 1),
         0 => e_i(3, 2),
         1 => e_i(3, 3),
    )
    g = Dict{Int, Vector{Float64}}(
        -1 => zeros(4),
         0 => e_i(4, 3),
         1 => e_i(4, 4),
    )
    x = Dict{Int, Vector{Float64}}(
        -1 => e_i(4, 1),
         0 => e_i(4, 2),
    )
    x[1] = x[0] - (3 / (2 * L)) * g[0]
    return x, g, f
end

x_d, g_d, f_d = data_generator(L)

M(i, j) = -⊙(g_d[j], x_d[i] - x_d[j]) -
          (1 / (2 * L)) * ⊙(g_d[i] - g_d[j], g_d[i] - g_d[j])

# --- model --------------------------------------------------------------
model = Model()
@variable(model, λ[i = -1:1, j = -1:1; i != j] >= 0)
@variable(model, τ >= 0)
@variable(model, Z[1:4, 1:4], PSD)

@objective(model, Min, τ * R^2)

@constraint(
    model,
    (f_d[1] - f_d[-1]) +
    sum(λ[i, j] .* (f_d[i] - f_d[j]) for i in -1:1, j in -1:1 if i != j) .== 0
)
@constraint(
    model,
    -sum(λ[i, j] .* M(i, j) for i in -1:1, j in -1:1 if i != j) +
    τ .* ⊙(x_d[0] - x_d[-1], x_d[0] - x_d[-1]) .== Z
)

# --- solve at 200-bit precision -----------------------------------------
println("Solving PEP SDP at 200-bit precision (~60 decimal digits)...")
result = optimize_via_JuMP2Sdpagmp(model; precision = 200)

println()
show(stdout, MIME"text/plain"(), result)
println()
println()

# --- worst-case rate ----------------------------------------------------
τ_star       = result[τ]
τ_exact      = BigFloat(1) / BigFloat(8)
τ_residual   = τ_star - τ_exact

println("Worst-case rate τ* (full BigFloat):")
println("  τ*         = ", τ_star)
println("  1/8        = ", τ_exact)
println("  |τ* − 1/8| = ", abs(τ_residual))
println()

# --- active / inactive multipliers -------------------------------------
# The true optimum has λ[-1, 0] = λ[-1, 1] = λ[0, 1] = 1/2, others = 0.
# At 200-bit precision the inactive ones are ~1e-30, the active ones agree
# with 1/2 to ~60 decimal digits.
println("Multipliers λ[i, j] (highlighting the 1/2 vs 0 pattern):")
half = BigFloat(1) / BigFloat(2)
tol  = BigFloat("1e-15")
for i in -1:1, j in -1:1
    i == j && continue
    v = result[λ[i, j]]
    tag = abs(v)            < tol ? "  (≈ 0)"   :
          abs(v - half)     < tol ? "  (≈ 1/2)" : ""
    println("  λ[$(lpad(i, 2)), $(lpad(j, 2))] = ", Float64(v), tag)
end
println()

# --- Z view -------------------------------------------------------------
println("Z (Float64 view of the BigFloat solution):")
Z_sol = result[:Z]
for i in 1:4
    for j in 1:4
        print(lpad(round(Float64(Z_sol[i, j]), digits = 6), 12))
    end
    println()
end
println()

println("λ_min(Z) in Float64: ", minimum(eigvals(Symmetric(Float64.(Z_sol)))))
