# PSD relaxation of a k-means-style clustering assignment problem.
#
# Given m points a_1, ..., a_m in the plane and a similarity kernel
# W[i, j] = exp(-‖a_i − a_j‖ / σ), solve:
#
#     min tr(W · (I − Z))
#     s.t. Z ⪰ 0
#          Σ_j Z[i, j] = 1        for i = 1..m    (each row sums to 1)
#          tr(Z) = num_clusters
#
# Equivalent (modulo a constant) to `max tr(W · Z)` with the same constraints.
#
# For well-separated clusters, the optimal Z is approximately block-diagonal
# with intra-cluster entries equal to 1 / |cluster| and 0 elsewhere. This
# dataset has two obvious groups — {1, 2, 4} clustered near (2, 2) and
# {3, 5, 6} clustered near (7, 7) — and the SDP recovers that structure.
#
# Run from the repo root:
#   julia --project=. examples/02_clustering_sdp.jl

using JuMP, LinearAlgebra
using JuMP2Sdpagmp

# --- data ---------------------------------------------------------------
a = [[2.0, 2.0], [2.5, 2.1], [7.0, 7.0], [2.2, 2.3], [6.8, 7.0], [7.2, 7.5]]
m = length(a)
num_clusters = 2
W = zeros(m, m)
for i in 1:m, j in (i+1):m
    W[i, j] = W[j, i] = exp(-norm(a[i] - a[j]) / 1.0)
end

# --- model --------------------------------------------------------------
model = Model()
@variable(model, Z[1:m, 1:m], PSD)
@objective(model, Min, tr(W * (I - Z)))
@constraint(model, [i = 1:m], sum(Z[i, :]) == 1)
@constraint(model, tr(Z) == num_clusters)

# --- solve at 200-bit precision (~60 decimal digits) --------------------
println("Solving k-means SDP relaxation at 200-bit precision...")
result = optimize_via_JuMP2Sdpagmp(model; precision = 200)

println()
show(stdout, MIME"text/plain"(), result)
println()
println()

# --- solution summary ---------------------------------------------------
Z_sol = result[:Z]
println("Z (Float64 view of the BigFloat solution):")
for i in 1:m
    for j in 1:m
        print(lpad(round(Float64(Z_sol[i, j]), digits = 4), 9))
    end
    println()
end

# Pull the cluster assignment out by rounding the diagonal of the
# thresholded Z — entries above 0.1 stay, the rest go to zero.
println()
println("Cluster-block structure (entries with |Z[i,j]| > 0.1):")
for i in 1:m
    members = [j for j in 1:m if abs(Float64(Z_sol[i, j])) > 0.1]
    println("  row $i → connected to $members")
end

# --- high-precision residuals -------------------------------------------
# Row-sum and trace residuals at BigFloat precision — show how far below
# Float64's ~1e-15 floor the solution actually is.
println()
println("Feasibility residuals at BigFloat(200) precision:")
for i in 1:m
    r = sum(Z_sol[i, :]) - 1
    println("  |Σ Z[$i, :] − 1|   = ", Float64(abs(r)))
end
tr_res = sum(Z_sol[i, i] for i in 1:m) - BigFloat(num_clusters)
println("  |tr(Z) − $num_clusters|        = ", Float64(abs(tr_res)))

println()
println("Primal objective (BigFloat): ", result.primal_obj)
