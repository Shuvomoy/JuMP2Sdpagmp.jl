# Marquee example: the unique PSD matrix with trace 5 minimizing the
# analytic-center objective is (5/13)·I_13. We recover it to ~60 decimal
# digits.
#
# Run from the repo root:
#   julia --project=. examples/01_trace_feasibility.jl

using JuMP
using JuMP2Sdpagmp

const n = 13
const C = 5

model = Model()
@variable(model, X[1:n, 1:n], PSD)
@constraint(model, sum(X[i, i] for i in 1:n) == C)
@objective(model, Min, 0)

println("Solving at 300-bit precision (~90 decimal digits)...")
result = optimize_via_JuMP2Sdpagmp(model; precision = 300, verbose = true)

println()
show(stdout, MIME"text/plain"(), result)
println()
println()

# To compare honestly we need the target at the same precision as the
# parsed result (which retains 300 bits regardless of the current setting).
setprecision(BigFloat, 300) do
    target = BigFloat(C) / BigFloat(n)
    println("Target X[i, i] = C/n = ", target)
    println()
    println("Diagonal entries of the recovered X:")
    for i in 1:n
        v = result[X[i, i]]
        err = abs(v - target)
        println("  X[$i, $i] — |err| = ", Float64(err))
    end

    println()
    println("Container lookup via result[:X][1, 1]:")
    println("  ", result[:X][1, 1])
end
