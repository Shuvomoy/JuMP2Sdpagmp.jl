module Hemisphere

using AbstractAlgebra, LinearAlgebra, Nemo, SemidefiniteProgramming

export hemispheresdp

function Q(n::Int, k::Int, u, v, t)
    R, x = AbstractAlgebra.polynomial_ring(Nemo.QQ, "x")
    p = gegenbauer(k, n, x) 
    sum(coeff(p, i) * ((1-u^2)*(1-v^2))^div(k-i, 2)*(t-u*v)^i for i=0:length(p)-1)
end

function Y(n::Int, d::Int, k::Int, u, v, t)
    a = Q(n-1, k, u, v, t)
    [a * u^i * v^ip for i=0:d-k, ip=0:d-k]
end

function Ybar(n::Int, d::Int, k::Int, u, v, t)
    1//2 * (Y(n, d, k, u, v, t) + Y(n, d, k, v, u, t))
end

function hemispheresdp(n::Int, d::Int; costheta=1//2, cosphi=0, cosgamma=1, N::Int=d, objective=nothing)
    println("Generating sdp...")
    R = AffineExpressionRing(Nemo.QQ)
    P, (u, v, t) = AbstractAlgebra.polynomial_ring(R, ["u", "v", "t"])
    mu = [[u^k for k=0:N], [u^k for k=0:N-1]]
    muvt = [[t^k*(u*v)^b*(u+v)^a for k=0:d for b=0:d for a=0:d if k+a+2b<=d-i] for i=0:3]
    
    bsizes = [1, [1+d-k for k=0:d], [N+1, N], [length(muvt[1]), length(muvt[2])*ones(Int, 4), length(muvt[3])*ones(Int, 4), length(muvt[4])]]
    sdp, B, Fs, su, suvt = sdpbuilder(Nemo.QQ, false, bsizes)

    F = sum(traceinner(Fs[1+k], Ybar(n, d, k, u, v, t)) for k=0:d)
 
    println("Building single constraint...")
    singleconstraint = F(u,u,1) - B[1, 1] + quadform(su[1], mu[1]) + (u-cosphi) * (cosgamma-u) * quadform(su[2], mu[2])
    
    println("Building triple constraint...")
	tripleconstraint = 1 + F + 
	    quadform(suvt[1], muvt[1]) + (u-v)^2 * quadform(suvt[2][1], muvt[2]) +
        ((u-cosphi) * (cosgamma-u) + (v-cosphi) * (cosgamma-v)) * (quadform(suvt[2][2], muvt[2]) + (u-v)^2 * quadform(suvt[3][1], muvt[3])) + 
        ((u-cosphi) * (cosgamma-u) * (v-cosphi) * (cosgamma-v)) * (quadform(suvt[3][2], muvt[3]) + (u-v)^2 * quadform(suvt[4], muvt[4])) + 
        (t+1) * (costheta-t) * (quadform(suvt[2][3], muvt[2]) + (u-v)^2 * quadform(suvt[3][3], muvt[3])) + 
        (1 + 2u*v*t - u^2 - v^2 - t^2) * (quadform(suvt[2][4], muvt[2]) + (u-v)^2 * quadform(suvt[3][4], muvt[3]))
    scf = [coeff(tripleconstraint, i) for i=1:length(tripleconstraint) if exponent(tripleconstraint, i, 1) <= exponent(tripleconstraint, i, 2)]

    addconstraint!(sdp, scf)
    addconstraint!(sdp, singleconstraint)
    
    if objective == nothing
        setobjective!(sdp, 1 + B[1, 1])
    else
        addconstraint!(sdp, 1 + B[1, 1] - objective)
    end
    
    sdp
end

end
