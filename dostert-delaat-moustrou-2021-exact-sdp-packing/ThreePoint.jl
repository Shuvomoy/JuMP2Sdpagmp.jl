module ThreePoint

using LinearAlgebra, AbstractAlgebra, Nemo, SemidefiniteProgramming

export threepointsdp

setprecision(2000)

function Q(n::Int, k::Int, u, v, t)
    R, x = AbstractAlgebra.polynomial_ring(Nemo.QQ, "x")
    p = gegenbauer(k, n, x) 
    sum(coeff(p, i) * ((1-u^2)*(1-v^2))^div(k-i, 2)*(t-u*v)^i for i=0:length(p)-1)
end

function Y(n::Int, d::Int, k::Int, u, v, t)
    a = Q(n-1, k, u, v, t)
    [a * u^i * v^ip for i=0:d-k, ip=0:d-k]
end

function Sbar(n::Int, d::Int, k::Int, u, v, t)
    1//6 * (Y(n, d, k, u, v, t) + Y(n, d, k, u, t, v) + Y(n, d, k, v, u,t) + Y(n, d, k, v, t, u) +  Y(n, d, k, t, u,v) + Y(n, d, k, t, v, u))
end

function threepointsdp(n::Int, d::Int, F=Nemo.QQ; costheta=1//2, N::Int=d, objective=nothing)
    println("Generating sdp...")
    R = AffineExpressionRing(F)
    P, (u, v, t) = AbstractAlgebra.polynomial_ring(R, ["u", "v", "t"])
    mu = [[u^k for k=0:N], [u^k for k=0:N-1]]
    
    primary_invariants = [u+v+t, u*v+u*t+v*t, u*v*t]
    Pi2 = primary_invariants[1]^2*primary_invariants[2]^2 - 4*primary_invariants[2]^3 - 4*primary_invariants[1]^3*primary_invariants[3] + 18*primary_invariants[1]*primary_invariants[2]*primary_invariants[3] - 27*primary_invariants[3]^2

    muvt = [[primary_invariants[1]^l*primary_invariants[2]^k*primary_invariants[3]^m for l=0:N-i for k=0:div(N-i-l,2) for m=0:div(N-i-l-2*k,3)] for i = 0:6]
   
    V = zeros(P,2,2)
    V[1,1] = 2*primary_invariants[1]^2 - 6*primary_invariants[2]
    V[1,2] = -primary_invariants[1]*primary_invariants[2] + 9*primary_invariants[3]
    V[2,1] = V[1,2]
    V[2,2] = 2*primary_invariants[2]^2 - 6*primary_invariants[1]*primary_invariants[3]

    V1 = zeros(P,2length(muvt[2]), 2length(muvt[2]))
    for i = 1:length(muvt[2])
        for j=1:length(muvt[2])
            V1[2i-1, 2j-1] = muvt[2][i]*muvt[2][j]*V[1,1]
            V1[2i-1, 2j] = muvt[2][i]*muvt[2][j]*V[1,2]
            V1[2i, 2j-1] = muvt[2][i]*muvt[2][j]*V[2,1]
            V1[2i, 2j]  = muvt[2][i]*muvt[2][j]*V[2,2]           
        end
    end

    keepRows = []
    for i = 1:2length(muvt[2])
        if total_degree(V1[i,i]) <= 2N 
            append!(keepRows,i)
        end
    end
    V1 = V1[keepRows,keepRows]

    V2 = zeros(P,2length(muvt[3]),2length(muvt[3]))
    for i = 1:length(muvt[3])
        for j=1:length(muvt[3])
            V2[2i-1, 2j-1] = muvt[3][i]*muvt[3][j]*V[1,1]
            V2[2i-1, 2j] = muvt[3][i]*muvt[3][j]*V[1,2]
            V2[2i, 2j-1] = muvt[3][i]*muvt[3][j]*V[2,1]
            V2[2i, 2j]  = muvt[3][i]*muvt[3][j]*V[2,2]
        end
    end

    keepRows = []
    for i = 1:2length(muvt[3])
        if total_degree(V2[i,i]) <= 2N - 2
            append!(keepRows,i)
        end
    end

    V2 = V2[keepRows,keepRows]

    V3 = zeros(P,2length(muvt[4]),2length(muvt[4]))
    for i = 1:length(muvt[4])
        for j=1:length(muvt[4])
            V3[2i-1, 2j-1] = muvt[4][i]*muvt[4][j]*V[1,1]
            V3[2i-1,2j] = muvt[4][i]*muvt[4][j]*V[1,2]
            V3[2i,2j-1] = muvt[4][i]*muvt[4][j]*V[2,1]
            V3[2i,2j]  = muvt[4][i]*muvt[4][j]*V[2,2]
        end
    end

    keepRows = []
    for i = 1:2length(muvt[4])
        if total_degree(V3[i,i]) <= 2N - 4
            append!(keepRows,i)
        end
    end
    V3 = V3[keepRows,keepRows]


    V4 = zeros(P,2length(muvt[5]),2length(muvt[5]))
    for i = 1:length(muvt[5])
        for j=1:length(muvt[5])
            V4[2i-1, 2j-1] = muvt[5][i]*muvt[5][j]*V[1,1]
            V4[2i-1,2j] = muvt[5][i]*muvt[5][j]*V[1,2]
            V4[2i,2j-1] = muvt[5][i]*muvt[5][j]*V[2,1]
            V4[2i,2j]  = muvt[5][i]*muvt[5][j]*V[2,2]
        end
    end

    keepRows = []
    for i = 1:2length(muvt[5])
        if total_degree(V4[i,i]) <= 2N  - 6
            append!(keepRows,i)
        end
    end
    V4 = V4[keepRows,keepRows]

    bsizes = [1, [1 for k=1:d], [1+d-k for k=0:d], [N+1, N], [length(muvt[1]), length(muvt[2])*ones(Int, 2), length(muvt[3]), length(muvt[4])*ones(Int, 2), length(muvt[5])*ones(Int, 2),length(muvt[6]), length(muvt[7]), size(V1)[1], size(V2)[1]*ones(Int, 2), size(V3)[1], size(V4)[1]]]
    sdp, B, ak, Fs, su, suvt = sdpbuilder(F, false, bsizes)

    F = sum(traceinner(Fs[1+k], Sbar(n, d, k, u, v, t)) for k=0:d)
 
    println("Building single constraint...")
    singleconstraint = 3*F(u,u,1) + sum(ak[k][1, 1] * gegenbauer(k, n, u) for k = 1:d) + 1 + quadform(su[1], mu[1]) + (u+1) * (costheta-u) * quadform(su[2], mu[2])

    println("Building triple constraint...")    
    pu = (u+1) * (costheta-u) 
    pv = (v+1) * (costheta-v) 
    pt = (t+1) * (costheta-t)

	tripleconstraint = F +
	    quadform(suvt[1], muvt[1]) + Pi2*quadform(suvt[4][1], muvt[4]) + sum(suvt[8][i,j]*V1[i,j] for i=1:size(V1)[1] for j=1:size(V1)[1]) + 
        (pu+pv+pt)*(quadform(suvt[2][1], muvt[2]) + Pi2 * quadform(suvt[5][1], muvt[5]) + sum(suvt[9][1][i,j] * V2[i,j] for i=1:size(V2)[1] for j=1:size(V2)[1])) + 
        (pu*pv + pu*pt + pv*pt)*(quadform(suvt[3], muvt[3]) + Pi2 * quadform(suvt[6], muvt[6]) + sum(suvt[10][i,j] * V3[i,j] for i=1:size(V3)[1] for j=1:size(V3)[1])) + 
        (pu*pv*pt) * (quadform(suvt[4][2], muvt[4]) + Pi2 * quadform(suvt[7], muvt[7]) + sum(suvt[11][i,j] * V4[i,j] for i=1:size(V4)[1] for j=1:size(V4)[1])) + 
        (1+2u*v*t-u^2-v^2-t^2)*(quadform(suvt[2][2], muvt[2]) + Pi2*quadform(suvt[5][2], muvt[5]) + sum(suvt[9][2][i,j]*V2[i,j] for i=1:size(V2)[1] for j=1:size(V2)[1]))

    scf = [coeff(tripleconstraint, i) for i=1:length(tripleconstraint) if exponent(tripleconstraint, i, 1) <= exponent(tripleconstraint, i, 2) <= exponent(tripleconstraint, i, 3)]

    addconstraint!(sdp, scf)
    addconstraint!(sdp, singleconstraint)
 
    obj = 1 + B[1,1] + sum(ak[k][1, 1] for k = 1:d) + traceinner(Fs[1], Sbar(n, d, 0, 1, 1, 1))
    if objective == nothing
        setobjective!(sdp, obj)
    else
        addconstraint!(sdp, obj - objective)
    end
    
    sdp
end

end
