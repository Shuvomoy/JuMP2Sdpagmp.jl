module Ball

using AbstractAlgebra, Nemo, SemidefiniteProgramming

export ballsdp

setprecision(3000)  

function Q(n::Int, k::Int, u, v, t)
    R, x = AbstractAlgebra.polynomial_ring(Nemo.QQ, "x")
    p = gegenbauer(k, n, x) 
    sum(coeff(p, i) * u^(k-i) * v^(k-i) * t^i for i=0:length(p)-1)
end

function Z(n::Int, d::Int, k::Int, u, v, t)
    a = Q(n, k, u, v, t)
    [a * u^i * v^ip for i=0:d-k, ip=0:d-k]
end
      
function Zbar(n::Int, d::Int, k::Int, u, v, t)
    1//2 * (Z(n, d, k, u, v, t) + Z(n, d, k, v, u, t))
end

function ballsdp(n::Int, d::Int, rsquared, F=Nemo.QQ, N::Int=d; objective=nothing)
    println("Generating sdp...")
 
    R = AffineExpressionRing(F)
    P, (u, v, t) = AbstractAlgebra.polynomial_ring(R, ["u", "v", "t"])

    mu = [[u^k for k=0:N], [u^k for k=0:N-1]]
    muvt = [[t^k*(u*v)^b*(u+v)^a for k=0:d for b=0:d for a=0:d if k+a+2b<=d-i] for i=0:3]

    bsizes = [1, [1+d-k for k=0:d], [N+1, N], [length(muvt[1]), length(muvt[2])*ones(Int, 4), length(muvt[3])*ones(Int, 4), length(muvt[4])]]

    sdp, B, Fs, su, suvt = sdpbuilder(F, false, bsizes)
    
    F = sum(traceinner(Fs[1+k], Zbar(n, d, k, u, v, t)) for k=0:d)    

    println("Building single constraint...")
    singleconstraint = F(u,u,u^2) - B[1, 1] + 1 + quadform(su[1], mu[1]) + u * (1-u) * quadform(su[2], mu[2])
      
    println("Building triple constraint...")
	tripleconstraint = 1 + F + 
        quadform(suvt[1], muvt[1]) + (u-v)^2 * quadform(suvt[2][1], muvt[2]) +
        (u * (1-u) + v * (1-v)) * (quadform(suvt[2][2], muvt[2]) + (u-v)^2 * quadform(suvt[3][1], muvt[3])) + 
        (u * (1-u) * v * (1-v)) * (quadform(suvt[3][2], muvt[3]) + (u-v)^2 * quadform(suvt[4], muvt[4])) + 
        (t+u*v) * (u*v-t) * (quadform(suvt[2][3], muvt[2]) + (u-v)^2 * quadform(suvt[3][3], muvt[3])) + 
        (u^2 + v^2 - 2t - 4rsquared) * (quadform(suvt[2][4], muvt[2]) + (u-v)^2 * quadform(suvt[3][4], muvt[3]))
    
    addconstraint!(sdp, singleconstraint)       
    
    scf = [coeff(tripleconstraint, i) for i=1:length(tripleconstraint) if exponent(tripleconstraint, i, 1) <= exponent(tripleconstraint, i, 2)]
    
    addconstraint!(sdp, scf)   
             
    println("Adding objective...")

    if objective == nothing
        setobjective!(sdp, B[1, 1])
    else
        addconstraint!(sdp, B[1, 1] - base_ring(sdp)(objective))
    end
    
    sdp
end

end
