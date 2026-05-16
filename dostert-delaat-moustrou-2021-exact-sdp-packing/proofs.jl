pushfirst!(LOAD_PATH, @__DIR__)

using Nemo, SemidefiniteProgramming, Hemisphere, Ball, ThreePoint

function quadratic_embedding(d::Integer)
    z -> BigFloat(coeff(z, 0)) + BigFloat(coeff(z, 1)) * sqrt(BigFloat(d))
end

function require_optimal(status)
    status || error("The solver did not report `pdOPT`.")
end

function theorem_4_2()
    println("\n### Theorem 4.2 ###")
    sdp = hemispheresdp(8, 9, objective=183)
    status, sol = solvesdp(sdp, SDPAGMP(precision=600))
    require_optimal(status)
    roundedsol = roundingheuristic(sdp, sol)
    isvalidsolution(sdp, roundedsol)
end

function theorem_4_3()
    println("\n### Theorem 4.3 ###")
    sdp = threepointsdp(4, 6, costheta=1//6, objective=10)
    status, sol = solvesdp(sdp, SDPAGMP(precision=300))
    require_optimal(status)
    roundedsol = roundingheuristic(sdp, sol)
    isvalidsolution(sdp, roundedsol)
end

function theorem_4_4()
    println("\n### Theorem 4.4 ###")
    P, x = Nemo.QQ["x"]
    F, s = Nemo.number_field(x^2 - 2, "s", cached=true)
    embedding = quadratic_embedding(2)
    sdp = threepointsdp(3, 7, F, costheta=(2s - 1)//7, objective=8)
    status, sol = solvesdp(sdp, SDPAGMP(precision=600, eps="1e-60"), embedding=embedding)
    require_optimal(status)
    roundedsol = quadroundingheuristic(sdp, sol)
    quadisvalidsolution(sdp, roundedsol, embedding)
end

function theorem_4_5_iv()
    println("\n### Theorem 4.5 (iv) ###")
    for n = 2:4
        sdp = ballsdp(n, 3, (n + 1)//(2n), objective=n + 1)
        status, sol = solvesdp(sdp, SDPAGMP())
        require_optimal(status)
        roundedsol = roundingheuristic(sdp, sol)
        isvalidsolution(sdp, roundedsol)
    end
end

function theorem_4_5_v()
    println("\n### Theorem 4.5 (v) ###")
    P, x = Nemo.QQ["x"]
    F, s = Nemo.number_field(x^2 - 5, "s")
    embedding = quadratic_embedding(5)
    sdp = ballsdp(2, 4, (5 - s)//8, F, objective=5)
    status, sol = solvesdp(sdp, SDPAGMP(precision=600, eps="1e-40"), embedding=embedding)
    require_optimal(status)
    roundedsol = quadroundingheuristic(sdp, sol)
    quadisvalidsolution(sdp, roundedsol, embedding)
end

function theorem_4_5_vi()
    println("\n### Theorem 4.5 (vi) ###")
    sdp = ballsdp(2, 4, 1//4, objective=7)
    status, sol = solvesdp(sdp, SDPAGMP(precision=600, eps="1e-40"))
    require_optimal(status)
    roundedsol = roundingheuristic(sdp, sol)
    isvalidsolution(sdp, roundedsol)
end

function main()
    println("Running the modern Julia workflow. The archived `.jls` files are kept only as Julia 1.1 artifacts and are not used here.")
    theorem_4_2()
    theorem_4_3()
    theorem_4_4()
    theorem_4_5_iv()
    theorem_4_5_v()
    theorem_4_5_vi()
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
