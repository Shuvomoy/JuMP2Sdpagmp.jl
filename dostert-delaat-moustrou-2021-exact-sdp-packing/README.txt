This code targets Julia 1.12.x.

Install the required Julia packages in your global environment:
	using Pkg
	Pkg.add(["Nemo", "AbstractAlgebra", "Hecke", "GenericLinearAlgebra"])

This folder is intentionally kept as a loose collection of Julia modules rather than
as a packaged project. Before loading the local modules, add this directory to the
Julia LOAD_PATH:
	pushfirst!(LOAD_PATH, pwd())

The files 8points.jls, 10points.jls, and 183points.jls are archival Julia-1.1
serialization artifacts from the original paper workflow. They are no longer part of
the default workflow on current Julia.

To solve the semidefinite programs (optional) one needs sdpa-gmp. The bundled source
archive is:
	sdpa-gmp-7.1.3.tar.gz

To build and use the bundled solver locally:
	tar -xzf sdpa-gmp-7.1.3.tar.gz
	cd sdpa-gmp-7.1.3
	./configure
	make

If the legacy build scripts fail in a path that contains spaces, extract and build the
source in a directory without spaces in its name, then point the Julia code at the
resulting binary via `ENV["SDPA_GMP"]`.

The Julia code resolves sdpa_gmp in the following order:
	1. explicit executable=... passed to SDPAGMP(...)
	2. ENV["SDPA_GMP"]
	3. ./sdpa-gmp-7.1.3/sdpa_gmp next to the Julia files
	4. sdpa_gmp on PATH

If you prefer, point the code at a specific binary:
	export SDPA_GMP=/absolute/path/to/sdpa_gmp

To run the live rounding and verification workflow for the 8-point example, start
Julia in this directory and type:

	pushfirst!(LOAD_PATH, pwd())
	using Nemo, SemidefiniteProgramming, Hemisphere, Ball, ThreePoint
	P, x = Nemo.QQ["x"]
	F, s = Nemo.number_field(x^2 - 8, "s", cached=true)
	embedding(z) = BigFloat(coeff(z, 0)) + BigFloat(coeff(z, 1)) * sqrt(BigFloat(8))
	sdp = threepointsdp(3, 7, F, costheta=(s - 1)//7, objective=8)
	status, sol = solvesdp(sdp, SDPAGMP(precision=600, eps="1e-60"), embedding=embedding)
	status || error("The solver did not report pdOPT.")
	roundedsol = quadroundingheuristic(sdp, sol)
	quadisvalidsolution(sdp, roundedsol, embedding)

Run `julia proofs.jl` for the live versions of the examples from the paper.
