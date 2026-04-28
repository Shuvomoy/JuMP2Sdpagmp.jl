# JuMP2Sdpagmp.jl

A Julia package for solving semidefinite programs at arbitrary MPFR precision via the [sdpa_gmp](http://sdpa.sourceforge.net/) binary. The pipeline takes a JuMP model, runs the solver at 60+ decimal digits, and hands the solution back keyed by the original JuMP variables — no manual block/row/col bookkeeping. 

I made this package for teaching a course on computer assisted algorithm design that required solving SDPs to high precision and sdpa-gmp was a promising candidate to that goal. However, in my experiments I have found `sdpa-gmp` to work well for smaller sized problems only (e.g., for a full PEP, it usually works for iteration budget $N \leq 3$). In any case, I am keeping the package in case it is helpful for someone else. Also currently it works only for MacOS, where I tried the a pacakge. 

```julia
using JuMP, JuMP2Sdpagmp

model = Model()
@variable(model, X[1:13, 1:13], PSD)
@constraint(model, sum(X[i, i] for i in 1:13) == 5)
@objective(model, Min, 0)

result = optimize_via_JuMP2Sdpagmp(model; precision = 300)

result[:X][1, 1]     # BigFloat ≈ 5/13 to ~90 decimal digits
result[X[1, 1]]      # same BigFloat, indexed by VariableRef
result.phase         # :optimal
```

## Setup on a new Mac

First-time setup on a fresh Apple Silicon Mac, end-to-end:

1. **Check platform.** The bundled auto-build supports macOS on Apple
   Silicon (arm64) only. Intel Macs and Linux must build `sdpa_gmp`
   manually (see [Manual build](#manual-build-fallback)) and point
   `ENV["JULIA_SDPA_GMP_PATH"]` at the result.

2. **Install system prerequisites via Homebrew.** Both the automated build
   (`ensure_built()`) and the manual build need the same packages:

   ```bash
   brew install gmp autoconf automake libtool
   ```

3. **Install Julia 1.12.x.** Verified on 1.12.6. Older Julia may work but
   isn't tested.

4. **Get the repository** (anywhere; spaces in paths are supported):

   ```bash
   git clone <repo-url> ~/JuMP2Sdpagmp     # or copy the directory
   ```

5. **Instantiate Julia dependencies.** From a Julia REPL:

   ```julia
   using Pkg
   Pkg.activate("/absolute/path/to/your/JuMP2Sdpagmp")   # substitute your path
   Pkg.instantiate()
   ```

6. **Build the `sdpa_gmp` binary** from the bundled tarball:

   ```julia
   using JuMP2Sdpagmp
   JuMP2Sdpagmp.ensure_built()   # ~27 s on M-series; writes to ~/.julia/scratchspaces/…
   ```

7. **Run the test suite** to confirm everything works:

   ```bash
   julia --project=/absolute/path/to/your/JuMP2Sdpagmp test/runtests.jl
   # Expect: 283/283 pass (~9s)
   ```

After step 6, the locator at [`src/binary.jl`](src/binary.jl) finds the
scratch-cached binary automatically — no environment variables needed.

### Artifact files

`optimize_via_JuMP2Sdpagmp` writes `problem.mof.json`, `problem.dat-s`,
`param.sdpa`, `problem.out`, and `solver.log` next to the Julia file that
calls it. In REPL, notebook, and `julia -e` sessions, there is no caller file,
so the fallback is `pwd()`.

Paths with spaces are supported for the package checkout, caller script,
explicit `work_dir`, and solver artifact files. If you pass `work_dir`, that
directory is created if needed and is always preserved.

## Installation

The package is not in the General registry. Use it directly from this
checkout:

```julia
] add https://github.com/Shuvomoy/JuMP2Sdpagmp.jl
```


## API reference

### `optimize_via_JuMP2Sdpagmp(model::JuMP.Model; kwargs...) → SDPAGMPResult`

The full pipeline: `write_to_file → .mof.json → .dat-s → sdpa_gmp → .out →
parse → reconstruct per-VariableRef BigFloat values`.

**Exporter options** (see `export_datsparse_generic`):

| Kwarg | Default | Meaning |
|---|---|---|
| `normalize` | `nothing` | `(block_idx, value)` adds `trace(block) = value` to pick a non-trivial vertex |
| `free_reg` | `0.0` | ε·Σ(p+q) regularizer on free-variable splits; set ~`1e-3` for `min 0` with free vars |

**Solver options** (written to `param.sdpa`):

| Kwarg | Default | Meaning |
|---|---|---|
| `maxIteration` | `200` | interior-point iteration cap |
| `epsilonStar` | `1e-30` | convergence tolerance on primal-dual gap |
| `epsilonDash` | `1e-30` | convergence tolerance on feasibility |
| `lambdaStar` | `1e4` | initial scale for X₀ = λ·I |
| `omegaStar` | `2.0` | > 1 |
| `betaStar`, `betaBar`, `gammaStar` | `0.1, 0.3, 0.9` | centering/step parameters |
| `lowerBound`, `upperBound` | `±1e5` | objective bracket |
| `precision` | `200` | MPFR bits (200 ≈ 60 digits, 300 ≈ 90, 600 ≈ 180) |

The `precision` kwarg controls **both** the MPFR bits inside the binary and
Julia's `BigFloat` precision at parse time, so there's no possibility of a
parser/binary mismatch that silently truncates **output** digits. (Input
data is a separate concern — see the [Float64 input caveat](#why-this-exists)
below.)

**Runtime options**:

| Kwarg | Default | Meaning |
|---|---|---|
| `sdpa_gmp_path` | `nothing` | explicit binary path (overrides locator chain) |
| `work_dir` | `nothing` (→ caller Julia file directory, or `pwd()`) | where `.mof.json`, `.dat-s`, `param.sdpa`, `.out`, `solver.log` are written |
| `keep_artifacts` | `true` | `false` + omitted `work_dir` removes generated files on success |
| `verbose` | `true` | tee SDPA-GMP's merged stdout/stderr to Julia `stdout` while also writing `solver.log` |

**Termination**: the call returns an `SDPAGMPResult` for every terminating
phase — inspect `result.phase` to branch on `:optimal`, `:infeasible`,
`:no_info`, etc. Throws only on subprocess failure or invalid inputs.

### `SDPAGMPResult`

```julia
struct SDPAGMPResult
    phase          :: Symbol                     # :optimal, :infeasible, …
    sense          :: MOI.OptimizationSense      # from the JuMP model
    precision_bits :: Int                        # MPFR bits at parse time

    primal_obj     :: BigFloat                   # sense-corrected
    dual_obj       :: BigFloat
    raw_primal_obj :: BigFloat                   # as SDPA reports it
    raw_dual_obj   :: BigFloat

    xVec           :: Vector{BigFloat}           # dual y (length = mDim)
    xMat_Z         :: Vector{Array{BigFloat}}    # DUAL slack Z (NOT primal!)
    yMat_X         :: Vector{Array{BigFloat}}    # PRIMAL X  (NOT dual!)

    blockstruct    :: Vector{Int}
    varrefs        :: Dict{MOI.VariableIndex, VarRefG}
    scalar_values  :: Dict{JuMP.VariableRef, BigFloat}
    container_values :: Dict{Symbol, Any}        # keyed by @variable binding name

    solver_info    :: Dict{Symbol, String}       # iteration, mu, main_loop_time, …
    artifact_dir   :: String                     # where the .mof.json / .out live
end
```

**Three indexing overloads**:

```julia
r[v]                  # VariableRef → BigFloat (a scalar primal value)
r[[X[i,j] for i,j])]  # array of VariableRefs → shape-matching Array{BigFloat}
r[:X]                 # container binding → Array/Vector/Symmetric{BigFloat}
```

Container reassembly handles `VariableRef`, `Array{VariableRef}`,
`Vector{VariableRef}`, `Symmetric{VariableRef}` (PSD matrices), and
`JuMP.Containers.DenseAxisArray{VariableRef}`. `SparseAxisArray` emits a
warning and is skipped in v0.1 — per-element values are still in
`scalar_values`.

**Critical naming note**: SDPA-GMP's `.out` file uses legacy names where the
`xMat = ...` section contains the **DUAL** slack Z and the `yMat = ...`
section contains the **PRIMAL** X. The struct fields `xMat_Z` and
`yMat_X` carry the correction in their names to prevent confusion. For
downstream work you almost always want `yMat_X` (or better yet,
`scalar_values` / `container_values`).

### `SDPAGMPOptions`

Kwarg-struct mirroring `param.sdpa`. `optimize_via_JuMP2Sdpagmp` builds one
internally from its own kwargs, but you can construct and serialize one
directly for manual workflows:

```julia
using JuMP2Sdpagmp: SDPAGMPOptions, write_param_sdpa

opts = SDPAGMPOptions(precision = 600, maxIteration = 500, epsilonStar = 1e-50)
write_param_sdpa(opts, "/tmp/my_params.sdpa")
```

Validates invariants (`omegaStar > 1`, `betaStar ≤ betaBar`, `precision ≥ 64`,
…) and throws `ArgumentError` on violation — the 2009 binary silently
produces garbage on invalid input.

## Binary management

### Locator chain

`locate_sdpa_gmp_binary(; explicit_path=nothing, allow_build=true)` resolves
in order:

1. Explicit `sdpa_gmp_path` kwarg (throws if not executable)
2. `ENV["JULIA_SDPA_GMP_PATH"]`
3. `joinpath(homedir(), "local", "sdpa-gmp-7.1.3", "sdpa_gmp")` — the documented per-user install
4. Scratch-cached build (`~/.julia/scratchspaces/.../sdpa-gmp-7.1.3/sdpa_gmp`)
5. `ensure_built()` — lazy build from bundled tarball (macOS arm64 only)

The per-user local install is preferred over the Scratch cache because it
survives Julia version upgrades, package reinstalls, and `~/.julia` resets,
and it's usable outside Julia (shell, other tooling).

### Automated build (`ensure_built()`)

If you ever need to rebuild from the bundled tarball (fresh machine,
different platform once we support one, local binary wiped), call:

```julia
using JuMP2Sdpagmp
JuMP2Sdpagmp.ensure_built()
```

This runs the full patch-and-`make` recipe inside a
`Scratch.@get_scratch!`-managed directory. It **never touches anything
outside** `~/.julia/scratchspaces/<JuMP2Sdpagmp-uuid>/sdpa_gmp_build/` —
guarded by `_assert_inside_scratch` before every `rm`/extract/sed/cp. No
`brew install` is invoked; missing tools produce a `brew install …` hint
and abort.

Verified end-to-end build time on Apple Silicon M-series: **~27 seconds**.

To clear the scratch build: `Scratch.clear_scratchspaces!(JuMP2Sdpagmp)`.

> ⚠️ **Input data is currently funneled through Float64.** The exporter
> writes constraint coefficients and RHS values via `string(::Float64)`
> ([src/exporter.jl](src/exporter.jl)), so a model with non-Float64-exact
> inputs (e.g., `tr(X) == 1/3`) caps achievable accuracy at ~16 decimal
> digits regardless of the `precision` kwarg. The 60+ digit capability
> applies to algebraically-exact problems whose data is already
> representable in Float64; ingesting high-precision input coefficients
> would require a `GenericModel{BigFloat}` path that does not yet exist.

## What's in this repository

| Path | Role |
|---|---|
| `src/JuMP2Sdpagmp.jl` | Module entry point |
| `src/entrypoint.jl` | `optimize_via_JuMP2Sdpagmp` — the full pipeline |
| `src/result.jl` | `SDPAGMPResult` + `getindex` + `show` + container reassembly |
| `src/options.jl` | `SDPAGMPOptions` + `write_param_sdpa` |
| `src/bridge.jl` | JuMP↔MOI name-based identity round-trip |
| `src/exporter.jl` | Model-agnostic JuMP/MOI → SDPA-sparse exporter |
| `src/parser.jl` | `sdpa_gmp` `.out` → `BigFloat` arrays parser |
| `src/solver_runner.jl` | Subprocess wrapper + phase/metadata extraction |
| `src/binary.jl` | Binary locator with the fallback chain above |
| `src/build_from_tarball.jl` | `ensure_built()` — scratch-confined build automation |
| `deps/sdpa-gmp-7.1.3.tar.gz` | Bundled upstream source (2009) |
| `test/`, `examples/` | Test suite and a runnable marquee example |

## Advanced / low-level API

The full pipeline is great for 90% of use cases, but when you need finer
control (e.g., writing `.dat-s` by hand, running a solve with a pre-existing
file, parsing output from an external run), the primitives are exported:

### `export_datsparse_generic(src, out; normalize=nothing, free_reg=0.0)`

Model → `.dat-s`. `src` is either a path to a `.mof.json` or a MOI model.
Returns `(varrefs, blockstruct, n_equalities)`:

- `varrefs :: Dict{MOI.VariableIndex, VarRefG}` — maps each MOI variable to
  its position in the SDPA sparse structure. `VarRefG` has three concrete
  subtypes:
  - `PSDEntryG(block_idx, row, col)` — upper-triangle entry of a PSD block
  - `LPEntryG(lp_pos)` — a nonnegative scalar in the LP block
  - `FreeSplitG(p_lp_pos, q_lp_pos)` — a free scalar represented as `x = p − q`
- `blockstruct :: Vector{Int}` — `[n1, n2, …, nk, -lp_len]`, the SDPA block
  structure (positive = PSD size, negative = LP length)
- `n_equalities :: Int` — equality constraints after rank-deficient row
  filtering via pivoted QR

Handles `MIN_SENSE` via `F_0` sign flip automatically. Rank-deficient rows
dropped via pivoted QR on the constraint Jacobian (drops rows that would
singularize SDPA's Schur complement).

### `parse_sdpa_out(path, blockstruct)`

`.out` → `(primalobj, dualobj, xVec, xMat_Z, yMat_X)`. All BigFloats respect
the current `setprecision(BigFloat, …)` setting. See the struct field docs
above for the `xMat_Z` / `yMat_X` naming caveat.

### `run_sdpa_gmp(binary, dat_s, out, param; stdout_log=nothing, tee_to_stdout=false)`

Subprocess wrapper for `sdpa_gmp -ds <dat_s> -o <out> -p <param>`. Paths with
spaces are passed as structured command arguments. Merges solver stdout and
stderr into `stdout_log` if given; discards otherwise. With
`tee_to_stdout=true`, that same merged stream is also printed live to
Julia's current `stdout`.

### Putting it together by hand

```julia
using JuMP, JuMP2Sdpagmp
using JuMP2Sdpagmp: export_datsparse_generic, parse_sdpa_out,
                     locate_sdpa_gmp_binary, run_sdpa_gmp,
                     SDPAGMPOptions, write_param_sdpa,
                     with_unique_names, build_name_to_moi,
                     resolve_varref_g, primal_value

# ... build a JuMP model `m` ...

workdir = mktempdir()
mof   = joinpath(workdir, "problem.mof.json")
dats  = joinpath(workdir, "problem.dat-s")
param = joinpath(workdir, "param.sdpa")
out   = joinpath(workdir, "problem.out")

with_unique_names(m) do jumpref_to_name
    JuMP.write_to_file(m, mof)
    moi_src = JuMP2Sdpagmp._to_moi_model(mof)
    name_to_moi = build_name_to_moi(moi_src)

    varrefs, blockstruct, _ = export_datsparse_generic(moi_src, dats)
    write_param_sdpa(SDPAGMPOptions(precision=256), param)

    run_sdpa_gmp(locate_sdpa_gmp_binary(), dats, out, param)

    setprecision(BigFloat, 256) do
        primalobj, dualobj, xVec, xMat_Z, yMat_X =
            parse_sdpa_out(out, blockstruct)

        for v in JuMP.all_variables(m)
            ref = resolve_varref_g(v, jumpref_to_name, name_to_moi, varrefs)
            val = primal_value(ref, yMat_X, blockstruct)
            println(JuMP.name(v), " = ", val)
        end
    end
end
```

## SDPA-sparse format in 60 seconds

`sdpa_gmp` reads plain-text files like:

```text
mDim               # number of linear equality constraints
nBlock             # number of diagonal blocks of the primal X
blockStruct        # space-separated; positive = PSD cone of that size,
                   # negative = LP block of |size| nonnegative scalars
b_1 b_2 ... b_m    # RHS vector, one line
k block i j value  # one line per nonzero entry of A_k or F_0 (when k=0)
...
```

### Semantics

```text
Primal (what SDPA computes):
    min  ⟨F_0, X⟩
    s.t. ⟨A_k, X⟩ = b_k     for k = 1..mDim
         X ⪰ 0              (block-diagonal)

Dual:
    max  b^T y
    s.t. F_0 − Σ y_k A_k ⪰ 0
```

- Row `k = 0` entries define `F_0`.
- Rows `k ≥ 1` define the equality matrices `A_k`.
- `b_k` is the right-hand side of the `k`-th equality.
- LP block of size `-s` is a diagonal `s × s` block of nonnegative scalars.

### Maximize vs. minimize

SDPA-sparse is nominally a max-form dual view. To minimize `⟨C, X⟩`, negate
`F_0`. `export_datsparse_generic` handles that sign flip automatically when
the MOI sense is `MIN_SENSE`; `optimize_via_JuMP2Sdpagmp` then un-flips the
reported objective so `result.primal_obj` tracks the user's min/max
directly.

### Example: `min 0 s.t. trace(X) = 5, X ⪰ 0` for `X ∈ S^13`

```text
1
1
13
5.0
1 1 1 1 1.0
1 1 2 2 1.0
1 1 3 3 1.0
...
1 1 13 13 1.0
```

No `k = 0` rows means `F_0 = 0`, pure feasibility.

## Manual build (fallback)

`ensure_built()` automates all of this. The manual recipe is kept as
reference; it's exactly what `build_from_tarball.jl` runs, just by hand.

### Prerequisites

```bash
brew install gmp autoconf automake libtool
```

### Unpack to a local directory

```bash
mkdir -p ~/local
cp deps/sdpa-gmp-7.1.3.tar.gz ~/local/
cd ~/local && tar -xzf sdpa-gmp-7.1.3.tar.gz && cd sdpa-gmp-7.1.3
```

### Replace 2009 `config.sub` / `config.guess`

```bash
cp /opt/homebrew/share/automake-1.18/config.sub  .
cp /opt/homebrew/share/automake-1.18/config.guess .
```

(Adjust `automake-1.18` for your Homebrew version.)

### Patch C++11 string-literal concatenations

```bash
sed -i '' -E 's/P_FORMAT"/P_FORMAT "/g; s/"P_FORMAT/" P_FORMAT/g' \
    sdpa_struct.cpp sdpa_io.cpp
```

### Build SPOOLES

```bash
cd spooles
rm -rf build && make   # first build will fail; that's expected
sed -i '' -E 's/-funroll-all-loops/-Wno-int-conversion -Wno-implicit-function-declaration -Wno-implicit-int -Wno-return-type/' \
    build/Make.inc
cd build && make global -f makefile
cp spooles.a libspooles.a
cd ../..
```

### Configure and build

```bash
./configure \
    --with-gmp-includedir=/opt/homebrew/opt/gmp/include \
    --with-gmp-libdir=/opt/homebrew/opt/gmp/lib
make -j$(sysctl -n hw.ncpu)
file sdpa_gmp  # should print: Mach-O 64-bit executable arm64
```

### Smoke test

```bash
./sdpa_gmp \
    -ds example1.dat-s \
    -o  /tmp/example1.out \
    -p  param.sdpa
# Expect: phase.value = pdOPT, objValPrimal ≈ -41.9
```

## Common pitfalls

### Cholesky fails at iteration 0/1 with `info = N :: not positive definite`

The Schur complement has a null direction. Usual causes:

- **Rank-deficient constraint matrix.** The exporter already drops these
  via pivoted QR, but if you hand-roll a `.dat-s`, watch for it.

- **Free variables creating primal recession.** If you split `x = p − q`
  without penalizing either side, `(p, q) → (p+t, q+t)` is an unbounded
  primal direction. Pass `free_reg = 1e-3` (or similar) to
  `optimize_via_JuMP2Sdpagmp` to add a `ε·Σ(p+q)` penalty.

- **Initial scale too large.** Default `lambdaStar = 1e4` can make
  `X₀ = 1e4·I` and produce huge initial residuals. Lower to `1.0` via the
  kwarg.

### Solver converges to the trivial all-zero vertex

For `min 0` with a homogeneous-ish equality system, the central path can
terminate at the analytic center — often the origin. Pin entries to known
values, or use `normalize = (block_idx, value)` to add a
`trace(block) = value` constraint.

### `pdINF` on a feasible-looking problem


In some cases we can observe boundary-feasible termination for that problem family, not a
universal guarantee. Check block eigenvalues of `yMat_X` to confirm.

### All parsed numbers look huge or weird

You probably read `xMat_Z` (the dual slack) instead of `yMat_X` (the
primal). Use `result.yMat_X` or — better — `result[:X]` / `result[X]`.

### MOF file uses `dimension` instead of `side_dimension`

Some older MOF writers emit `PositiveSemidefiniteConeTriangle` sets with
`"dimension"` instead of the v1.7-schema key `"side_dimension"`. Julia MOI
is strict here. Patch the JSON key before handing to the pipeline.

### MOF PSD cone variables listed in row-major order

Some non-MOI writers emit upper-triangle variables in row-major order,
while MOI expects column-major upper-triangle. Reorder before export or
the reconstructed matrix will be garbled. JuMP's own `write_to_file` does
this correctly — the issue only shows up with external writers.

## References

- [SDPA-sparse format](https://sdpa.sourceforge.net/data.html)
- [SDPA family documentation](https://sdpa.sourceforge.net/)
- Test output reference: `test/fixtures/param.sdpa` (bundled `param.sdpa`)
