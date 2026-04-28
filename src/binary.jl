# Binary discovery for the sdpa_gmp solver.
#
# Resolution chain (first hit wins):
#   1. explicit `sdpa_gmp_path` kwarg
#   2. ENV["JULIA_SDPA_GMP_PATH"]
#   3. ~/local/sdpa-gmp-7.1.3/sdpa_gmp (the documented per-user install)
#   4. Scratch-cached build at <scratch>/sdpa-gmp-7.1.3/sdpa_gmp
#   5. ensure_built() — lazy build from the bundled tarball (if allowed)
#
# The documented local install is preferred over the Scratch cache because:
#   - it survives Julia version upgrades, package reinstalls, and ~/.julia resets
#   - it's usable outside Julia (shell, Python, other tooling)
#   - it matches the README's documented workflow

const _DOCUMENTED_LOCAL_BINARY = joinpath(homedir(), "local", "sdpa-gmp-7.1.3", "sdpa_gmp")
const _SCRATCH_KEY = "sdpa_gmp_build"

_scratch_root()     = @get_scratch!(_SCRATCH_KEY)
_scratch_workdir()  = joinpath(_scratch_root(), "sdpa-gmp-7.1.3")
_scratch_binary()   = joinpath(_scratch_workdir(), "sdpa_gmp")

function _is_executable(path::AbstractString)
    isfile(path) || return false
    info = try stat(path) catch; return false end
    return (info.mode & 0o111) != 0
end

"""
    locate_sdpa_gmp_binary(; explicit_path=nothing, allow_build=true) :: String

Return an absolute path to a working `sdpa_gmp` executable.

Resolution order (first hit wins):

  1. `explicit_path` if given (throws if not executable)
  2. `ENV["JULIA_SDPA_GMP_PATH"]` (throws if set but not executable)
  3. `joinpath(homedir(), "local", "sdpa-gmp-7.1.3", "sdpa_gmp")`
     (the documented per-user install)
  4. Scratch-cached build (`~/.julia/scratchspaces/.../sdpa-gmp-7.1.3/sdpa_gmp`)
  5. `ensure_built()` — extract the bundled tarball and build, if
     `allow_build=true` and the platform is supported

Throws with actionable instructions if none of the above yields an executable.
"""
function locate_sdpa_gmp_binary(; explicit_path=nothing, allow_build::Bool = true)
    if explicit_path !== nothing
        _is_executable(explicit_path) && return abspath(explicit_path)
        throw(ArgumentError("sdpa_gmp_path = $(repr(explicit_path)) is not an executable file"))
    end

    env = get(ENV, "JULIA_SDPA_GMP_PATH", "")
    if !isempty(env)
        _is_executable(env) && return abspath(env)
        error("JULIA_SDPA_GMP_PATH = $(repr(env)) is not an executable file")
    end

    _is_executable(_DOCUMENTED_LOCAL_BINARY) && return _DOCUMENTED_LOCAL_BINARY

    scratch_bin = _scratch_binary()
    _is_executable(scratch_bin) && return scratch_bin

    if allow_build
        ensure_built()
        _is_executable(scratch_bin) && return scratch_bin
    end

    error("""
    No usable sdpa_gmp binary found. Options:
      • Set ENV["JULIA_SDPA_GMP_PATH"] to an existing executable
      • Pass sdpa_gmp_path = "..." to optimize_via_JuMP2Sdpagmp
      • Call JuMP2Sdpagmp.ensure_built() to build from the bundled tarball
      • Build manually per README.md §Step 1 and place at
        $_DOCUMENTED_LOCAL_BINARY
    """)
end
