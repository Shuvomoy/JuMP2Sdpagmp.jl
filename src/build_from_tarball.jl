# Build the 2009 sdpa-gmp-7.1.3 source into a working binary inside a
# Scratch.jl-managed directory. Never writes outside that scratch dir.
#
# Steps (all confined to `<scratch>/sdpa-gmp-7.1.3/`):
#   1. tar xzf deps/sdpa-gmp-7.1.3.tar.gz
#   2. copy modern config.sub / config.guess from Homebrew's automake
#   3. sed patches to sdpa_struct.cpp / sdpa_io.cpp (C++11 string literals)
#   4. SPOOLES: make (bootstrap, expected to fail), patch Make.inc, make global,
#      cp spooles.a → libspooles.a
#   5. ./configure --with-gmp-*
#   6. make -j$(Sys.CPU_THREADS)
#   7. verify: `file` output matches Mach-O arm64 + smoke-run example1

const _TARBALL = abspath(joinpath(@__DIR__, "..", "deps", "sdpa-gmp-7.1.3.tar.gz"))

# C++11 broke pre-standard string-literal concatenation: `"foo"MACRO"bar"` is
# now a user-defined literal. Patch `sdpa_struct.cpp` and `sdpa_io.cpp` to
# insert spaces between the literal and the macro.
const _CPP_PATCH_SEDSCRIPT = """s/P_FORMAT"/P_FORMAT "/g; s/"P_FORMAT/" P_FORMAT/g"""

# Bundled SPOOLES (1999) has K&R C that modern clang rejects. Relax the
# warnings by replacing `-funroll-all-loops` in SPOOLES' Make.inc.
const _SPOOLES_FLAG_SEDSCRIPT =
    "s/-funroll-all-loops/-Wno-int-conversion -Wno-implicit-function-declaration -Wno-implicit-int -Wno-return-type/"

const _BUILD_PREREQS = ["tar", "sed", "make", "file", "brew", "autoconf", "automake", "libtool"]

"""
    ensure_built() :: String

Build the bundled `sdpa-gmp-7.1.3` source into a working binary in a
Scratch.jl-managed cache directory, and return the absolute path of the
built binary.

Safety: every write is confined to `Scratch.scratch_dir(JuMP2Sdpagmp,
"sdpa_gmp_build")`. The user's pre-existing installations (e.g.,
`~/local/sdpa-gmp-7.1.3/`) are never touched.

Throws on platform mismatch, missing prerequisites, or build failure.
See `<scratch>/build.log` for verbose output on failure.
"""
function ensure_built()
    _assert_platform_supported()
    _check_prerequisites()

    scratch = _scratch_root()
    workdir = _scratch_workdir()
    binary  = _scratch_binary()
    _assert_inside_scratch(workdir, scratch)

    # Short-circuit: binary already built and fresher than the tarball.
    if isfile(binary) && mtime(binary) > mtime(_TARBALL)
        return binary
    end

    log = joinpath(scratch, "build.log")
    open(log, "w") do io
        println(io, "# sdpa_gmp build log — started ", Dates.now())
        println(io, "# scratch: ", scratch)
        println(io, "# tarball: ", _TARBALL)
    end

    try
        _clean_workdir(workdir, scratch)
        _extract_tarball(_TARBALL, scratch, log)
        _patch_config_files(workdir, log)
        _patch_cpp_literals(workdir, log)
        _build_spooles(workdir, log, scratch)
        _configure(workdir, log)
        _top_level_make(workdir, log)
        _verify_binary(binary, log)
        _smoke_test(workdir, log)
    catch e
        isfile(binary) && rm(binary; force=true)
        @error "sdpa_gmp build failed; see $log"
        rethrow()
    end

    @info "Built sdpa_gmp" binary log
    return binary
end

# --- platform / prereq guards --------------------------------------------

function _assert_platform_supported()
    if !(Sys.isapple() && Sys.ARCH === :aarch64)
        throw(ErrorException("""
        ensure_built(): automated build is only verified on macOS / Apple Silicon (arm64).
        Detected: $(Sys.KERNEL) / $(Sys.ARCH).

        For other platforms, build sdpa-gmp-7.1.3 manually per README.md §Step 1
        and set ENV["JULIA_SDPA_GMP_PATH"] to the resulting binary.
        """))
    end
end

function _check_prerequisites()
    missing_tools = String[]
    for tool in _BUILD_PREREQS
        try
            run(pipeline(`which $tool`; stdout=devnull, stderr=devnull))
        catch
            push!(missing_tools, tool)
        end
    end
    if !isempty(missing_tools)
        throw(ErrorException("""
        ensure_built(): missing build prerequisites: $(join(missing_tools, ", "))
        Suggested fix: brew install autoconf automake libtool gmp
        """))
    end
    # gmp specifically, via Homebrew
    local gmp_prefix
    try
        gmp_prefix = readchomp(`brew --prefix gmp`)
    catch e
        throw(ErrorException("""
        ensure_built(): could not locate Homebrew's gmp ($(sprint(showerror, e))).
        Suggested fix: brew install gmp
        """))
    end
    isdir(joinpath(gmp_prefix, "include")) || throw(ErrorException(
        "ensure_built(): gmp prefix $gmp_prefix has no include/ directory"))
    return nothing
end

# Refuse to touch anything outside the Scratch area.
function _assert_inside_scratch(path::AbstractString, scratch::AbstractString)
    p = abspath(path)
    s = abspath(scratch)
    (p == s || startswith(p, s * "/")) ||
        throw(ErrorException("safety violation: path $p is not inside scratch $s"))
    return nothing
end

# --- build steps ---------------------------------------------------------

function _clean_workdir(workdir::AbstractString, scratch::AbstractString)
    _assert_inside_scratch(workdir, scratch)
    isdir(workdir) && rm(workdir; recursive=true, force=true)
    return nothing
end

function _extract_tarball(tarball, dest, log)
    _run(Cmd(["tar", "-xzf", tarball, "-C", dest]), log, "extract tarball")
end

function _patch_config_files(workdir, log)
    share = "/opt/homebrew/share"
    isdir(share) || error("Homebrew automake share dir not found: $share")
    # Prefer the newest automake-X.Y directory; sort by (X, Y) numerically.
    dirs = filter(startswith("automake-"), readdir(share))
    isempty(dirs) && error("no automake-*/ directory found in $share")
    function _ver(name)
        m = match(r"automake-(\d+)\.(\d+)", name)
        m === nothing ? (0, 0) : (parse(Int, m.captures[1]), parse(Int, m.captures[2]))
    end
    src = joinpath(share, last(sort(dirs; by=_ver)))
    for file in ("config.sub", "config.guess")
        cp(joinpath(src, file), joinpath(workdir, file); force=true)
    end
    open(log, "a") do io
        println(io, "# copied config.sub + config.guess from ", src)
    end
end

function _patch_cpp_literals(workdir, log)
    for file in ("sdpa_struct.cpp", "sdpa_io.cpp")
        path = joinpath(workdir, file)
        isfile(path) || error("missing $path (expected in extracted tarball)")
        _run(Cmd(["sed", "-i", "", "-E", _CPP_PATCH_SEDSCRIPT, path]), log, "patch $file")
    end
end

function _build_spooles(workdir, log, scratch)
    spooles   = joinpath(workdir, "spooles")
    build_dir = joinpath(spooles, "build")
    _assert_inside_scratch(spooles, scratch)

    # Bootstrap: first `make` is expected to fail after extracting/patching.
    isdir(build_dir) && rm(build_dir; recursive=true, force=true)
    _run(`make`, log, "spooles: bootstrap make (expected to fail)";
         cwd=spooles, allow_fail=true)

    # Patch Make.inc flags.
    make_inc = joinpath(build_dir, "Make.inc")
    isfile(make_inc) ||
        error("spooles: bootstrap did not produce $make_inc — see $log")
    _run(Cmd(["sed", "-i", "", "-E", _SPOOLES_FLAG_SEDSCRIPT, make_inc]),
         log, "spooles: patch Make.inc")

    # Full spooles build.
    _run(`make global -f makefile`, log, "spooles: make global"; cwd=build_dir)

    # Rename archive: the top-level Makefile expects libspooles.a, build produces spooles.a.
    src_archive = joinpath(build_dir, "spooles.a")
    isfile(src_archive) || error("spooles: expected $src_archive after build")
    cp(src_archive, joinpath(build_dir, "libspooles.a"); force=true)
end

function _configure(workdir, log)
    gmp_prefix = readchomp(`brew --prefix gmp`)
    _run(`./configure --with-gmp-includedir=$gmp_prefix/include --with-gmp-libdir=$gmp_prefix/lib`,
         log, "./configure"; cwd=workdir)
end

function _top_level_make(workdir, log)
    _run(`make -j$(Sys.CPU_THREADS)`, log, "make"; cwd=workdir)
end

function _verify_binary(binary, log)
    isfile(binary) || error("sdpa_gmp binary not produced at $binary")
    file_out = readchomp(`file $binary`)
    open(log, "a") do io
        println(io, "# file: ", file_out)
    end
    contains(file_out, "Mach-O") || error("unexpected file type for $binary: $file_out")
    contains(file_out, "arm64")  || error("expected arm64 Mach-O, got: $file_out")
end

function _smoke_test(workdir, log)
    dat    = joinpath(workdir, "example1.dat-s")
    param  = joinpath(workdir, "param.sdpa")
    out    = joinpath(workdir, "smoke.out")
    binary = joinpath(workdir, "sdpa_gmp")
    isfile(dat)   || error("missing $dat (bundled with tarball)")
    isfile(param) || error("missing $param (bundled with tarball)")
    _run(Cmd([binary, "-ds", dat, "-o", out, "-p", param]),
         log, "smoke test: example1"; cwd=workdir)
    text = read(out, String)
    contains(text, "pdOPT") ||
        error("smoke test produced no `pdOPT` phase; see $out and $log")
end

# --- subprocess helper ---------------------------------------------------

function _run(cmd::Cmd, log::AbstractString, label::AbstractString = "";
              cwd::Union{Nothing, AbstractString} = nothing,
              allow_fail::Bool = false)
    cmd2 = cwd === nothing ? cmd : Cmd(cmd; dir=String(cwd))
    open(log, "a") do io
        println(io, "# === ", label, " — ", Dates.now())
        println(io, "# cmd: ", cmd2)
        cwd === nothing || println(io, "# cwd: ", cwd)
    end
    try
        run(pipeline(cmd2; stdout=log, stderr=log, append=true))
    catch e
        if allow_fail
            open(log, "a") do io
                println(io, "# (expected failure tolerated: ", sprint(showerror, e), ")")
            end
        else
            open(log, "a") do io
                println(io, "# ERROR: ", sprint(showerror, e))
            end
            rethrow()
        end
    end
    return nothing
end
