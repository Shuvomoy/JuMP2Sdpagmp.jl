# Parse the SDPA-GMP .out file produced by the `sdpa_gmp` binary. Returns
# block-structured primal and dual iterates at full MPFR precision (parsed as
# BigFloat, which will retain whatever precision Julia's BigFloat is set to
# at parse time — call setprecision(BigFloat, nbits) beforehand).
#
# The .out format is ASCII and looks like:
#
#    xVec =
#    {a, b, c, ...}
#    xMat =
#    { { {r1c1,r1c2,...},{r2c1,r2c2,...},... },      # PSD block (symmetric)
#      { {r1c1,...},{r2c1,...},... },
#      { d1, d2, ..., ds } }                          # LP diagonal block
#    yMat = ...
#
# For PSD blocks, each inner element is a row of the full symmetric matrix.
# For LP blocks (negative blockstruct), the inner element is a flat list.
#
# Lives inside the JuMP2Sdpagmp module.

# --- tokenizer -----------------------------------------------------------

"""
    _tokenize(s) → Vector{String}

Split `s` into tokens: `{`, `}`, `,`, or number-literals. Whitespace
ignored. MPFR number literals look like `+1.234e+56` with optional sign.
"""
function _tokenize(s::AbstractString)
    toks = String[]
    i = 1
    n = lastindex(s)
    while i <= n
        c = s[i]
        if isspace(c)
            i = nextind(s, i)
        elseif c == '{' || c == '}' || c == ','
            push!(toks, string(c))
            i = nextind(s, i)
        else
            j = i
            while j <= n && !(isspace(s[j]) || s[j] == ',' || s[j] == '{' || s[j] == '}')
                j = nextind(s, j)
            end
            push!(toks, s[i:prevind(s, j)])
            i = j
        end
    end
    toks
end

# --- recursive descent parser --------------------------------------------

mutable struct _ParseCtx
    toks::Vector{String}
    pos::Int
end
_peek(c::_ParseCtx) = c.pos <= length(c.toks) ? c.toks[c.pos] : ""
_consume(c::_ParseCtx) = (t = c.toks[c.pos]; c.pos += 1; t)

"Parses either a scalar BigFloat or a nested {...} list."
function _parse_node(c::_ParseCtx)
    t = _peek(c)
    if t == "{"
        _consume(c)
        items = Any[]
        while _peek(c) != "}"
            push!(items, _parse_node(c))
            if _peek(c) == ","
                _consume(c)
            end
        end
        _consume(c)  # closing }
        return items
    else
        return parse(BigFloat, _consume(c))
    end
end

# --- public API ----------------------------------------------------------

"""
    parse_sdpa_out(path, blockstruct) → (primalobj, dualobj, xVec, xMat_dual_Z, yMat_primal_X)

`blockstruct` is the vector of block sizes (positive for PSD, negative for LP).

**IMPORTANT naming clarification**: SDPA-GMP's `.out` file uses legacy names
where the `xMat = ...` section contains the **DUAL** slack matrix Z and the
`yMat = ...` section contains the **PRIMAL** matrix X. This function returns
them in the same order they appear in the file (xMat first, yMat second);
callers who want the primal iterate should use the *fifth* return value.

Returns:
  primalobj       :: BigFloat
  dualobj         :: BigFloat
  xVec            :: Vector{BigFloat}     (length = mDim, dual free vars y)
  xMat_dual_Z     :: Vector{Array{BigFloat}}  (DUAL slack blocks — NOT primal!)
  yMat_primal_X   :: Vector{Array{BigFloat}}  (PRIMAL iterate blocks — this is X)
"""
function parse_sdpa_out(path::AbstractString, blockstruct::Vector{Int})
    text = read(path, String)

    # Extract primalobj / dualobj via line-scan
    primalobj = dualobj = BigFloat(NaN)
    for line in eachline(path)
        m = match(r"^\s*objValPrimal\s*=\s*([+\-0-9eE.]+)", line)
        if m !== nothing
            primalobj = parse(BigFloat, m.captures[1])
            continue
        end
        m = match(r"^\s*objValDual\s*=\s*([+\-0-9eE.]+)", line)
        if m !== nothing
            dualobj = parse(BigFloat, m.captures[1])
            continue
        end
    end

    # Refuse to silently surface NaN. A missing line means the .out file is
    # malformed (truncated, wrong format, solver crash before convergence) —
    # downstream consumers should not have to second-guess.
    isnan(primalobj) && error("$path: missing `objValPrimal = …` line")
    isnan(dualobj)   && error("$path: missing `objValDual = …` line")

    # Carve out each of the three sections.
    function _section(start_marker)
        si = findfirst(start_marker, text)
        si === nothing && error("missing `$start_marker` in $path")
        # Find the end marker — next keyword at column 0 of its line or EOF.
        after = text[last(si) + 1:end]
        candidates = (
            findfirst("\nxVec =", after),
            findfirst("\nxMat =", after),
            findfirst("\nyMat =", after),
            findfirst("\n    main loop time", after),
            findfirst("\nphase.value", after),
        )
        end_rel = minimum(first(x) for x in candidates if x !== nothing; init=length(after))
        text[last(si) + 1 : last(si) + end_rel]
    end

    function _parse_section(body)
        toks = _tokenize(body)
        ctx = _ParseCtx(toks, 1)
        _parse_node(ctx)
    end

    xvec_body = _section("xVec =")
    xmat_body = _section("xMat =")
    ymat_body = _section("yMat =")

    # SDPA .out writes adjacent blocks as `}{` with no comma; insert one so
    # the parser can treat the whole section as a single list. (Same
    # technique as Dostert's `stringnormalize`.)
    xmat_body = replace(xmat_body, r"\}\s*\{" => "},{")
    ymat_body = replace(ymat_body, r"\}\s*\{" => "},{")

    xVec_raw = _parse_section(xvec_body)
    xVec = collect(BigFloat, xVec_raw)

    xmat_outer = _parse_section(xmat_body)  # Vector of blocks
    @assert length(xmat_outer) == length(blockstruct) "xMat has $(length(xmat_outer)) blocks, expected $(length(blockstruct))"
    xMat = Vector{Array{BigFloat}}(undef, length(blockstruct))
    for (bi, bs) in enumerate(blockstruct)
        xMat[bi] = _to_block(xmat_outer[bi], bs)
    end

    ymat_outer = _parse_section(ymat_body)
    @assert length(ymat_outer) == length(blockstruct) "yMat has $(length(ymat_outer)) blocks, expected $(length(blockstruct))"
    yMat = Vector{Array{BigFloat}}(undef, length(blockstruct))
    for (bi, bs) in enumerate(blockstruct)
        yMat[bi] = _to_block(ymat_outer[bi], bs)
    end

    primalobj, dualobj, xVec, xMat, yMat
end

# Convert a parsed block (nested lists of BigFloat) to either Matrix{BigFloat}
# (PSD block) or Vector{BigFloat} (LP block), depending on `bs` sign.
function _to_block(node, bs::Int)
    if bs > 0
        n = bs
        M = Matrix{BigFloat}(undef, n, n)
        length(node) == n || error("PSD block size mismatch: expected $n rows, got $(length(node))")
        if !isempty(node) && node[1] isa AbstractVector
            for i = 1:n, j = 1:n
                M[i, j] = node[i][j]
            end
        else
            # Rare diagonal-only representation.
            M .= zero(BigFloat)
            for i = 1:n
                M[i, i] = node[i]
            end
        end
        return M
    else
        n = -bs
        length(node) == n || error("LP block size mismatch: expected $n entries, got $(length(node))")
        return [BigFloat(x) for x in node]
    end
end
