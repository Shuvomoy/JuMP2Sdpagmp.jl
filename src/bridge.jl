# JuMP ↔ MOI identity round-trip via variable name strings.
#
# Problem: after `JuMP.write_to_file(model, mof_path)`, the MOI model
# reloaded from the MOF JSON has *fresh* `MOI.VariableIndex` values. They do
# NOT match `JuMP.index(v)` in the user's original model. The exporter
# works on the reloaded MOI model and keys its VarRefG classification by
# those fresh indices.
#
# Bridge: JuMP writes `MOI.VariableName` for every variable into MOF; we
# read it back on the other side. JuMP.VariableRef → name → reloaded
# MOI.VariableIndex → VarRefG is the full chain.

"""
    with_unique_names(f, model::JuMP.Model)

Run `f(jumpref_to_name::Dict{VariableRef, String})` with every variable in
`model` bearing a unique, non-empty name. Variables with empty JuMP names
are temporarily given synthesized names of the form `_autov_<idx>`. All
original names are restored when `f` returns (even on exception).

Throws `ArgumentError` if the model has duplicate variable names, which
would silently collapse through the MOF round-trip.
"""
function with_unique_names(f, model::JuMP.Model)
    vars = JuMP.all_variables(model)
    old_names = Dict{JuMP.VariableRef, String}(v => JuMP.name(v) for v in vars)
    jumpref_to_name = Dict{JuMP.VariableRef, String}()
    try
        for v in vars
            nm = JuMP.name(v)
            if isempty(nm)
                nm = "_autov_" * string(JuMP.index(v).value)
                JuMP.set_name(v, nm)
            end
            jumpref_to_name[v] = nm
        end
        _assert_unique_names(jumpref_to_name)
        return f(jumpref_to_name)
    finally
        for v in vars
            JuMP.set_name(v, old_names[v])
        end
    end
end

function _assert_unique_names(jumpref_to_name::Dict{JuMP.VariableRef, String})
    seen = Set{String}()
    dups = String[]
    for nm in values(jumpref_to_name)
        if nm in seen
            push!(dups, nm)
        else
            push!(seen, nm)
        end
    end
    isempty(dups) ||
        throw(ArgumentError("JuMP model has duplicate variable names: $(sort(unique(dups)))"))
    return nothing
end

"""
    build_name_to_moi(moi_src) :: Dict{String, MOI.VariableIndex}

Walk the reloaded MOI model and index its variables by name. Skips
unnamed variables. Throws if the model contains duplicate names (which
would indicate the MOF round-trip malformed the model or the source was
invalid).
"""
function build_name_to_moi(moi_src::MOI.ModelLike)
    name_to_moi = Dict{String, MOI.VariableIndex}()
    for vi in MOI.get(moi_src, MOI.ListOfVariableIndices())
        nm = MOI.get(moi_src, MOI.VariableName(), vi)
        isempty(nm) && continue
        haskey(name_to_moi, nm) &&
            throw(ArgumentError("reloaded MOI model has duplicate variable name: $nm"))
        name_to_moi[nm] = vi
    end
    return name_to_moi
end

"""
    resolve_varref_g(v, jumpref_to_name, name_to_moi, varrefs) :: VarRefG

Bridge a `JuMP.VariableRef` through its name to the corresponding
`VarRefG` entry produced by the exporter. Throws `ArgumentError` with a
specific diagnostic at whichever step of the chain fails.
"""
function resolve_varref_g(
    v               :: JuMP.VariableRef,
    jumpref_to_name :: Dict{JuMP.VariableRef, String},
    name_to_moi     :: Dict{String, MOI.VariableIndex},
    varrefs         :: Dict{MOI.VariableIndex, VarRefG},
)
    nm = get(jumpref_to_name, v, nothing)
    nm === nothing && throw(ArgumentError(
        "JuMP variable $v has no name in jumpref_to_name (call inside with_unique_names)"
    ))
    mi = get(name_to_moi, nm, nothing)
    mi === nothing && throw(ArgumentError(
        "JuMP variable name '$nm' not found in reloaded MOI model"
    ))
    ref = get(varrefs, mi, nothing)
    ref === nothing && throw(ArgumentError(
        "MOI variable $mi (name '$nm') not classified by exporter"
    ))
    return ref
end
