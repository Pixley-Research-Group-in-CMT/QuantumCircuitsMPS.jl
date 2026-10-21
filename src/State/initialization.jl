"""
Abstract type for initial state specifications.
"""
abstract type AbstractInitialState end

"""
    ProductState(; binary_int=nothing, binary_decimal=nothing, bitstring=nothing, spin_state=nothing)

Product state initialization for qubits/qudits. Exactly one parameter must be specified.

# Arguments (mutually exclusive)
- `binary_int::Integer`: Integer representation (e.g., 0, 1, 5)
- `binary_decimal::AbstractFloat`: Binary decimal notation (e.g., 0.101 = "101")
- `bitstring::AbstractString`: Explicit bitstring (e.g., "101")
- `spin_state::AbstractString`: ITensor state name applied uniformly to all sites, e.g. `"Z0"` for the S=1 m=0 state

# Site ordering
MSB at site 1, LSB at site L (CT.jl convention):
- `binary_int=1` with L=4 → "0001" → site 4 has "1"
- `bitstring="1000"` → site 1 has "1"

# Bit-to-level mapping (depends on `site_type`)
`binary_int`, `binary_decimal` and `bitstring` carry one bit per site, so on
a site with more than two levels a bit can only select two of them, and
which two depends on the site type:

| `site_type`             | bit `0`                  | bit `1`                                 |
|:------------------------|:-------------------------|:----------------------------------------|
| `"Qubit"`, `"S=1/2"`    | `"0"` = `"Up"` (level 0) | `"1"` = `"Dn"` (level 1)                |
| `"S=k/2"` (any spin S)  | `"Up"` = level 0, m = +S | `"Dn"` = level 2S, m = -S               |
| `"Qudit"`               | level 0                  | level 1                                 |
| `"Majorana"` (Gaussian) | pair parity +1           | pair parity -1 (pattern has length L÷2) |

On spin sites the bits select the two *extremal* levels, so for S > 1/2 bit
`1` is **not** level 1: on `"S=1"` it prepares m = -1 (level 2), whereas
`Projection(1)`, `BornProbability(site, 1)` and the outcomes logged by
`Measure` all mean level 1 (m = 0). The intermediate levels can only be
prepared uniformly, through `spin_state` (`"Z0"` for m = 0 on S=1). On
`"Qudit"` sites the bit is instead the zero-based level label as-is, so bit
`1` is level 1 and the top level d-1 is not reachable from a bit pattern.
The two readings coincide for d = 2. On the Gaussian backend bit `1` is an
occupied fermionic mode; see the Gaussian backend page for the Majorana-chain
pattern.

# Examples
```julia
# All-zero state (4 qubits)
ProductState(binary_int=0)

# Site 4 has "1", others "0"
ProductState(binary_int=1)

# Binary decimal: "101" (sites 1,3 have "1")
ProductState(binary_decimal=0.101)

# Explicit bitstring
ProductState(bitstring="1010")

# On S=1 sites: |Up, Dn, Up, Dn⟩ = levels (0, 2, 0, 2), i.e. m = (+1, -1, +1, -1)
ProductState(bitstring="0101")

# Uniform S=1 m=0 state
ProductState(spin_state="Z0")
```
"""
struct ProductState <: AbstractInitialState
    binary_int::Union{Nothing, BigInt}
    binary_decimal::Union{Nothing, Float64}
    bitstring::Union{Nothing, String}
    spin_state::Union{Nothing, String}

    function ProductState(;
            binary_int::Union{Nothing, Integer} = nothing,
            binary_decimal::Union{Nothing, AbstractFloat} = nothing,
            bitstring::Union{Nothing, AbstractString} = nothing,
            spin_state::Union{Nothing, AbstractString} = nothing
    )
        # Validate exactly one parameter is specified
        params_specified = sum([
            binary_int !== nothing,
            binary_decimal !== nothing,
            bitstring !== nothing,
            spin_state !== nothing
        ])

        if params_specified == 0
            throw(ArgumentError(
                "ProductState requires exactly one of: binary_int, binary_decimal, bitstring, or spin_state"
            ))
        elseif params_specified > 1
            throw(ArgumentError(
                "ProductState requires exactly one of: binary_int, binary_decimal, bitstring, or spin_state"
            ))
        end

        # Convert to appropriate types
        bi = binary_int === nothing ? nothing : BigInt(binary_int)
        bd = binary_decimal === nothing ? nothing : Float64(binary_decimal)
        bs = bitstring === nothing ? nothing : String(bitstring)
        ss = spin_state === nothing ? nothing : String(spin_state)

        # Validate binary_int is non-negative (added in v0.4.0 — previously a
        # negative value was silently accepted, and initialize! then parsed the
        # sign character of its base-2 string as a bogus state label, producing
        # a garbage state instead of erroring)
        if bi !== nothing && bi < 0
            throw(ArgumentError("binary_int must be non-negative, got $bi"))
        end

        # Validate bitstring contains only 0/1
        if bs !== nothing && !all(c in ('0', '1') for c in bs)
            throw(ArgumentError("bitstring must contain only '0' and '1' characters"))
        end

        # Validate spin_state is not empty
        if ss !== nothing && isempty(ss)
            throw(ArgumentError("spin_state cannot be an empty string"))
        end

        return new(bi, bd, bs, ss)
    end
end

"""
    _bit_pattern_string(init::ProductState, L::Int, local_dim::Int) -> String

Derive the physical-site bit-pattern string (site 1 = MSB, site L = LSB) from
a `ProductState`'s `binary_int`/`binary_decimal`/`bitstring` specification,
padded or truncated to `L` characters (a `binary_int` that needs more than
`L` binary digits is rejected with an `ArgumentError` instead of truncated,
so every backend sees the same `L`-site state). Shared verbatim by all three backends'
`initialize!(::SimulationState, ::ProductState)` methods (MPS:
`src/State/initialization.jl`, state-vector: `src/StateVector/initialization.jl`,
Clifford: `src/Clifford/initialization.jl`) — previously copy-pasted
identically in all three.

Does NOT handle `init.spin_state` — callers must branch on `spin_state`
*before* calling this function, since each backend treats it differently
(MPS/state-vector build a uniform product state from it directly; Clifford
rejects it since it is qubit-only). Assumes exactly one of
`binary_int`/`binary_decimal`/`bitstring` is set (enforced by the
`ProductState` inner constructor); the final `else` branch is an
unreachable-in-practice defensive fallback preserved verbatim from the
pre-refactor code.

`local_dim` is currently UNUSED by the derivation itself (only `L` affects
padding/truncation) but is accepted as part of the signature for forward
compatibility with an arbitrary spin-`S` generalization of `ProductState`
(planned future work) — kept so that extension does not require touching
call sites again.
"""
function _bit_pattern_string(init::ProductState, L::Int, local_dim::Int)
    bit_pattern_str::String = if init.binary_int !== nothing
        # The integer must fit in L binary digits: a longer base-2 string
        # was previously passed on untruncated, so the backends disagreed
        # (MPS/Clifford kept the leading L bits, state-vector/Gaussian built
        # a state with too many sites).
        nbits = ndigits(init.binary_int, base = 2)
        nbits <= L || throw(ArgumentError(
            "binary_int=$(init.binary_int) needs $nbits binary digits but the product state " *
            "has only $L (the largest representable value is 2^$L - 1 = $(big(2)^L - 1))"))
        # Convert integer to binary string, padded to L digits
        lpad(string(init.binary_int, base = 2), L, "0")
    elseif init.binary_decimal !== nothing
        # Parse binary decimal: 0.101 → "101"
        decimal_str = string(init.binary_decimal)
        if !startswith(decimal_str, "0.")
            throw(ArgumentError("binary_decimal must be in format 0.xxx (e.g., 0.101)"))
        end
        bitstr = decimal_str[3:end]  # Skip "0."
        # Validate only 0/1
        if !all(c in ('0', '1') for c in bitstr)
            throw(ArgumentError("binary_decimal digits must be 0 or 1"))
        end
        # Pad or truncate to L
        if length(bitstr) < L
            rpad(bitstr, L, "0")
        elseif length(bitstr) > L
            bitstr[1:L]
        else
            bitstr
        end
    elseif init.bitstring !== nothing
        # Use bitstring directly, pad or truncate to L
        bitstr = init.bitstring
        if length(bitstr) < L
            rpad(bitstr, L, "0")
        elseif length(bitstr) > L
            bitstr[1:L]
        else
            bitstr
        end
    else
        throw(ArgumentError("ProductState has no initialization method specified"))
    end
    return bit_pattern_str
end

"""
    RandomMPS(; bond_dim::Int)

Random MPS with specified bond dimension.
Requires RNGRegistry with `:state_init` stream.
"""
struct RandomMPS <: AbstractInitialState
    bond_dim::Int

    function RandomMPS(; bond_dim::Int = 1)
        return new(bond_dim)
    end
end

"""
    RandomGaussianState()

Haar-random pure fermionic Gaussian state initialization. Only supported on
the Gaussian backend (`backend=:gaussian`); no fields (mirrors
`RandomStateVector`'s simplicity — randomness comes entirely from the
`:state_init` RNG stream at `initialize!` time via `haar_orthogonal`).
Requires RNGRegistry with `:state_init` stream attached to the SimulationState.
"""
struct RandomGaussianState <: AbstractInitialState end

"""
    initialize!(state::SimulationState, init::ProductState)

Initialize state with a product state based on specified initialization method.
Supports `binary_int`, `binary_decimal`, `bitstring`, or `spin_state`.
Uses CT.jl MSB ordering: site 1 = MSB, site L = LSB. Which local level a
bit selects depends on `state.site_type` (on spin sites bit `1` is `"Dn"`,
the level 2S, not level 1) — see [`ProductState`](@ref).
"""
function initialize!(state::SimulationState, init::ProductState)
    L = state.L

    # Handle uniform spin_state branch early
    if init.spin_state !== nothing
        state_names_physical = fill(init.spin_state, L)
        # Reorder to RAM order using ram_phy
        ram_state_names = [state_names_physical[state.ram_phy[i]] for i in 1:L]
        state.backend.mps = MPS(state.backend.sites, ram_state_names)
        return nothing
    end

    # Convert init specification to bit pattern string
    bit_pattern_str = _bit_pattern_string(init, L, state.local_dim)

    # bit_pattern_str[i] is the bit value at PHYSICAL site i (MSB at site 1)
    vec_int_pos = [string(c) for c in bit_pattern_str]

    # Map to state names based on site_type
    site_type = state.site_type
    state_names_physical = if site_type == "Qubit"
        # "0" → "0", "1" → "1"
        vec_int_pos
    elseif _parse_spin_site_type(site_type) !== nothing
        # Any spin type "S=<k/2>" (incl. "S=1"): "0" → "Up" (m=+S),
        # "1" → "Dn" (m=-S). Binary encoding addresses the two extremal
        # levels; use ProductState(spin_state="Z<m>") for intermediate levels.
        [b == "0" ? "Up" : "Dn" for b in vec_int_pos]
    elseif site_type == "Qudit"
        # Generic qudit: ITensor "Qudit" state names are zero-based level
        # labels ("0", "1", ..., "d-1"), so the bit is the label as-is:
        # "0" → level 0, "1" → level 1. (Earlier versions added 1 here, which
        # double-shifted because ITensors.state already maps label n to
        # basis index n+1, so binary_int=0 prepared |11…1⟩.)
        vec_int_pos
    else
        throw(ArgumentError("Unknown site_type: $site_type"))
    end

    # Reorder to RAM order using ram_phy
    # ram_state_names[ram_idx] = state name for RAM site ram_idx
    ram_state_names = [state_names_physical[state.ram_phy[i]] for i in 1:L]

    # Create MPS from state names
    state.backend.mps = MPS(state.backend.sites, ram_state_names)

    return nothing
end

"""
    initialize!(state::SimulationState, init::RandomMPS)

Initialize state with a random MPS.
Requires RNGRegistry with `:state_init` stream attached to state.
The MPS is drawn deterministically from the registry's `:state_init`
stream: the same seed produces an identical MPS.
"""
function initialize!(state::SimulationState, init::RandomMPS)
    if state.rng_registry === nothing
        throw(ArgumentError(
            "RandomMPS requires RNGRegistry with :state_init stream. " *
            "Attach RNG before calling initialize! via: " *
            "state = SimulationState(..., rng=RNGRegistry(...))"
        ))
    end

    rng = get_rng(state.rng_registry, :state_init)
    state.backend.mps = random_mps(rng, state.backend.sites; linkdims = init.bond_dim)

    return nothing
end

"""
    initialize!(state::SimulationState, init::RandomGaussianState)

Generic fallback: `RandomGaussianState` is only supported on the Gaussian
backend (`backend=:gaussian`). A `GaussianBackend`-specific override
(`initialize!(state::SimulationState{GaussianBackend}, init::RandomGaussianState)`)
is more specific and will win dispatch on that backend; this method fires on
MPS/state-vector/Clifford backends and reports an informative error.
"""
function initialize!(state::SimulationState, init::RandomGaussianState)
    throw(ArgumentError(
        "RandomGaussianState is only supported on backend=:gaussian. " *
        "Received backend $(typeof(state.backend)). Use SimulationState(...; " *
        "backend=:gaussian) or a different initial state spec."
    ))
end
