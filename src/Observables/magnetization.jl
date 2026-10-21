@doc raw"""
    Magnetization(axis::Symbol; convention::Symbol = :auto)

Average single-site magnetization along `axis` ``\in \{X, Y, Z\}``,

```math
M_a = \frac{1}{L}\sum_{i=1}^{L} \langle O^a_i \rangle ,
```

where the single-site operator ``O^a`` is chosen by `convention`:

- `:auto` (default) — the Pauli operator ``\sigma^a`` on two-level sites
  (`"Qubit"`, `"S=1/2"`; values in ``[-1, 1]``), the spin operator ``S^a``
  on every higher spin (`"S=1"`, `"S=3/2"`, …; values in ``[-S, S]``).
- `:spin` — the spin operator ``S^a`` on every site type, values in
  ``[-S, S]`` (``\pm 1/2`` for a polarized qubit).
- `:pauli` — the Pauli operator ``\sigma^a``, values in ``[-1, 1]``;
  two-level sites only, throws an `ArgumentError` on any site with
  `local_dim > 2`.

**The ``S = 1/2`` special case.** ``\sigma^a`` and ``S^a`` are different
operators: on a two-level site ``S^a = \sigma^a / 2``. The default `:auto`
nevertheless reports the Pauli expectation ``\langle\sigma^a\rangle`` for
`"Qubit"` and `"S=1/2"` sites — the qubit-circuit convention, in which a
fully polarized product state has ``M_z = \pm 1`` — while every higher spin
reports the magnetic quantum number ``\langle S^z\rangle \in [-S, S]``.
This is deliberate, for convenience and backward compatibility, but it means
the default value changes scale by a factor of 2 when `site_type` is switched
from `"S=1/2"` to `"S=1"`. Pass `convention = :spin` to measure the genuine
``\langle S^a\rangle`` uniformly across site types (so the same Z-polarized
state reads ``+1/2`` on `"S=1/2"` and ``+1`` on `"S=1"`), or
`convention = :pauli` to assert the ``\pm 1`` Pauli scale and be told if the
state is not a two-level system.

Backend support: `:Z` on all four backends; `:X`/`:Y` on the MPS backend for
two-level sites only (the other backends and higher spins throw an
`ArgumentError` at call time).

# Examples
```julia
track!(state, :Mz => Magnetization(:Z))                      # ⟨σᶻ⟩ on qubits, ⟨Sᶻ⟩ on S ≥ 1
track!(state, :Sz => Magnetization(:Z; convention = :spin))  # ⟨Sᶻ⟩ ∈ [-S, S] on every site type
```
"""
struct Magnetization <: AbstractObservable
    axis::Symbol
    convention::Symbol

    function Magnetization(axis::Symbol; convention::Symbol = :auto)
        axis in (:X, :Y, :Z) ||
            throw(ArgumentError("Magnetization axis must be :X, :Y, or :Z"))
        convention in (:auto, :spin, :pauli) ||
            throw(ArgumentError(
                "Magnetization convention must be :auto, :spin, or :pauli, got :$convention"))
        new(axis, convention)
    end
end

@doc raw"""
    _magnetization_scale(m::Magnetization, state) -> Float64

Validate `m.convention` against `state.site_type` and return the factor that
converts a backend kernel's native value — Pauli ``\langle\sigma^a\rangle`` on
two-level sites, ``\langle S^z\rangle`` on higher spins, i.e. exactly the
`:auto` result — into the requested convention: `0.5` for `:spin` on a
two-level site (``S^a = \sigma^a/2``), `1.0` otherwise. Throws an
`ArgumentError` for `:pauli` on a site with `local_dim > 2` and for `:spin`
on a non-spin site type with `local_dim > 2` (e.g. `"Qudit"`).
"""
function _magnetization_scale(m::Magnetization, state)
    m.convention === :auto && return 1.0
    two_level = state.local_dim == 2
    if m.convention === :pauli
        two_level || throw(ArgumentError(
            "Magnetization(convention=:pauli) is only defined on two-level sites " *
            "(\"Qubit\", \"S=1/2\"); got site_type=\"$(state.site_type)\" with " *
            "local_dim=$(state.local_dim). Use convention=:spin (or the default " *
            ":auto) for ⟨Sz⟩ ∈ [-S, S]."))
        return 1.0
    end
    # :spin — ⟨S^a⟩ = ⟨σ^a⟩/2 on two-level sites; the kernels already return
    # ⟨Sz⟩ on higher-spin sites.
    two_level && return 0.5
    _parse_spin_site_type(state.site_type) === nothing && throw(ArgumentError(
        "Magnetization(convention=:spin) requires a spin site type (\"Qubit\", " *
        "\"S=1/2\", \"S=1\", \"S=3/2\", ...); got site_type=\"$(state.site_type)\" " *
        "with local_dim=$(state.local_dim)."))
    return 1.0
end

function (m::Magnetization)(state)
    # Spin site types with d > 2 ("S=1", "S=3/2", ...) define no "Z"/"X"/"Y"
    # ops — route :Z to "Sz" (eigenvalues m = -S..S). "Qubit" and "S=1/2"
    # keep the historical Pauli path (eigenvalues ±1) unchanged; the
    # `convention` kwarg rescales that native value (see _magnetization_scale).
    scale = _magnetization_scale(m, state)
    spin_s = _parse_spin_site_type(state.site_type)
    if spin_s !== nothing && state.local_dim > 2
        m.axis == :Z || throw(ArgumentError(
            "Magnetization on spin site types (site_type=$(state.site_type)) currently only supports the :Z axis, got $(m.axis)"))
        vals = expect(state.backend.mps, "Sz")
    else
        vals = expect(state.backend.mps, String(m.axis))
    end
    return scale * real(sum(vals)) / length(vals)
end
