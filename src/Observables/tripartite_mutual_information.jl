# === Tripartite Mutual Information Observable ===
#
# I₃(A:B:C) = I(A:B) + I(A:C) − I(A:BC) — the standard Gullans–Huse MIPT
# convention, composed from three MutualInformation evaluations, so it
# inherits MutualInformation's per-backend dispatch (MPS, state vector,
# Clifford, Gaussian) and its region constraints/size guards. There is no
# TMI-specific backend code: any backend that implements MutualInformation
# — the fermionic Gaussian backend included — gets I₃ by composition.

@doc raw"""
    TripartiteMutualInformation(A, B, C; renyi_index=1, threshold=1e-16, base=2)

Tripartite mutual information ``I_3 = I(A\!:\!B) + I(A\!:\!C) - I(A\!:\!BC)`` between three
site regions (Gullans–Huse MIPT convention).

Each region must be a CONTIGUOUS, non-empty range of physical sites, the
three regions must be pairwise DISJOINT, and ``B \cup C`` must itself be
contiguous (i.e. B and C adjacent) — inherited from `MutualInformation`'s
contiguous-region constraint on the I(A:BC) term. Note that A and C need NOT
be adjacent: I(A:C) uses `MutualInformation`'s two disjoint blocks.

# Sign convention (MIPT usage)
The standard diagnostic partitions the chain into four QUARTERS A, B, C, D
and computes ``I_3(A\!:\!B\!:\!C)`` with `D` traced out — NOT equal thirds of the whole
system: for ANY pure state, a full tripartition (``A\cup B\cup C = \text{everything}``) gives ``I_3 \equiv 0`` identically, so it carries no information (useful only as a
consistency check). With a fourth region traced out, scrambled volume-law
states give ``I_3 \leq 0`` (the MIPT scrambling diagnostic), while e.g. GHZ-type
global correlations give ``I_3 > 0``: GHZ(L=8) with `A=1:2, B=3:4, C=5:6`
(`D=7:8` traced) gives ``I_3 = +1`` bit (``+\log_b 2`` in base ``b``).

# Arguments
- `A`, `B`, `C`: the three site regions (contiguous, pairwise disjoint,
  B and C adjacent)
- `renyi_index::Real=1`, `threshold::Float64=1e-16`, `base::Real=2`:
  forwarded UNVALIDATED to all three `MutualInformation` terms, which perform
  the normalize-then-validate check (any `Real`, normalized to `Float64`, and
  the normalized value must be finite and > 0; `Bool` rejected). See
  `MutualInformation`'s docstring; Rényi-n I₃ for real ``n \neq 1`` is a diagnostic,
  not a proper mutual information. The default `base=2` (bits) matches
  `EntanglementEntropy`, `EntropyProfile`, and `MutualInformation`; pass
  `base=ℯ` for nats.

# Backend cost
Inherits `MutualInformation`: on the MPS backend the largest term I(A:BC)
requires ``d^{|A|+|B|+|C|} \leq 256`` (e.g. ``\leq 8`` qubits combined); state vector is
exact dense (L ≲ 20); Clifford is poly-time; Gaussian is three
covariance-submatrix eigendecompositions per term, ``O((|A|+|B|+|C|)^3)``.

Under `bc = :periodic` every backend reads the three regions as PHYSICAL
sites (inherited from `MutualInformation`), so I₃ is cross-backend
unambiguous — unlike `EntanglementEntropy`'s MPS `cut`, which is a RAM bond
index of the folded MPS.

# Examples
```julia
tmi = TripartiteMutualInformation(1:2, 3:4, 5:6)   # quarters of L=8, result in bits
value = tmi(state)
track!(state, :I3 => TripartiteMutualInformation(1:2, 3:4, 5:6; base=ℯ))  # nats
```
"""
struct TripartiteMutualInformation <: AbstractObservable
    mi_ab::MutualInformation
    mi_ac::MutualInformation
    mi_abc::MutualInformation

    # `renyi_index` is FORWARDED, not validated here: the three
    # `MutualInformation` constructions below run the shared
    # normalize-then-validate check (Bool reject, Float64 conversion, finite
    # and > 0), so a bad index still raises an `ArgumentError` at TMI
    # construction — just with `MutualInformation`'s message.
    function TripartiteMutualInformation(A, B, C; renyi_index::Real = 1,
            threshold::Float64 = 1e-16, base::Real = 2)
        rA = _mi_contiguous_region(A, "region A")
        rB = _mi_contiguous_region(B, "region B")
        rC = _mi_contiguous_region(C, "region C")
        for (n1, r1, n2, r2) in (("A", rA, "B", rB), ("A", rA, "C", rC),
            ("B", rB, "C", rC))
            isempty(intersect(r1, r2)) ||
                throw(ArgumentError(
                    "TripartiteMutualInformation regions must be pairwise disjoint; " *
                    "$n1=$r1 and $n2=$r2 overlap at sites $(intersect(r1, r2))"))
        end
        lo, hi = min(first(rB), first(rC)), max(last(rB), last(rC))
        length(rB) + length(rC) == hi - lo + 1 ||
            throw(ArgumentError(
                "TripartiteMutualInformation requires B ∪ C to be contiguous " *
                "(B and C adjacent) for the I(A:BC) term, got B=$rB, C=$rC. " *
                "Non-contiguous regions are not supported (inherited from " *
                "MutualInformation)."))
        kw = (renyi_index = renyi_index, threshold = threshold, base = base)
        new(MutualInformation(rA, rB; kw...), MutualInformation(rA, rC; kw...),
            MutualInformation(rA, lo:hi; kw...))
    end
end

"""
    (tmi::TripartiteMutualInformation)(state::SimulationState) -> Float64

Evaluate I₃ = I(A:B) + I(A:C) − I(A:BC) as three `MutualInformation`
evaluations, on whatever backend `state` uses.
"""
function (tmi::TripartiteMutualInformation)(state)
    return tmi.mi_ab(state) + tmi.mi_ac(state) - tmi.mi_abc(state)
end
