# Backend Interface Contract

This page is the developer contract for simulation backends: the fields a
backend struct must hold, the methods it must implement, the RNG streams its
primitives may consume, and the indexing conventions it must respect. It is
derived from — and verifiable against — the four shipped backends
(`MPSBackend`, `StateVectorBackend`, `CliffordBackend`, `GaussianBackend`).
Every method table below can be cross-checked with `methods()`; see
[Verifying this document](@ref backend-interface-verify).

Audience: developers adding a new backend or modifying an existing one. Users
never interact with this layer — `apply!`, `track!`, `record!`, and
`simulate!` are backend-agnostic.

## Dispatch architecture

`SimulationState{B<:AbstractBackend}` is parametrically typed on its backend
(`src/State/State.jl`). Backend selection is ordinary multiple dispatch on
that type parameter — there is no `if backend == ...` branching anywhere in
the engine.

**The "generic = MPS-assumed" pattern (and its trap).** For historical
reasons, the *unparameterized* generic methods — e.g.
`_apply_single!(state::SimulationState, gate, sites)` in `src/Core/apply.jl`,
or the observable callables in `src/Observables/` — implement the **MPS**
path: they reach directly for `state.backend.mps` / `state.backend.sites`.
Backends other than MPS work by adding *more-specific* methods on
`SimulationState{StateVectorBackend}` / `SimulationState{CliffordBackend}`
that shadow those generics.

Consequence, and the single most important rule on this page:

> **RULE — override or reject, never fall through.** For every entry point
> listed below, a non-MPS backend MUST either (a) provide its own method, or
> (b) provide a method that throws an informative `ArgumentError`. Anything
> left unhandled falls through to an MPS-assumed generic and crashes with a
> raw `FieldError` (`type CliffordBackend has no field mps`). This exact
> failure mode shipped as the v0.3 Clifford `StringOrder`/`DomainWall` crash,
> fixed in v0.4.0 by adding explicit rejection methods
> (`src/Clifford/observables.jl`).

## Backend structs

A backend is a `mutable struct <: AbstractBackend` (`src/Backend/Backend.jl`)
whose numerical payload starts as `nothing` and is populated by
`initialize!`:

| Backend | Payload field | Other fields | Representation |
|---|---|---|---|
| `MPSBackend` | `mps::Union{MPS, Nothing}` | `sites::Vector{Index}`, `cutoff::Float64`, `maxdim::Int`, `retruncate::Symbol` (`:never` or `:gate`) | ITensorMPS.jl matrix product state |
| `StateVectorBackend` | `ψ::Union{Vector{ComplexF64}, Nothing}` | `engine::Symbol` (`:optimized`, the default, or `:builtin`) | dense state vector, `local_dim^L` amplitudes |
| `CliffordBackend` | `tableau::Union{MixedDestabilizer, Nothing}` | — | QuantumClifford.jl stabilizer tableau |
| `GaussianBackend` | `corr::Union{Matrix{Float64}, Nothing}` | `scratch::Union{Matrix{Float64}, Nothing}`, `purify_tol::Float64`, `majoranas_per_site::Int` | dense ``N \times N`` real antisymmetric Majorana covariance matrix ``\Gamma`` (``N = L \cdot \text{majoranas\_per\_site}``; ``\Gamma^2 = -I``) |

### Constructor wiring

The `SimulationState(; backend=...)` keyword constructor
(`src/State/State.jl`) owns backend construction. A new backend must be wired
in there, deciding:

- **Basis mapping**: `phy_ram`/`ram_phy` vectors. MPS uses
  `compute_basis_mapping(L, bc; pbc_fold_start)` (`src/Core/basis.jl`), which
  zig-zag-folds periodic chains; StateVector and Clifford use the identity
  mapping. Even identity-mapped backends must keep the
  `state.phy_ram[site]` lookup in their primitives, for code-path
  consistency.
- **Constructor validation**: reject unsupported configurations loudly at
  construction time — e.g. `CliffordBackend` throws `ArgumentError` for
  `local_dim != 2` (stabilizer formalism is qubit-only); `GaussianBackend`
  throws `ArgumentError` for `local_dim != 2` (fermionic-mode formalism is
  qubit-only) and, when `site_type="Majorana"`, for odd `L` (a pure Gaussian
  state needs an even number of Majoranas).
- **Keyword semantics**: `cutoff`/`maxdim`/`retruncate`/`pbc_fold_start` are
  meaningful only for `:mps`; `engine` only for `:statevector`. Irrelevant
  keywords are accepted and ignored for cross-backend API consistency.

## Required methods

### 1. `initialize!(state, init)` — one method per supported initial-state type

Populates the backend payload from an `AbstractInitialState` spec. Current
method table (8 methods):

| Method | Defined in | Serves |
|---|---|---|
| `initialize!(::SimulationState, ::ProductState)` | `src/State/initialization.jl` | generic fallback = **MPS** |
| `initialize!(::SimulationState, ::RandomMPS)` | `src/State/initialization.jl` | generic fallback = **MPS** |
| `initialize!(::SimulationState, ::RandomGaussianState)` | `src/State/initialization.jl` | generic rejection fallback (MPS/StateVector/Clifford) |
| `initialize!(::SimulationState{StateVectorBackend}, ::ProductState)` | `src/StateVector/initialization.jl` | StateVector |
| `initialize!(::SimulationState{StateVectorBackend}, ::RandomStateVector)` | `src/StateVector/initialization.jl` | StateVector |
| `initialize!(::SimulationState{CliffordBackend}, ::ProductState)` | `src/Clifford/initialization.jl` | Clifford |
| `initialize!(::SimulationState{GaussianBackend}, ::ProductState)` | `src/Gaussian/initialization.jl` | Gaussian |
| `initialize!(::SimulationState{GaussianBackend}, ::RandomGaussianState)` | `src/Gaussian/initialization.jl` | Gaussian |

Contract obligations:

- `ProductState` support is mandatory. The `binary_int` / `binary_decimal` /
  `bitstring` → bit-pattern-string derivation must match the reference logic
  in `src/State/initialization.jl` exactly (site 1 = MSB). Unsupported
  sub-modes are rejected with `ArgumentError` (Clifford rejects
  `spin_state`, which is S=1/qudit-oriented).
- Random initializers (`RandomMPS`, `RandomStateVector`, `RandomGaussianState`)
  MUST draw from the registry's `:state_init` stream via
  `get_rng(state.rng_registry, :state_init)` — never the global RNG — and
  must throw `ArgumentError` when no registry is attached. Same seed ⇒
  identical state, bitwise.
- Backends with a non-identity basis mapping must reorder the per-site data
  to RAM order via `state.ram_phy` (see the MPS `ProductState` method).

### 2. `_apply_single!(state, gate, phy_sites)` — the gate-application primitive

The internal workhorse: applies one gate to one concrete list of physical
sites. Two implementation styles exist; both are valid:

- **Generic resolver** (MPS, StateVector): ONE method for all
  `gate::AbstractGate` that resolves the gate to an operator and applies it.
- **Per-gate methods + rejecting fallback** (Clifford): one method per
  supported gate type, plus a `gate::AbstractGate` fallback that throws an
  informative `ArgumentError` naming the offending gate and the alternative
  backends.

Current method table (21 methods):

| # | Method (dispatch on state × gate) | Defined in |
|---|---|---|
| 1 | `(::SimulationState, ::AbstractGate)` — generic = **MPS**: `build_operator` → `apply_op_internal!` | `src/Core/apply.jl` |
| 2 | `(::SimulationState{StateVectorBackend}, ::AbstractGate)`: `gate_matrix` → `apply_gate_sv!`/`apply_gate_sv_optimized!` | `src/StateVector/StateVector.jl` |
| 3–11 | `(::SimulationState{CliffordBackend}, G)` for `G` ∈ `PauliX`, `PauliY`, `PauliZ`, `Hadamard`, `PhaseGate`, `CZ`, `CNOT`, `SWAP`, `RandomClifford` — native tableau ops | `src/Clifford/Clifford.jl` |
| 12 | `(::SimulationState{CliffordBackend}, ::AbstractGate)` — fallback: informative `ArgumentError` | `src/Clifford/Clifford.jl` |
| 13 | `(::SimulationState, ::GaussianHaar)` — generic rejection fallback (MPS/StateVector/Clifford) | `src/Gates/gaussian_haar.jl` |
| 14 | `(::SimulationState{StateVectorBackend}, ::GaussianHaar)` — disambiguating rejection | `src/Gates/gaussian_haar.jl` |
| 15 | `(::SimulationState{CliffordBackend}, ::GaussianHaar)` — disambiguating rejection | `src/Gates/gaussian_haar.jl` |
| 16 | `(::SimulationState, ::BondParity)` — generic rejection fallback (MPS/StateVector/Clifford) | `src/Gates/bond_parity.jl` |
| 17 | `(::SimulationState{StateVectorBackend}, ::BondParity)` — disambiguating rejection | `src/Gates/bond_parity.jl` |
| 18 | `(::SimulationState{CliffordBackend}, ::BondParity)` — disambiguating rejection | `src/Gates/bond_parity.jl` |
| 19 | `(::SimulationState{GaussianBackend}, ::GaussianHaar)`: direct Haar-`SO(n)` covariance conjugation | `src/Gaussian/Gaussian.jl` |
| 20 | `(::SimulationState{GaussianBackend}, ::BondParity)` — disambiguator: throws (BondParity is executed via `execute!`, never `_apply_single!`, on Gaussian) | `src/Gaussian/Gaussian.jl` |
| 21 | `(::SimulationState{GaussianBackend}, ::AbstractGate)` — fallback: informative `ArgumentError` (this is where `PauliX` lands on Gaussian: a fermionic occupation flip would be a parity-odd single-Majorana reflection, not a Gaussian operation) | `src/Gaussian/Gaussian.jl` |

Methods 13–18 exist purely to avoid a dispatch ambiguity: `StateVectorBackend`
and `CliffordBackend` each already have their own
`(::SimulationState{TheirBackend}, ::AbstractGate)` catch-all (methods 2 and
12), which is neither more nor less specific than an un-parameterized
`(::SimulationState, ::GaussianHaar)`/`::BondParity` rejection — an ambiguous
pair Julia cannot resolve. The disambiguating methods specialize on *both*
`state`'s type parameter and the gate's type, so they win outright. Any
future backend adding its own
`(::SimulationState{ItsBackend}, ::AbstractGate)` catch-all alongside a
gate-specific rejection defined elsewhere must repeat this pattern.

Contract obligations (every implementation):

1. Validate `support(gate) == length(phy_sites)`; throw `ArgumentError` on
   mismatch (exact message convention: see any existing method).
2. Map physical → internal indices via `state.phy_ram` before touching the
   payload.
3. Resolve gate content through the gate protocol appropriate to the
   representation (see table below) — never hardcode gate matrices in the
   backend.
4. Honor the `needs_normalization(gate)` trait after applying:
   MPS → `normalize!` (a rescaling of the gauge-center tensor, which
   `_write_op_block!` leaves at the last site of the gate's range) plus,
   only when `state.backend.retruncate == :gate`, a full-chain
   `truncate!(; cutoff)`; StateVector → `normalize!`;
   Clifford → not applicable (all supported operations preserve stabilizer
   states); Gaussian → not applicable (`GaussianHaar` is an exact
   orthogonal conjugation that preserves ``\Gamma^2 = -I`` to machine precision; the
   backend instead self-monitors purity via `purify_tol` and calls
   `purify!` when floating-point drift exceeds it, independent of the
   normalization trait). Renormalization presupposes something to
   renormalize: when the Born probability of the selected branch,
   ``\lVert P\psi\rVert^2 / \lVert\psi\rVert^2``, is below
   `POSTSELECTION_PROB_TOL` (``10^{-14}``) the gate post-selects onto a
   zero-probability outcome, and the backend must throw an `ArgumentError`
   **before committing** the new state — call
   `_check_postselection(norm2_out, norm2_in, gate, phy_sites)` with
   ``\lVert P\psi\rVert^2`` and the *input* ``\lVert\psi\rVert^2`` for the
   shared message and threshold. Pass the ratio's two ingredients, never the
   bare projected norm: the MPS backend keeps ``\lVert\psi\rVert^2 < 1`` after
   truncated unitary layers, where ``\lVert P\psi\rVert^2`` alone can sit far
   below the threshold for an outcome of probability one. MPS does this
   between the contraction and the SVD write-back (`_contract_op_block!` /
   `_write_op_block!`, the two phases of `apply_op_internal!`; the MPS is
   gauged at the block's first site there, so `norm(mps)` is the input norm
   at the cost of one tensor); StateVector's `:builtin` engine checks the
   fresh vector before storing it, with the stored vector still the input.
   The default `:optimized` engine mutates in place, so it runs the guard
   *before* its kernel whenever ``\lVert P\psi\rVert^2`` has a closed form
   (`_sv_projected_norm2`: for `Projection(k)` it is
   `born_probability(state, site, k)`, one read-only pass — the
   `Measure`/`Reset` hot path, no copy of ``\psi``) and applies the gate to a
   copy otherwise (`SpinSectorProjection`, user-defined projective gates).
5. Random-content gates draw from `:gates_realization` (see
   [RNG expectations](@ref backend-interface-rng)).

| Backend | Gate-content protocol | Application kernel |
|---|---|---|
| MPS | `build_operator(gate, site_index(es), local_dim; rng, mps, ram_sites) -> ITensor` | `apply_op_internal!` (contract + SVD chain, respects `cutoff`/`maxdim`) |
| StateVector | `gate_matrix(gate) -> Matrix{ComplexF64}`; random gates via `gate_matrix(gate, rng; local_dim)` (dispatch in `_resolve_gate_matrix_sv`) | `apply_gate_sv_optimized!` (`:optimized`, default: in-place stride kernels for 1- and 2-site gates) or `apply_gate_sv!` (`:builtin`: reshape/permutedims/matmul reference) |
| Clifford | none — symbolic ops (`QuantumClifford.sX`, `sCPHASE`, `sCNOT`, ..., `random_clifford`) | `QuantumClifford.apply!(tableau, op[, indices])` |
| Gaussian | **none — direct covariance-matrix update, no shared protocol.** `GaussianHaar` conjugates a Haar-`SO(n)` block directly onto rows/columns of `state.backend.corr` (``\Gamma \leftarrow R\Gamma R^{\mathsf T}``, `n=4` fermionic-mode / `n=2` Majorana-chain granularity). Measurement gates (`Measure(:Z)`, `BondParity`) go through the closed-form rank-2 parity-projection kernel `parity_projection!` instead — the 2-Majorana special case of the general fermionic-linear-optics contraction kernel `gaussian_contraction!` (see §3). | in-place mutation of `state.backend.corr` (no ITensor, no dense matrix, no tableau) |

### 3. `_measure_single_site!(state, site) -> Int` — the measurement primitive

Born-samples a Z measurement of one site, collapses the state, and returns
the outcome (`0` or `1`). Current method table (3 methods):

| Method | Defined in | Serves |
|---|---|---|
| `(::SimulationState, ::Int)` — generic | `src/Core/apply.jl` | **MPS and StateVector** |
| `(::SimulationState{CliffordBackend}, ::Int)` | `src/Clifford/measurement.jl` | Clifford |
| `(::SimulationState{GaussianBackend}, ::Int)` | `src/Gaussian/measurement.jl` | Gaussian |

The generic implementation is representation-agnostic — it composes
`born_probability` (backend-dispatched), one scalar `:born_measurement` draw,
and `_apply_single!(state, Projection(outcome), [site])`. **A new backend
gets measurement for free** if it implements `born_probability` and can apply
`Projection`; it only needs its own override when `Projection` has no
representation (the Clifford case, which uses `QuantumClifford.projectZ!`
instead; and the Gaussian case, which has no `Projection` gate at all and
instead collapses `Γ` via `parity_projection!`, the closed-form rank-2
evaluation of the fermionic-linear-optics contraction kernel
`gaussian_contraction!` for a parity projector).

Gaussian's `BondParity` gate needs an even *more* specific measurement
primitive than `_measure_single_site!` provides (it measures **two** sites,
outside the single-site `born_probability` contract), so it does not
implement `_measure_single_site!` at all — instead it adds a NEW
`execute!(state::SimulationState{GaussianBackend}, gate::BondParity, phy_sites)`
method (`src/Gaussian/measurement.jl`) that duplicates the redundant-draw
contract inline rather than composing with `_measure_single_site!`. This is
explicitly allowed: the "backends never override `execute!`" rule
(§What backends must NOT touch, below) forbids *modifying* the existing
`Measure`/`Reset` `execute!` methods, not *adding* a new `execute!` method
for a gate type those methods don't handle. The Gaussian backend also adds
a rejecting `execute!(state::SimulationState{GaussianBackend}, gate::Reset, region)`
(`src/Gaussian/Gaussian.jl`) for the same reason in the other direction:
the generic `Reset` would Born-sample the site first and only then fail on
the `PauliX` it cannot apply (and silently succeed for outcome 0), so the
rejection has to happen *before* the draw. A backend-specific `execute!`
override is acceptable when, and only when, it throws before touching the
state or any RNG stream.

Contract obligations for overrides:

- Return `Int` outcome `0`/`1`; leave the post-measurement state normalized.
- Draw outcomes from `:born_measurement` ONLY, as scalar `rand(rng)` calls
  (SCALAR-DRAW CONTRACT, `src/Core/rng.jl`), with the
  `rand(rng) < p₀ ? 0 : 1` threshold convention.
- **REDUNDANT-DRAW CONTRACT (cross-backend lockstep)**: consume exactly ONE
  `:born_measurement` draw per measured site — *unconditionally*, even when
  the backend can determine the outcome without randomness. If the outcome
  is deterministic, draw anyway and **discard** the value. This is what
  keeps the `:born_measurement` stream position identical across backends,
  so "same seed ⇒ same trajectory" holds backend-independently. The generic
  method satisfies this structurally (it always draws before the cumulative
  probability loop); the Clifford override satisfies it with an explicit
  redundant draw before `projectZ!` (`src/Clifford/measurement.jl`).
  Guarded by `test/audit/born_measurement.jl` (e) and
  `test/audit/cross_backend.jl` (b). (Historical note: pre-v0.4.0-release
  Clifford consumed zero draws for deterministic outcomes — a resolved
  divergence, one-time trajectory break documented in CHANGELOG 0.4.0.)
- Emit the event exactly like the generic does: when
  `state.event_log !== nothing`, push
  `MeasurementOutcome(state.event_step, state.event_op_idx, [site], outcome)`
  via `log_event!`.

### 4. `born_probability(state, site, outcome) -> Float64`

Read-only, non-destructive single-site Born probability. Required: the
default measurement primitive and the `BornProbability` observable both call
it. Current method table (4 methods — fully typed on all backends, no generic
fallback):

| Method | Defined in |
|---|---|
| `(::SimulationState{MPSBackend}, ::Int, ::Int)` | `src/Observables/born.jl` |
| `(::SimulationState{StateVectorBackend}, ::Int, ::Int)` | `src/StateVector/measurement.jl` |
| `(::SimulationState{CliffordBackend}, ::Int, ::Int)` | `src/Clifford/measurement.jl` |
| `(::SimulationState{GaussianBackend}, ::Int, ::Int)` | `src/Gaussian/measurement.jl` |

Must not mutate the state (the Clifford method operates on a tableau copy).

### 5. Observables — implement or reject, per observable

Observables are callable structs (see `AbstractObservable`): the generic call
`(obs)(state)` is the MPS path; backends add specific methods or explicit
`ArgumentError` rejections. Support matrix as shipped:

| Observable | MPS | StateVector | Clifford | Gaussian |
|---|---|---|---|---|
| `EntanglementEntropy` (bipartition, `cut::Int`) | ✓ generic (`src/Observables/entanglement.jl`) | ✓ (`src/StateVector/entanglement.jl`) | ✓ GF(2)-rank formula (`src/Clifford/entanglement.jl`) | ✓ real `renyi_index`, covariance-matrix Rényi-`n` formula (`src/Gaussian/entanglement.jl`) |
| `EntanglementEntropy` (region, `cut::Vector{Int}`) | ✗ `ArgumentError` (`src/Observables/entanglement.jl`) | ✓ (`src/StateVector/entanglement.jl`) | ✓ (`src/Clifford/entanglement.jl`) | ✓ real `renyi_index` (`src/Gaussian/entanglement.jl`) |
| `Magnetization` | ✓ `:X`/`:Y`/`:Z` via `expect` (`"Sz"` on spin sites with `local_dim > 2`) | `:Z` only; `:X`/`:Y` → `ArgumentError` (`src/StateVector/magnetization.jl`) | `:Z` only; `:X`/`:Y` → `ArgumentError` (`src/Clifford/magnetization.jl`) | `:Z` only (fermionic-mode granularity); `:X`/`:Y` → `ArgumentError`; rejected outright on the Majorana-chain granularity (`src/Gaussian/magnetization.jl`) |
| `Magnetization(...; convention)` | every backend kernel returns the native value (Pauli ``\langle\sigma\rangle`` on two-level sites, ``\langle S^z\rangle`` on higher spins) and multiplies by the shared `_magnetization_scale` (`src/Observables/magnetization.jl`): `:auto` → 1, `:spin` → 1/2 on two-level sites, `:pauli` → `ArgumentError` on `local_dim > 2` | same | same (qubit-only, so `:pauli` never throws) | same (two-level only, so `:pauli` never throws) |
| `BornProbability` | ✓ | ✓ | ✓ (one generic callable in `src/Observables/born.jl`; backend dispatch happens inside, via `born_probability`) | ✓ (same dispatch path; rejected on the Majorana chain via `born_probability`'s own guard) |
| `StringOrder` | ✓ generic (`src/Observables/string_order.jl`) | ✓ (`src/StateVector/string_order.jl`) | ✗ `ArgumentError` rejection (`src/Clifford/observables.jl`) | ✗ `ArgumentError` rejection (`src/Gaussian/observables.jl`) |
| `DomainWall` | ✓ generic callable + `domain_wall(state, i1, order)` helper | ✓ via `domain_wall` override (`src/StateVector/domain_wall.jl`) | ✗ `ArgumentError` rejection (`src/Clifford/observables.jl`) | ✗ `ArgumentError` rejection (`src/Gaussian/observables.jl`) |

Additional Gaussian-only observable support, not shown in the table above
(these have no dedicated column elsewhere on this page but are part of the
same override-or-reject contract): `MutualInformation` and
`TripartiteMutualInformation` (`src/Gaussian/mutual_information.jl`, von
Neumann only, and — uniquely to Gaussian — accepts arbitrary/non-contiguous
and PBC-wrapped region subsets, since a covariance-matrix reduced state is
just an index selection); `PauliString`, `Correlator`, and
`MagnetizationFluctuations` are rejected (`src/Gaussian/observables.jl`) —
they require a qubit MPS/state-vector/stabilizer representation with no
fermionic-Gaussian analog (a Pfaffian-based `PauliString` formula is
conceivable future work, see [ROADMAP.md](https://github.com/hainingpan/QuantumCircuitsMPS.jl/blob/main/ROADMAP.md)).
See the [Gaussian Backend](@ref) page for the full support/rejection tables,
including the fermionic-mode-vs-Majorana-chain granularity split.

**`EntanglementEntropy` is parametric** — `EntanglementEntropy{C}` with
`C === Int` (bipartition, all backends) or `C === Vector{Int}` (region,
StateVector/Clifford/Gaussian only) — genuine multiple dispatch on the type
of `cut`, not a runtime branch. The existing bipartition methods stay
declared on the bare `EntanglementEntropy` UnionAll (unchanged since
v0.4.0); the region methods are declared specifically on
`EntanglementEntropy{Vector{Int}}`, which is strictly more specific in
*both* arguments than the bare-UnionAll bipartition methods, so there is no
dispatch ambiguity between the two `cut` parametrizations.

This means the method-count fingerprint (what `methods()` reports on an
instance) now differs by which `cut` was passed: **4** for
`EntanglementEntropy(cut=1)` (`EntanglementEntropy{Int}`: MPS generic +
StateVector + Clifford + Gaussian bipartition methods — unchanged), but
**5** for `EntanglementEntropy(cut=[1,2])` (`EntanglementEntropy{Vector{Int}}`:
the three region methods on StateVector/Clifford/Gaussian plus MPS's
dedicated `ArgumentError`-throwing rejection method, all four typed
`EntanglementEntropy{Vector{Int}}`, *plus* the bare
`(ee::EntanglementEntropy)(state)` MPS-generic fallback — which remains a
technically-applicable method under any parametrization but is never
actually reached for a region `cut`, since every backend already has a
strictly more specific region method). Other observables are unaffected:
4 for `Magnetization`, 4 for `StringOrder`, 6 for `DomainWall` (generic + Clifford
+ Gaussian, ×2 each from the optional `i1` argument), 1 for
`BornProbability`; plus 2 methods of the `domain_wall` function.

Two override styles, both used:

- **Override the callable**: `(obs::StringOrder)(state::SimulationState{StateVectorBackend})`.
- **Override an inner helper**: `DomainWall`'s generic callable delegates to
  `domain_wall(state, i1, order)`, and the StateVector backend specializes
  that function instead. Either level works; pick whichever avoids
  duplicating shared logic.

Rejections must be `ArgumentError`s that name the observable, the backend,
and the working alternatives (pattern: `src/Clifford/observables.jl`).

### What backends must NOT touch

The following layers are backend-agnostic and dispatch to the primitives
above — a backend never overrides them:

- `apply!` and the `_apply_dispatch!` geometry handlers (`src/Core/apply.jl`)
- the `execute!` protocol layer, including the `Measure`/`Reset` overrides
  (`src/Core/apply.jl`) — these route through `_measure_single_site!` and
  `_apply_single!` and work on every backend automatically. The one
  sanctioned exception is a strictly rejecting override that throws before
  any state or RNG change (the Gaussian `Reset` rejection, see §3)
- the circuit engine (`src/Circuit/execute.jl`), stochastic rule
  (`src/API/probabilistic.jl`), and `track!`/`record!`/`simulate!`
- feedback plumbing (`apply_feedback!`, `with_guarded_stream`)

## [RNG expectations](@id backend-interface-rng)

Backend primitives may only touch the streams below, always via
`get_rng(state.rng_registry, stream)` and scalar draws (never vectorized
`rand(rng, n)` for decisions — SCALAR-DRAW CONTRACT, `src/Core/rng.jl`):

| Stream | Consumed by (backend-side) | Contract |
|---|---|---|
| `:state_init` | `RandomMPS` / `RandomStateVector` / `RandomGaussianState` `initialize!` | only at initialization; same seed ⇒ identical state |
| `:gates_realization` | random-content gates: `HaarRandom` (`build_operator` / `gate_matrix`), `RandomClifford` (native sampling on Clifford; `gate_matrix` on SV), `GaussianHaar` (`haar_orthogonal` → direct covariance conjugation on Gaussian) | one gate draw per application, independent of measurement outcomes |
| `:born_measurement` | `_measure_single_site!` (and `SpinSectorMeasurement`); on Gaussian, also the dedicated `BondParity` `execute!` override (`src/Gaussian/measurement.jl`), which duplicates the same redundant-draw contract for its two-site measurement | exactly ONE scalar draw per measured site/bond on ALL backends — a redundant, discarded draw when the outcome is deterministic (REDUNDANT-DRAW CONTRACT, see §3): stream positions stay in cross-backend lockstep *within* a backend (fermionic Gaussian circuits are a physically different system from qubit circuits, so no cross-backend seed-matching claim is made for Gaussian — see the [Gaussian Backend](@ref) page) |
| `:gates_spacetime` | **NEVER** | engine-owned: `apply_with_prob!` categorical coins. During measurement feedback it is actively guarded — `with_guarded_stream` swaps in a `SentinelRNG` that throws on any draw |

## Conventions a backend must respect

- **Site 1 = MSB.** Bit patterns, `kron` order, and state-vector digit
  extraction (`(n ÷ d^(L-s)) % d`) all follow the CT.jl convention: physical
  site 1 is the most significant digit.
- **Physical vs RAM indexing.** All public API and all geometry expansion
  speak PHYSICAL sites; primitives translate via `state.phy_ram` (and
  reorder init data via `state.ram_phy`). Identity for StateVector/Clifford;
  a zig-zag fold for MPS under PBC.
- **PBC `EntanglementEntropy(cut=k)` semantics differ by design** (v0.4.0
  audit finding): the MPS backend interprets `cut` as a bond of the folded
  chain — the subsystem is the ring arc `state.ram_phy[1:k]`; with the
  default fold `cut = L÷2` (and one neighbouring cut) coincides with the
  physical prefix — while StateVector/Clifford/Gaussian use the physical
  `{1..k}` bipartition. The fold belongs to the MPS representation of a
  ring; other backends have no fold and keep the physical prefix. Under OBC
  all four agree at every cut; cross-backend comparisons under PBC use
  `cut = L÷2` or OBC.
- **`state.mps` / `state.sites` / `state.cutoff` / `state.maxdim` are
  supported API on `SimulationState{MPSBackend}`** — property forwarding to
  `state.backend.<field>`, kept deliberately (v0.4.0 decision; see
  `Base.getproperty(::SimulationState{MPSBackend}, ::Symbol)` in
  `src/State/State.jl`). It is MPS-only: other backends intentionally raise
  `FieldError` on these names. New backends must NOT add analogous
  forwarding; internal (`src/`) code must use `state.backend.<field>`
  directly.

## [Verifying this document](@id backend-interface-verify)

The method tables above are checkable mechanically:

```julia
using QuantumCircuitsMPS
const QCM = QuantumCircuitsMPS

length(methods(QCM._apply_single!))        # == 22  (1 MPS generic + 1 SV + 10 Clifford + 10 Gaussian/GaussianHaar/BondParity)
length(methods(QCM._measure_single_site!)) # == 3   (generic MPS/SV + Clifford + Gaussian)
length(methods(QCM.initialize!))           # == 8   (2 MPS generic + 1 RandomGaussianState generic-reject + 2 SV + 1 Clifford + 2 Gaussian)
length(methods(QCM.born_probability))      # == 4   (MPS + SV + Clifford + Gaussian)

length(methods(EntanglementEntropy(cut = 1)))       # == 4  (bipartition: MPS generic + SV + Clifford + Gaussian)
length(methods(EntanglementEntropy(cut = [1, 2])))  # == 5  (region: SV + Clifford + Gaussian + MPS-reject, plus the bare MPS-generic fallback)
length(methods(Magnetization(:Z)))             # == 4
length(methods(StringOrder(1, 5)))             # == 4
length(methods(DomainWall(order = 1)))         # == 6
length(methods(BornProbability(1, 0)))         # == 1
length(methods(QCM.domain_wall))               # == 2
```

If a count changes, this page is stale: update the corresponding table in
the same PR that adds/removes the method.
