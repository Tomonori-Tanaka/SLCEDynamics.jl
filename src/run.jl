# The time-evolution driver and its result container.

"""
    LLGResult

Result of one [`run_llg`](@ref). Measurements are taken at step 0, every
`measure_interval` steps, and always at the final step, so `times[end] ==
nsteps·dt` and the last measurement describes exactly the returned `config`.
Fields:

- `times` [fs], `energies` — the dynamical energy (SLCE + Zeeman),
- `mean_spins` — the unweighted mean direction over **active** sites (the
  `SLCEMonteCarlo` magnetization convention),
- `series::Dict{Symbol,Matrix{Float64}}` — one `ncomp × n_measurements` matrix
  per user observable (see `run_llg`'s `observables`), columns aligned with
  `times`,
- `config` — the final configuration, plus the run parameters. For a
  thermostatted run, `kT` [eV] and the `seed` are recorded (`kT = NaN`,
  `seed = 0` for a deterministic run); `b_ext` [T] is the problem's uniform
  external field — [`equilibrium_stats`](@ref) needs it because the recorded
  `:energy` observable series is the SLCE energy alone, which at `b_ext ≠ 0` is
  not the energy the Boltzmann weight uses; `n_active` is the active-site count and
  `n_spin_active` the magnetic-site count — an `Evaluable`'s `scope` picks which
  one it is normalized by in [`equilibrium_stats`](@ref), and the two differ
  exactly when a joint spin–lattice Hamiltonian carries displacement-only sites;
  `compute` is the provenance tag (`"cpu"`, or `"gpu:<backend>"` from
  `gpu_run_llg` — GPU trajectories are bit-reproducible only for a fixed
  backend and workgroup size); `thermostat` is `"classical"` (white noise —
  also for deterministic runs) or `"quantum"` (the colored-noise
  `QuantumThermostat`, whose equilibrium is NOT a Boltzmann ensemble — see
  [`equilibrium_stats`](@ref)).
"""
struct LLGResult
    times::Vector{Float64}
    energies::Vector{Float64}
    mean_spins::Vector{SVector{3,Float64}}
    series::Dict{Symbol,Matrix{Float64}}
    config::SpinConfig
    nsteps::Int
    dt::Float64
    measure_interval::Int
    kT::Float64
    seed::UInt64
    b_ext::SVector{3,Float64}
    n_active::Int
    n_spin_active::Int
    compute::String
    thermostat::String
end

function Base.show(io::IO, r::LLGResult)
    therm = isfinite(r.kT) ? ", kT = $(r.kT)" : ""
    qt = r.thermostat == "quantum" ? ", quantum" : ""
    tag = r.compute == "cpu" ? "" : ", $(r.compute)"
    print(io, "LLGResult($(r.nsteps) steps, dt = $(r.dt) fs$(therm)$(qt)$(tag), ",
          "$(length(r.times)) measurements, E_end = $(r.energies[end]))")
end

# The resolved, trajectory-defining parameters of one run (everything the
# continuation of a checkpointed run must reproduce verbatim). `kt = NaN` marks
# a deterministic run. On the CPU path `ntasks` stays outside (bit-identical for
# any value); on the GPU path `compute`/`backend_tag`/`workgroupsize` ARE
# trajectory-defining (the gradient fold order depends on them) and therefore
# live here and in the checkpoint (`:cpu` runs carry `("", 0)`).
struct _RunSpec
    prob::LLGProblem
    integrator::AbstractIntegrator
    dt::Float64
    nsteps::Int
    measure_interval::Int
    renorm_interval::Int
    kt::Float64
    seed::UInt64
    observables::Vector{Observable}
    compute::Symbol                  # :cpu | :gpu
    backend_tag::String              # "" on the CPU path
    workgroupsize::Int               # 0 on the CPU path
    thermostat::AbstractThermostat   # ClassicalThermostat() unless quantum sLLG
end

_compute_string(run_spec::_RunSpec)::String =
    run_spec.compute === :cpu ? "cpu" : "gpu:" * run_spec.backend_tag

# The measurement record under construction: the LLGResult arrays plus the count
# of columns filled so far (what a mid-run checkpoint persists).
mutable struct _Trace
    const times::Vector{Float64}
    const energies::Vector{Float64}
    const means::Vector{SVector{3,Float64}}
    const series::Dict{Symbol,Matrix{Float64}}
    k::Int
end

# measurement count of an `nsteps`-step run: step 0, every mi, plus the final
# step when it is off the grid
_nmeas(nsteps::Int, mi::Int)::Int =
    1 + div(nsteps, mi) + (nsteps % mi == 0 ? 0 : 1)

function _make_trace(run_spec::_RunSpec)::_Trace
    nmeas = _nmeas(run_spec.nsteps, run_spec.measure_interval)
    return _Trace(Vector{Float64}(undef, nmeas), Vector{Float64}(undef, nmeas),
                  Vector{SVector{3,Float64}}(undef, nmeas),
                  Dict{Symbol,Matrix{Float64}}(
                      o.name => Matrix{Float64}(undef, o.ncomp, nmeas)
                      for o in run_spec.observables), 0)
end

# The PUBLIC entry door for a starting configuration, shared by `run_llg` and
# `gpu_run_llg`: each active column passes SLCE's projecting unit-direction rule
# (finite, `|‖e‖ − 1| ≤ 1e-6`, component bound of the projected value) and comes
# back exactly on the sphere. The old local check (`< 1e-8`, no projection, no
# component bound) let a near-pole column `5e-9` off unit through the band and
# into a bare `DomainError` from `LegendrePolynomials.dnPl` inside the first
# gradient evaluation. Inactive sites pass through BITWISE (the resume comparison
# and the frozen-spin gates rely on it) but are still validated, non-projecting:
# the energy path (`SLCEMonteCarlo.total_energy` → `_zlm_row!`) evaluates the
# harmonic kernels at EVERY site, so an inactive placeholder with a component
# outside [-1, 1] died as a bare Legendre `DomainError` naming nothing — the exact
# failure shape this door exists to eliminate, surviving on the inactive path
# (review 2026-08-11; MC's own door validates all columns for the same reason).
# Its restore-side twin is `_config_verbatim` (checkpoint.jl), which validates
# WITHOUT projecting — see the Trusted-door note there.
function _config_projected(config0::SpinConfig, active::Vector{Bool})::SpinConfig
    config = copy(config0)
    for s in eachindex(config)
        if active[s]
            u = UnitVector3(config[s]; what = "config0[$s]")
            config[s] = SVector{3,Float64}(u[1], u[2], u[3])
        else
            UnitVector3(config[s], Trusted(); what = "config0[$s] (inactive site)")
        end
    end
    return config
end

"""
    run_llg(prob::LLGProblem, config0::SpinConfig; dt, nsteps,
            integrator = DepondtMertens(), observables = Observable[],
            temperature = nothing, kT = nothing, seed = nothing,
            thermostat = ClassicalThermostat(), measure_interval = 10,
            ntasks = 1, renorm_interval = 1000,
            checkpoint = nothing, checkpoint_interval = 0)
        -> LLGResult

Integrate the LLG for `nsteps` fixed steps of `dt` [fs] from `config0` (unit
vectors; not mutated) — deterministic (`T = 0`) by default, **stochastic LLG**
when a temperature is given.

Each active column of `config0` passes the family's unit-direction door
(`SLCE.UnitVector3`): it must be finite, within `1e-6` of unit norm, and is then
projected exactly onto the sphere before the first step — so a direction carrying
float noise (a rounded file, an off-by-`5e-9` near-pole column that would
otherwise throw a `DomainError` from inside the gradient's Legendre recursion) is
repaired at the door instead of failing mid-run. Inactive sites' entries are
unvalidated placeholders and pass through verbatim (they stay bitwise frozen). Observables are recorded at step 0, every
`measure_interval` steps, and always at the final step (so the last measurement
matches the returned `config` exactly).

- `temperature` [K] XOR `kT` [model energy units] (scalar; both omitted =
  deterministic): switches on the thermal field `G_th,i = σ_i·ξ_i` with
  `σ_i = √(2 α_i kB T ħ magmom_i/(g_i Δt))` — the fluctuation–dissipation
  amplitude for this parametrization (no `(1+α²)`; see `noise.jl`). Requires
  `α > 0` on every active site (noise scales with the damping; an undamped spin
  never thermalizes). One Gaussian 3-vector per active site per step, shared by
  both integrator stages (Stratonovich). To feed [`equilibrium_stats`](@ref)'s
  default evaluables (specific heat &c.), record
  `SLCEMonteCarlo.standard_observables(prob.H)` here.
- `seed`: the noise seed (thermostatted runs only; default: a fresh
  `rand(UInt64)`, recorded in the result). Draws are keyed counter-based Philox
  — the trajectory is a pure function of
  (`prob`, `config0`, `dt`, `nsteps`, `integrator`, `seed`), no RNG state
  exists, and results are bit-identical for any `ntasks`.
- `thermostat`: `ClassicalThermostat()` (default — white noise, the classical
  FDT) or `QuantumThermostat()` (semi-quantum colored noise; requires a
  temperature and `kT·dt/ħ ≤ $(_QT_MAX_TAU)` — see the type's docstring for
  the physics and its validity limits). The quantum filter consumes the SAME
  white draws, so a same-seed classical and quantum run share one underlying
  white realization.
- `integrator`: [`DepondtMertens`](@ref) (default) or [`HeunProjected`](@ref).
- `observables`: a vector of `SLCEMonteCarlo.Observable`s — the SAME definitions
  the Monte Carlo drivers accept (`Observable(name, ncomp, f)` with
  `f(v::SLCEMonteCarlo.MCView)`, including `SLCEMonteCarlo.standard_observables(H)`
  and any user-defined ones). Per the `Observable` contract, `v.energy` is the
  **SLCE** energy (model units, intercept excluded, Zeeman not included) so a
  definition measures identical values on the same configuration in both packages.
  `v.disps` is **empty** here — spin dynamics has no displacement channel — so a
  displacement observable throws rather than reporting zeros. Each
  observable's time series lands in `LLGResult.series[name]` as an
  `ncomp × n_measurements` matrix. Names must be unique.
- `ntasks`: task count for the two per-step field evaluations
  (`SLCEMonteCarlo.energy_gradient!`) — bit-identical results for any value.
- `renorm_interval`: every that many steps, active spins are renormalized to unit
  length (`0` disables). Depondt–Mertens preserves norms to rounding, so this only
  caps the `~ε√nsteps` rounding walk of very long runs; `HeunProjected`
  renormalizes every step by construction.
- `checkpoint`: a JLD2 path for crash-safe restart files (`nothing` disables).
  With a path, a checkpoint is written every `checkpoint_interval` steps
  (`0` ⇒ only at completion) and always once at completion; continue or reload
  with [`resume`](@ref). The noise is a stateless pure function of
  `(seed, site, step)`, so the file carries no RNG state (a quantum
  thermostat's filter state is the one carried array, stored verbatim) — a
  resumed run is
  bit-identical to the uninterrupted one. Writes are atomic (temp file + `mv`).

A deterministic run consumes no RNG at all. Inactive sites stay bitwise frozen
throughout (no noise, no Zeeman).
"""
function run_llg(prob::LLGProblem, config0::SpinConfig; dt::Real, nsteps::Integer,
                 integrator::AbstractIntegrator = DepondtMertens(),
                 observables::Vector{Observable} = Observable[],
                 temperature = nothing, kT = nothing,
                 seed::Union{Nothing,Integer} = nothing,
                 thermostat::AbstractThermostat = ClassicalThermostat(),
                 measure_interval::Integer = 10, ntasks::Integer = 1,
                 renorm_interval::Integer = 1000,
                 checkpoint::Union{Nothing,AbstractString} = nothing,
                 checkpoint_interval::Integer = 0)::LLGResult
    H = prob.H
    n = n_sites(H)
    length(config0) == n || throw(DimensionMismatch(
        "config0 has $(length(config0)) sites but the Hamiltonian has $n"))
    (isfinite(dt) && dt > 0) || throw(ArgumentError("dt must be > 0; got $dt"))
    nsteps >= 0 || throw(ArgumentError("nsteps must be ≥ 0; got $nsteps"))
    ntasks >= 1 || throw(ArgumentError("ntasks must be ≥ 1; got $ntasks"))
    measure_interval >= 1 ||
        throw(ArgumentError("measure_interval must be ≥ 1; got $measure_interval"))
    renorm_interval >= 0 ||
        throw(ArgumentError("renorm_interval must be ≥ 0; got $renorm_interval"))
    allunique(o.name for o in observables) ||
        throw(ArgumentError("observable names must be unique"))
    config = _config_projected(config0, H.site_has_spin)
    dtf = Float64(dt)
    ns = Int(nsteps)
    mi = Int(measure_interval)

    # thermostat resolution (sLLG when a temperature is given)
    thermo = !(temperature === nothing && kT === nothing)
    local kt::Float64, seed_u::UInt64
    if thermo
        kts = resolve_kt(temperature, kT)
        length(kts) == 1 || throw(ArgumentError(
            "run_llg takes a single temperature; got $(length(kts))"))
        kt = kts[1]
        for s = 1:n
            H.site_has_spin[s] || continue
            prob.alpha[s] > 0 || throw(ArgumentError(
                "stochastic LLG needs α > 0 on every active site (site $s has " *
                "α = 0) — the thermal noise scales with the damping"))
        end
        ns < 2^48 || throw(ArgumentError(
            "nsteps must be < 2^48 (the noise-counter capacity); got $ns"))
        seed === nothing || seed >= 0 ||
            throw(ArgumentError("seed must be ≥ 0; got $seed"))
        seed_u = seed === nothing ? rand(UInt64) : UInt64(seed)
    else
        seed === nothing || throw(ArgumentError(
            "seed is only meaningful with a thermostat (pass temperature or kT)"))
        kt = NaN
        seed_u = 0
    end
    fstate = _resolve_quantum_fstate(thermostat, thermo, kt, dtf, H, seed_u)
    run_spec = _RunSpec(prob, integrator, dtf, ns, mi, Int(renorm_interval), kt,
                    seed_u, observables, :cpu, "", 0, thermostat)
    checkpointer = _make_llg_checkpointer(checkpoint, checkpoint_interval, prob)
    trace = _make_trace(run_spec)
    trace.k = 1
    _measure!(trace.energies, trace.means, trace.series, observables, 1, 0.0, trace.times,
              prob, config)
    return _llg_loop!(run_spec, config, trace, 0, Int(ntasks), checkpointer, fstate)
end

# The stepping loop from `step0` (already applied) to `run_spec.nsteps`, shared by
# `run_llg` and `resume`. `trace` holds the measurements up to and including step
# `step0`'s grid position; bit-identity of a resumed run rests on every per-step
# effect being a pure function of the absolute step index (the Philox noise
# counter, the renormalization cadence, the measurement grid).
# (`checkpointer` is `nothing` or a `_LLGCheckpointer` — defined in checkpoint.jl, which
# is included after this file, so the annotation stays off.)
function _llg_loop!(run_spec::_RunSpec, config::SpinConfig, trace::_Trace, step0::Int,
                    ntasks::Int, checkpointer,
                    fstate::Union{Nothing,_FilterState} = nothing)::LLGResult
    prob = run_spec.prob
    H = prob.H
    scratch = _LLGScratch(n_sites(H))
    thermo = isfinite(run_spec.kt)
    sigma = thermo ? _sigma_noise(prob, run_spec.kt, run_spec.dt) : Float64[]
    ns = run_spec.nsteps
    mi = run_spec.measure_interval
    for step = (step0 + 1):ns
        # fstate !== nothing ⟺ quantum thermostatted run (run_llg's invariant);
        # both fills draw the same slots-0/1 white triple — shared realization
        if thermo
            if fstate === nothing
                _fill_noise!(scratch.gth, H, sigma, run_spec.seed, step)
            else
                _fill_noise_quantum!(scratch.gth, H, sigma, fstate.x, fstate.filter,
                                     run_spec.seed, step)
            end
        end
        _step!(run_spec.integrator, config, prob, run_spec.dt, scratch, ntasks)
        if run_spec.renorm_interval > 0 && step % run_spec.renorm_interval == 0
            _renormalize_active!(H, config)
        end
        if step % mi == 0 || step == ns
            trace.k += 1
            # time = step count × dt, never accumulated
            _measure!(trace.energies, trace.means, trace.series, run_spec.observables, trace.k,
                      step * run_spec.dt, trace.times, prob, config)
        end
        _checkpoint_llg!(checkpointer, run_spec, config, trace, step, false, fstate)
    end
    _checkpoint_llg!(checkpointer, run_spec, config, trace, ns, true, fstate)   # the completion write
    return LLGResult(trace.times, trace.energies, trace.means, trace.series, config, ns,
                     run_spec.dt, mi, run_spec.kt, run_spec.seed, prob.b_ext,
                     H.n_active, H.n_spin_active,
                     _compute_string(run_spec), _thermostat_string(run_spec.thermostat))
end

# One measurement row: the SLCE energy is computed once and shared by the
# dynamical-energy record (+ Zeeman) and every user observable (which receives it
# per the `Observable` contract — SLCE energy, model units, intercept excluded).
function _measure!(energies::Vector{Float64}, means::Vector{SVector{3,Float64}},
                   series::Dict{Symbol,Matrix{Float64}},
                   observables::Vector{Observable}, k::Int, t::Float64,
                   times::Vector{Float64}, prob::LLGProblem,
                   config::SpinConfig)::Nothing
    e_sce = SLCEMonteCarlo.total_energy(prob.H, config)
    times[k] = t
    energies[k] = e_sce + _zeeman_energy(prob, config)
    means[k] = _mean_active(prob.H, config)
    view = SLCEMonteCarlo.MCView(prob.H, config, SVector{3,Float64}[], e_sce)
    for o in observables
        v = o.f(view)
        col = @view series[o.name][:, k]
        if o.ncomp == 1
            # Mirror the ncomp > 1 branch's named error: a 1-element vector here
            # would otherwise die as a bare MethodError on the assignment.
            v isa Real || throw(DimensionMismatch(
                "observable $(o.name) returned a $(typeof(v)); declared ncomp = 1 " *
                "— a scalar observable must return a Real (return v[1], or declare " *
                "the component count)"))
            col[1] = v
        else
            length(v) == o.ncomp || throw(DimensionMismatch(
                "observable $(o.name) returned $(length(v)) components; " *
                "declared ncomp = $(o.ncomp)"))
            col .= v
        end
    end
    return nothing
end

# Unweighted mean direction over active sites (the sibling magnetization
# convention); zero when no site is active.
function _mean_active(H::TiledHamiltonian, config::SpinConfig)::SVector{3,Float64}
    # The same arithmetic as SLCEMonteCarlo's `:m` observable (`_mean_spin`), so
    # `mean_spins` and `series[:m]` agree bitwise: on an all-spin-active lattice the
    # pairwise `sum`, otherwise the sequential masked loop. A sequential loop
    # everywhere differed from the pairwise sum by ULPs on large lattices.
    H.n_spin_active == n_sites(H) > 0 && return sum(config) / H.n_spin_active
    acc = zero(SVector{3,Float64})
    na = 0
    @inbounds for s = 1:n_sites(H)
        H.site_has_spin[s] || continue
        acc += config[s]
        na += 1
    end
    return na == 0 ? acc : acc / na
end

function _renormalize_active!(H::TiledHamiltonian, config::SpinConfig)::Nothing
    @inbounds for s = 1:n_sites(H)
        H.site_has_spin[s] || continue          # inactive spins stay bitwise frozen
        config[s] = config[s] / norm(config[s])
    end
    return nothing
end
