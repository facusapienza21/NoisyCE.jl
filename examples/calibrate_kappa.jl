import Pkg
Pkg.activate(@__DIR__)

using NoisyCE
using Distributions
using Random
using Statistics
using Plots: plot, plot!, scatter!, Shape, cgrad, savefig, mm

# ---------------------------------------------------------------
# What this script does
#
# The GMS threshold is κ_n = c · √log(n_eff). We sweep c and n
# under two null scenarios (size) and two near-boundary alternative
# scenarios (power). Alternatives are kept deliberately close to
# the null so power is between 0 and 1 — far-apart distributions
# always reject regardless of c, masking its effect.
#
# d = 24 = 4! ordinal patterns (embedding dimension 4, lag 1).
# ---------------------------------------------------------------

const N_MC   = 1000   # Monte Carlo replications per (n, c) cell
const B_boot = 500    # bootstrap replicates per test call
const α      = 0.05

c_grid = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
n_grid = [100, 200, 500, 1000]   # realistic n = N - (d-1)τ for d=4, τ=1

d = 24   # 4! ordinal patterns

# Linear distribution sorted descending: most weight on first pattern
const linear_d = let w = float.(d:-1:1); w ./ sum(w) end

# Mix uniform with linear: ε=0 → uniform, ε=1 → fully concentrated
mix(ε) = (1 - ε) .* fill(1/d, d) .+ ε .* linear_d

# ---------------------------------------------------------------
# Scenarios
#
# Null A:  p = q = uniform  (all constraints binding)
# Alt A:   p = uniform, q = mix(0.15)   — q barely majorizes p
#
# Null B:  p = mix(0.5),  q = mix(0.2)  — p clearly majorizes q
# Alt B:   p = mix(0.2),  q = mix(0.3)  — q barely majorizes p
# ---------------------------------------------------------------

p_nullA = fill(1/d, d);  q_nullA = fill(1/d, d)
p_altA  = fill(1/d, d);  q_altA  = mix(0.15)

p_nullB = mix(0.5);  q_nullB = mix(0.2)
p_altB  = mix(0.2);  q_altB  = mix(0.3)

# Sanity checks
for (label, p, q) in [("nullB", p_nullB, q_nullB),
                       ("altA",  q_altA,  p_altA),
                       ("altB",  q_altB,  p_altB)]
    Sp = majorization_curve(p); Sq = majorization_curve(q)
    @assert all(Sp[1:d-1] .>= Sq[1:d-1]) "$label majorization check failed"
end

# ---------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------

function rejection_rate(p_true, q_true, n, c; seed=42)
    rng = MersenneTwister(seed)
    rejects = 0
    for _ in 1:N_MC
        p_hat = rand(rng, Multinomial(n, p_true)) ./ n
        q_hat = rand(rng, Multinomial(n, q_true)) ./ n
        r = majorization_test(p_hat, q_hat, n, n; B=B_boot, α=α, c=c)
        rejects += r.reject
    end
    return rejects / N_MC
end

println("Running $(length(n_grid) * length(c_grid) * 4) cells ",
        "(N_MC=$N_MC, B=$B_boot each)...")

sizes_A = [rejection_rate(p_nullA, q_nullA, n, c) for n in n_grid, c in c_grid]
sizes_B = [rejection_rate(p_nullB, q_nullB, n, c) for n in n_grid, c in c_grid]
power_A = [rejection_rate(p_altA,  q_altA,  n, c) for n in n_grid, c in c_grid]
power_B = [rejection_rate(p_altB,  q_altB,  n, c) for n in n_grid, c in c_grid]

println("Done.")

# ---------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------

n_colors = cgrad(:viridis, length(n_grid); categorical=true)
ranks    = collect(0:d) ./ d

# Plot only the unique distributions to avoid invisible overlapping lines.
# Each entry is (prob_vector, color, linestyle, label).
function lorenz_panel(curves, title_str)
    mc(p) = [0.0; majorization_curve(p)]
    p = plot(; title=title_str,
               xlabel="Rank / d", ylabel="Cumulative prob.",
               xlims=(0, 1), ylims=(0, 1),
               framestyle=:box, grid=:none, legend=:topleft)
    for (prob, col, ls, lbl) in curves
        plot!(p, ranks, mc(prob); color=col, linewidth=2, linestyle=ls, label=lbl)
    end
    return p
end

function rate_panel(rates, title_str, ylabel_str, ylims_val; shade_null=true)
    p = plot(; title=title_str,
               xlabel="c  (κₙ = c · √log n_eff)",
               ylabel=ylabel_str,
               ylims=ylims_val,
               xlims=(c_grid[1] - 0.05, c_grid[end] + 0.05),
               legend=:topright, framestyle=:box, grid=:none)
    if shade_null
        plot!(p, Shape([c_grid[1], c_grid[end], c_grid[end], c_grid[1]],
                       [0.0, 0.0, α, α]);
              fillcolor=:gray, fillalpha=0.12, linewidth=0, label="")
    end
    plot!(p, [c_grid[1], c_grid[end]], [α, α];
          color=:gray, linewidth=1.2, linestyle=:dash, label="α = $α")
    for (i, n) in enumerate(n_grid)
        plot!(p, c_grid, rates[i, :];
              color=n_colors[i], linewidth=2, marker=:circle,
              markersize=5, label="n = $n")
    end
    return p
end

# Scenario A: p_null = p_alt = uniform — only 2 distinct distributions
curves_A = [
    (p_nullA, :black,     :solid, "p  (null & alt, uniform)"),
    (q_nullA, :black,     :dash,  "q  null  (= uniform)"),
    (q_altA,  :steelblue, :dash,  "q  alt   (mix ε=0.15)"),
]

# Scenario B: all four are distinct
curves_B = [
    (p_nullB, :black,     :solid, "p  null  (mix ε=0.5)"),
    (q_nullB, :black,     :dash,  "q  null  (mix ε=0.2)"),
    (p_altB,  :steelblue, :solid, "p  alt   (mix ε=0.2)"),
    (q_altB,  :steelblue, :dash,  "q  alt   (mix ε=0.3)"),
]

# ---------------------------------------------------------------
# Figure: 2 rows × 3 columns
#   col 1 — majorization curves
#   col 2 — empirical size vs c
#   col 3 — empirical power vs c
# ---------------------------------------------------------------

fig = plot(
    lorenz_panel(curves_A, "Scenario A — majorization curves  (d=24)"),
    rate_panel(sizes_A, "Size A",  "Rejection rate", (0.0, 0.20); shade_null=true),
    rate_panel(power_A, "Power A", "Rejection rate", (0.0, 1.05); shade_null=false),
    lorenz_panel(curves_B, "Scenario B — majorization curves  (d=24)"),
    rate_panel(sizes_B, "Size B",  "Rejection rate", (0.0, 0.20); shade_null=true),
    rate_panel(power_B, "Power B", "Rejection rate", (0.0, 1.05); shade_null=false),
    layout = (2, 3),
    size   = (1400, 800),
    dpi    = 200,
    margin = 6mm,
)

savefig(fig, joinpath(@__DIR__, "figures", "calibrate_kappa.png"))
println("Saved calibrate_kappa.png")
