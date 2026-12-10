module NoisyCE

using ComplexityMeasures
using StatsOrdinalPatterns
using DifferentialEquations
using StochasticDiffEq
using LinearAlgebra
using Statistics
using Distributions
using Plots

# Extras
using Infiltrator

include("timeseries.jl")
include("majorization.jl")
include("majorization_test.jl")

end
