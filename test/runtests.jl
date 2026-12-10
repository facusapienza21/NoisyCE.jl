ENV["GKSwstype"] = "100"   # headless GR backend for the plotting tests

using NoisyCE
using Test
using Random
using Statistics
using Plots

@testset verbose=true "NoisyCE.jl" begin

    @testset "add_noise" begin
        Random.seed!(42)
        t = collect(range(0.0, 1.0; length=500))
        x = sin.(2π .* t)

        # σ = 0 leaves the signal unchanged
        @test add_noise(t, x; σ=0.0) == x

        # White noise: right length and standard deviation
        y = add_noise(t, x; σ=0.5)
        @test length(y) == length(x)
        @test isapprox(std(y .- x), 0.5; rtol=0.15)

        # Correlated (OU) noise: consecutive increments are strongly correlated
        z = add_noise(t, zeros(length(t)); σ=1.0, λ=0.1)
        @test all(isfinite, z)
        @test cor(z[1:end-1], z[2:end]) > 0.8
    end

    @testset "ordinal_entropy_complexity" begin
        Random.seed!(42)

        # A monotone series has a single ordinal pattern: H = C = 0
        H, C = ordinal_entropy_complexity(collect(1.0:1000.0); d=4)
        @test H ≈ 0 atol=1e-12
        @test C ≈ 0 atol=1e-12

        # White noise is close to maximal entropy and minimal complexity
        H, C = ordinal_entropy_complexity(randn(100_000); d=4)
        @test H > 0.99
        @test C < 0.02

        # Values lie in [0, 1] for a deterministic chaotic signal (logistic map)
        x = zeros(5_000); x[1] = 0.4
        for i in 2:length(x)
            x[i] = 4.0 * x[i-1] * (1 - x[i-1])
        end
        H, C = ordinal_entropy_complexity(x; d=5, τ=1)
        @test 0 < H < 1
        @test 0 < C < 1
    end

    @testset "CH-plane plotting" begin
        p = plot_CH_plane(plot(); d=3)
        @test p isa Plots.Plot

        q = shade_admissible_noise!(plot(), 0.5, 0.2,
                                    [0.0, 0.5, 1.0], [0.0, 0.4, 0.0],
                                    [0.0, 0.5, 1.0], [0.0, 0.1, 0.0];
                                    color=:blue)
        @test q isa Plots.Plot
    end

end
