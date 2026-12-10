# NoisyCE

[![CI](https://github.com/facusapienza21/NoisyCE.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/facusapienza21/NoisyCE.jl/actions/workflows/CI.yml?query=branch%3Amain)

Companion code for the paper

> Facundo Sapienza. **Noise Effects on Ordinal Pattern Statistics via Majorization.**
> arXiv preprint [arXiv:2608.22463](https://arxiv.org/abs/2608.22463) (2026).

This repository contains the small Julia package `NoisyCE` and the scripts that generate
the figures of the paper.

## Contents

```
src/        NoisyCE package: noise injection, ordinal entropy and complexity, CH-plane plotting
test/       package tests
examples/   scripts that generate the paper figures, with a pinned Julia environment
            (Project.toml + Manifest.toml); figures are written to examples/figures/
```

| Figure | Script |
|---|---|
| Figure 2 | [`examples/figure2.jl`](examples/figure2.jl) |
| Figures 3 and 4 | [`examples/figure3_4.jl`](examples/figure3_4.jl) |
| Figure 5 | [`examples/figure5.jl`](examples/figure5.jl) |
| Figure 6 | in [Svalinn.jl](https://github.com/facusapienza21/Svalinn.jl), see its README |

## Reproducing the figures

The figures were generated with **Julia 1.10.6**. Use that exact version: random number
streams can change between Julia releases, so other versions may give slightly different
figures. With [juliaup](https://github.com/JuliaLang/juliaup):

```bash
juliaup add 1.10.6
git clone https://github.com/facusapienza21/NoisyCE.jl
cd NoisyCE.jl
julia +1.10.6 --project=examples -e 'using Pkg; Pkg.instantiate()'
```

Then run each script from the root of the repository, for example:

```bash
julia +1.10.6 --project=examples examples/figure2.jl
```

`examples/Manifest.toml` fixes the exact version of every package used for the figures.

## Dependencies on forks and open pull requests

Part of the methodology of the paper has been proposed for inclusion in two JuliaDynamics
packages, through pull requests that are still open:

- **StatsOrdinalPatterns.jl**: the bootstrap majorization test `test_op_majorization` is
  proposed in [JuliaDynamics/StatsOrdinalPatterns.jl#11](https://github.com/JuliaDynamics/StatsOrdinalPatterns.jl/pull/11).
  Until it is merged and released, the examples environment installs it from the author's
  fork, [facusapienza21/StatsOrdinalPatterns.jl](https://github.com/facusapienza21/StatsOrdinalPatterns.jl),
  at tag `chaos-paper-v1` (commit `b99dd0e`).
- **ComplexityMeasures.jl**: the Lorenz curve and majorization utilities (`lorenz_curve`,
  `majorizes`) are proposed in [JuliaDynamics/ComplexityMeasures.jl#465](https://github.com/JuliaDynamics/ComplexityMeasures.jl/pull/465).
  Until they are released, the scripts that need them define them locally with the same
  definitions, and the registered ComplexityMeasures.jl is used for everything else.

Once these pull requests are merged and released, a later version of this repository may
switch to the official releases of these packages. Such a version would remove the forked
dependency, and may also pick up later changes made during the review of the pull
requests. To reproduce the figures exactly as published, use release `v1.0.0` of this
repository and its `examples/Manifest.toml`.

One more dependency is not in the General registry and is installed from GitHub at a fixed
commit: [Brownian.jl](https://github.com/uow-statistics/Brownian.jl) at commit `a13794d`,
used to simulate fractional Brownian motion.

## Running the package tests

```bash
julia +1.10.6 --project=. -e 'using Pkg; Pkg.test()'
```

## Citation

If you use this code, please cite:

```bibtex
@article{sapienza2026noise,
  title={Noise Effects on Ordinal Pattern Statistics via Majorization},
  author={Sapienza, Facundo},
  journal={arXiv preprint arXiv:2608.22463},
  year={2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
