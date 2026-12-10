# NoisyCE

[![CI](https://github.com/facusapienza21/NoisyCE.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/facusapienza21/NoisyCE.jl/actions/workflows/CI.yml?query=branch%3Amain)

Companion code for the paper

> **TODO: paper title**
> TODO: authors. *TODO: journal* (2026). DOI: TODO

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

`examples/Manifest.toml` fixes the exact version of every package. Two dependencies are
not in the General registry and are installed directly from GitHub at a fixed commit:

- [StatsOrdinalPatterns.jl](https://github.com/facusapienza21/StatsOrdinalPatterns.jl):
  the majorization test (`test_op_majorization`) used in the paper is part of an open pull
  request to this package. The environment uses the fork at tag `chaos-paper-v1`
  (commit `b99dd0e`).
- [Brownian.jl](https://github.com/uow-statistics/Brownian.jl) at commit `a13794d`,
  used to simulate fractional Brownian motion.

## Running the package tests

```bash
julia +1.10.6 --project=. -e 'using Pkg; Pkg.test()'
```

## Citation

If you use this code, please cite the paper above. TODO: add BibTeX and the Zenodo DOI of
this repository.

## License

MIT, see [LICENSE](LICENSE).
