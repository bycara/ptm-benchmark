# PTM Benchmarking

Benchmark of phosphorylation site predictors on EPSD, dbPSP and PhosPhAt
(BLG 565E). This repository currently holds the Snakemake workflow for
**DeepMVP** and **MTPrompt-PTM** on the TRUBA cluster.

- How to run it: [docs/TRUBA.md](docs/TRUBA.md)
- Settings: [config/config.yaml](config/config.yaml)
- Slurm profile: [profiles/truba/config.yaml](profiles/truba/config.yaml)

```
config/      workflow settings
profiles/    Snakemake profile for TRUBA (Slurm)
workflow/    Snakefile, rules and conda environments
src/         preprocessing, prediction wrappers and metric scripts
data/        raw downloads and processed FASTA / label files (made by the workflow)
results/     predictions, metrics and resource profiles (made by the workflow)
tests/       unit tests for the scripts in src/
```
