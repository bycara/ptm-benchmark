# Running DeepMVP and MTPrompt-PTM on TRUBA

This workflow covers the DeepMVP and MTPrompt-PTM part of the benchmark. It
downloads EPSD, dbPSP and PhosPhAt, builds a FASTA and a label file for each,
runs both tools on TRUBA GPU nodes through Slurm, and writes the ten metrics
from the benchmark design.

Anything in `<ANGLE_BRACKETS>` is a placeholder for your own TRUBA details.
Check partition names and the cores-per-GPU rules against
https://docs.truba.gov.tr/ before the first run; they are set in
`config/config.yaml` under `tools.<tool>.slurm`.

## 1. One-time setup on the login node

```bash
ssh <TRUBA_USERNAME>@<TRUBA_LOGIN_HOST>
cd /arf/scratch/<TRUBA_USERNAME>          # run jobs from scratch, not home
git clone https://github.com/bycara/ptm-benchmark.git
cd ptm-benchmark

# conda or mamba must be on PATH (your own Miniforge install, or a TRUBA module)
conda env create -f workflow/envs/snakemake.yaml
conda activate snakemake
```

Edit two files:

- `profiles/truba/config.yaml`: `slurm_account`, `conda-prefix` (a folder on
  scratch) and `slurm_partition` (only used by jobs without their own
  partition).
- `config/config.yaml`: GPU partitions, cores, memory and time per tool;
  `sampling.max_proteins` (how many proteins per dataset; `null` = all).

### GPU partitions

See which GPU partitions your account can use:

```bash
sinfo -s | grep -i cuda
sacctmgr show assoc user=$USER format=account,partition%30,qos%30
```

Both tools default to `akya-cuda` (4x V100 16 GB per node). TRUBA rejects a
GPU job unless it asks for a fixed number of cores per GPU *on one node*:
10 per GPU on `akya-cuda`, 20 per GPU on `barbun-cuda` (2x P100 16 GB). If you
switch partitions, change `cpus` with it. `palamut-cuda` and `kolyoz-cuda`
are only open to some projects.

To test a request by hand before a full run:

```bash
sbatch -A <TRUBA_ACCOUNT> -p akya-cuda -N 1 --cpus-per-task=10 --gres=gpu:1 -t 5 --wrap="nvidia-smi"
```

### DeepMVP models (manual step)

The pretrained models are not in the DeepMVP git repository. Download them
from the Download tab of http://deepmvp.ptmax.org/, unpack the `.tar.gz` and
put the contents in `resources/models/deepmvp/`, so that
`resources/models/deepmvp/phosphorylation_st/model.json` exists. If you have a
direct link to the archive, set `tools.deepmvp.models_url` instead and the
workflow downloads it.

## 2. Fetch everything that needs the internet

Compute nodes are assumed to have no internet, so downloads, tool checkouts,
model weights and conda environments are made on the login node first:

```bash
snakemake --profile profiles/truba --conda-create-envs-only
snakemake --profile profiles/truba setup_all     # tools, checkpoints, ESM-2 cache
snakemake --profile profiles/truba prepare_all   # datasets -> data/processed/<dataset>/
```

`prepare_all` is also how you get only the FASTA files. Look at
`data/processed/<dataset>/prep_report.json` for each dataset: it lists which
columns were used, where the sequences came from and how many sites were
dropped and why. If a column was matched wrongly, set it by name under
`sources.<dataset>.columns` in `config/config.yaml`.

If a site blocks downloads, download the file yourself and set
`sources.<dataset>.local_path` (and `reference_fasta.local_path` for
PhosPhAt).

## 3. Run the benchmark

Snakemake itself stays on the login node and submits the GPU jobs. Run it in
`tmux` or `screen` so it survives a dropped connection:

```bash
tmux new -s ptm
conda activate snakemake
snakemake --profile profiles/truba
```

Check jobs with `squeue -u $USER`. Slurm logs go to `.snakemake/slurm_logs/`,
tool logs to `logs/`.

## What you get

| Path | Content |
| --- | --- |
| `data/processed/<dataset>/proteins.fasta` | standardized protein sequences, `>ID` headers |
| `data/processed/<dataset>/sites.tsv` | validated known phosphosites |
| `data/processed/<dataset>/labels.tsv` | every S/T/Y with label 1 (known site) or 0 |
| `results/<dataset>/<tool>/predictions.tsv` | protein, position, residue, score |
| `results/<dataset>/<tool>/metrics.json` | the ten metrics, overall and per residue |
| `results/<dataset>/<tool>/profile/` | GNU time report, `nvidia-smi` samples, host and GPU name |
| `results/<dataset>/<tool>/benchmark.tsv` | Snakemake's own time and memory record |
| `results/summary.tsv` | all tools, datasets and residues in one table |

## How each piece works

**Datasets.** EPSD is a zip per species (`sources.epsd.species`, default
`Total`). dbPSP is a text table. Both give UniProt accessions and positions; if
the download has no sequences, they are fetched from the UniProt REST API and
cached in `data/raw/<dataset>/uniprot_cache.fasta`. PhosPhAt gives
phosphopeptides per AGI code and has no protein sequences, so its FASTA is
built from the TAIR10 proteome (Ensembl Plants) and each site is found by
matching its peptide to the protein. Every site is checked against the
sequence; mismatches are dropped and counted. Non-standard residues become
`X`. Proteins are then sampled (`sampling.max_proteins`, fixed seed).

**DeepMVP** (`bzhanglab/DeepMVP`, pinned commit) runs `DeepMVP.py predict -t 2`
with only the `phosphorylation_st` and `phosphorylation_y` models.
`TF_FORCE_GPU_ALLOW_GROWTH` is set so the VRAM figure is real use.

**MTPrompt-PTM** (`hanye311/MTPrompt-PTM`, pinned commit) runs `test.py` once
each for `Phosphorylation_S`, `_T` and `_Y`. The model crashes on proteins
longer than 1024 residues, so those are split into overlapping 1022-residue
windows and each site keeps the score from the window where it is farthest
from a cut. Its scores are rounded to 3 decimals by the tool itself.

**Metrics.** Threshold-based metrics use `evaluation.threshold` (0.5).
AUPRC is the trapezoidal area under the precision-recall curve, as in the
design; average precision is reported next to it. Wall-clock time and peak
RAM come from GNU time, peak VRAM from `nvidia-smi` sampled every second.
Residues a tool did not score are counted in `unscored`.

## Tests

```bash
python -m pytest tests
```
