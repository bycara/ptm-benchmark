# Running the phosphosite predictors on TRUBA

This workflow covers five tools: DeepMVP, MTPrompt-PTM, MusiteDeep, DeepPhos
and ClasPP. It downloads EPSD, dbPSP and PhosPhAt, builds a FASTA and a label
file for each, runs every tool on TRUBA GPU nodes through Slurm, writes the
metrics of the proposal, and compares the tools with the statistical tests of
the plan.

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

All five tools default to `akya-cuda` (4x V100 16 GB per node). TRUBA rejects a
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

### MusiteDeep and DeepPhos models (nothing to download)

Both ship their pre-trained general models inside the git repository, so
`setup_all` is all they need. MusiteDeep's clone is large, about 2 GB,
because it carries 193 model files for every PTM type; DeepPhos' is about
150 MB.

Both were written for Python 2.7 and the Keras 1/2.0 era. Nothing about them
is rewritten: a patch rule fixes the few Python 3 problems on their
prediction path (a `print` statement, an integer division used as a slice
index, an implicit relative import and `DataFrame.as_matrix()`, which pandas
removed), each patch is idempotent, and `src/patch_musitedeep.py` and
`src/patch_deepphos.py` list exactly what they change. Their environments pin
TensorFlow 1.15 with Keras 2.2.4 and 2.0.8, which is what their code loads.

### ClasPP weights (downloaded from Hugging Face)

ClasPP's GitHub repository carries the code but no weights. The same code plus
the trained checkpoint is in its Hugging Face copy, so `setup_all` downloads
`finalCheckpoint_25_05_11/` from `esbglab/Claspp_forward` into
`resources/models/claspp/` and links it into the checkout, because
`claspp_forward.py` loads it by a path relative to its own folder. The folder
is about 5.4 GB, and the revision is pinned in `config/config.yaml` like the
git commits: `modeling_esm.py` and `configuration_esm.py` are byte-identical in
that revision and in the pinned GitHub commit, so the code the workflow checks
out and these weights are the same pair the authors published. If the login node cannot reach
huggingface.co, fetch the folder yourself (`git lfs clone
https://huggingface.co/esbglab/Claspp_forward`) and set
`tools.claspp.checkpoint_local_path` to it; the rest of the run never needs the
site, since the GPU job sets `HF_HUB_OFFLINE`. The download step runs in a small
environment of its own, so it does not wait for ClasPP's torch environment to
be built, keeps its cache under `resources/cache/huggingface` instead of the
home quota, and is retried: when the login node's CPU-time limit kills it
part-way, the next attempt continues from what is already on disk.

ClasPP scores 12 PTM types at once for a 21 residue peptide, and only its
phosphorylation columns are read here (`S_Phosphorylation`,
`T_Phosphorylation`, `Y_Phosphorylation`). Its FASTA mode scrapes a peptide for
every residue, de-duplicates them and reports scores per peptide with no
protein or position, which cannot be scored against the labels, so the workflow
builds the same 21mers itself (`src/claspp_input.py`) and uses the tool's
peptide mode, which keeps the input order. Nothing in its model code is
changed: the only accommodation is the batch size, which is lowered by one when
a run would end on a batch holding a single peptide, since the tool squeezes
the batch dimension away and crashes on that.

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

The extra metrics can be run on their own once the predictions are done, and
none of them re-runs a prediction:

```bash
snakemake --profile profiles/truba results/timing_summary.tsv
snakemake --profile profiles/truba results/structure_summary.tsv
snakemake --profile profiles/truba results/robustness_summary.tsv
snakemake --profile profiles/truba results/statistics_summary.tsv
```

`structure_summary.tsv` downloads from AlphaFold and `statistics_summary.tsv`
only reads finished results, so both run on the login node; timing and
robustness submit short GPU jobs.

### Adding a tool to results you already have

Pulling a new tool also changes the shared rule files, and Snakemake's default
rerun triggers then count the other tools' finished jobs as out of date, which
would resubmit days of GPU work. Ask it to go by file times instead:

```bash
snakemake --profile profiles/truba -n --rerun-triggers mtime      # check first
snakemake --profile profiles/truba --rerun-triggers mtime
```

`--rerun-triggers` takes a list, so it swallows anything after it: put the
targets **before** the flag, or it fails with `invalid choice:
results/...`.

```bash
snakemake --profile profiles/truba results/epsd/claspp/predictions.tsv --rerun-triggers mtime
```

### Rebuilding PhosPhAt after the sequence fix

Until December 2026 the PhosPhAt arm scored the phosphopeptides themselves
rather than the proteins they came from: the table has a `sequence` column that
holds the peptide, preparation preferred a table sequence column over the
reference proteome, and so `proteins.fasta` held sequences of median length 13.
That is why PhosPhAt was small (3,253 candidate sites), half positive, and
every tool came out near chance on it. The TAIR10 proteome was downloaded and
never used.

The fix is `sequence_priority: reference` plus `columns.sequence: "none"` for
PhosPhAt in `config/config.yaml`, so sequences come from TAIR10 and nothing
else. Rebuild that dataset alone, and read the report before spending GPU time:

```bash
# 1. prepare PhosPhAt again (login node, a few minutes)
snakemake --profile profiles/truba data/processed/phosphat/proteins.fasta \
    --rerun-triggers mtime --forcerun data/processed/phosphat/proteins.fasta

# 2. check what it built
python - <<'PY'
import json
r = json.load(open("data/processed/phosphat/prep_report.json"))
print({k: r[k] for k in ("sequence_source", "sequence_priority", "proteins_selected",
                         "positive_sites", "labels")})
print(r["dropped"])
print(r.get("reference_match"))
PY
awk '/^>/{n++; next}{L[n]+=length($0)} END{for(i=1;i<=n;i++) s+=L[i]; print n" proteins, mean length "s/n}' \
    data/processed/phosphat/proteins.fasta

# 3. re-run the five tools on PhosPhAt only, then the summaries
snakemake --profile profiles/truba -n --rerun-triggers mtime      # check the job list
snakemake --profile profiles/truba --rerun-triggers mtime
```

`--rerun-triggers mtime` is what keeps EPSD and dbPSP out of it: their inputs
have not changed, while PhosPhAt's `proteins.fasta` is now newer than every
prediction made from it, so only that arm and the summary tables rebuild.

What the report should say: `sequence_source` `{"reference": ...}`, a mean
protein length in the hundreds, and a positive rate near the other datasets'
few per cent rather than 48%. `reference_match` gives, per column of the
table, the share of its ids the TAIR10 proteome knows, skipping columns that do
not look like ids at all; if the column holding the AGI codes is not the one
preparation picked, and config.yaml does not name one, it switches to it and
records that under `protein_column_switched`. PhosPhAt's own report settled
this: `code` 0.996 against `uniprot` 0.659, which is why
`columns.protein` is `code` and a third of the proteins are no longer dropped. A table keyed by UniProt accession
instead is translated through `data/raw/phosphat/id_map.tsv`
(`protein_id_map: true`), the same mapping the solvent-accessibility metric
uses.

### Keeping Snakemake alive on the login node

TRUBA limits the CPU time of every process on the login node (5 minutes soft,
6 minutes hard on arf-ui1). Snakemake's controller uses little CPU, but over a
day of waiting for the GPU queue it reaches the limit and is killed (`CPU time
limit exceeded` or `Killed` in tmux) while its Slurm jobs keep running.

Start the run with `src/truba_snakemake.sh` instead of calling `snakemake`
directly. When Snakemake is killed, the script waits until `squeue -u $USER`
is empty (so nothing is submitted twice; jobs that finish meanwhile are kept),
clears the lock and starts it again with a fresh CPU budget. It stops when
Snakemake ends on its own or after 30 restarts.

```bash
tmux new -s ptm          # or: tmux attach -t ptm
conda activate snakemake
bash src/truba_snakemake.sh
```

Because it waits for an empty queue, other Slurm jobs of yours delay a
restart. The heavy login-node steps are cheap or resumable (`structure_rsa`
caches each protein and is retried), so each fits in its own CPU budget. The
controller is not
run as a Slurm job, because the AlphaFold and UniProt downloads need the
login node's internet access and TRUBA's CPU partitions expect whole-node
sized jobs.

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
| `results/<dataset>/<tool>/metrics_per_protein.tsv` | the same metrics per protein, as paired samples for the statistical tests |
| `results/<dataset>/<tool>/timing/` | batch timing runs and their medians |
| `results/<dataset>/structure/rsa.tsv` | solvent accessibility of every S/T/Y with a structure |
| `results/<dataset>/<tool>/structure_metrics.tsv` | how many predicted sites are on the surface |
| `results/robustness/<tool>/robustness.tsv` | behaviour on each malformed input, with its tier |
| `results/<dataset>/<tool>/structure_per_protein.tsv` | exposed share of the predicted sites per protein, for the statistical tests |
| `results/statistics_summary.tsv`, `.json` | Friedman and Wilcoxon results for every dataset and metric |
| `results/summary.tsv` | all tools, datasets and residues in one table |
| `results/metrics_per_protein.tsv`, `results/timing_summary.tsv`, `results/structure_summary.tsv`, `results/robustness_summary.tsv` | the same, collected across tools and datasets |

## How each piece works

**Datasets.** EPSD is a zip per species (`sources.epsd.species`, default
`Total`). dbPSP is a text table. Both give UniProt accessions and positions; if
the download has no sequences, they are fetched from the UniProt REST API and
cached in `data/raw/<dataset>/uniprot_cache.fasta`. PhosPhAt gives
phosphopeptides per AGI code and has no protein sequences, so its FASTA is
built from the TAIR10 proteome (Ensembl Plants) and each site is found by
matching its peptide to the protein. Its own `sequence` column holds that
peptide, not the protein, so it is switched off and
`sequence_priority: reference` makes the proteome the only source. Every site is checked against the
sequence; mismatches are dropped and counted. Non-standard residues become
`X`. Proteins are then sampled (`sampling.max_proteins`, fixed seed).

**DeepMVP** (`bzhanglab/DeepMVP`, pinned commit) runs `DeepMVP.py predict -t 2`
with only the `phosphorylation_st` and `phosphorylation_y` models.
`TF_FORCE_GPU_ALLOW_GROWTH` is set so the VRAM figure is real use.

**MTPrompt-PTM** (`hanye311/MTPrompt-PTM`, pinned commit) runs `test.py` once
each for `Phosphorylation_S`, `_T` and `_Y`. The model crashes on proteins
longer than 1024 residues, so those are split into overlapping 1022-residue
windows and each site keeps the score from the window where it is farthest
from a cut. `test.py` rounds its probabilities to 3 decimals, which collapsed
85% of EPSD's sites to exactly 0.0 and so pushed its AUROC towards 0.5 (a tie
counts as half a correctly ordered pair); `src/patch_mtprompt.py` keeps the
probabilities as the model computed them, so the AUROC comparison with the
other tools, which all write full precision, is fair. Nothing else
about the tool changes.

**MusiteDeep** (`duolinwang/MusiteDeep`, pinned commit) runs
`MusiteDeep_Keras2.0/MusiteDeep/predict_batch.py -predict-type general`, which
reads the FASTA directly: five ensemble models for S and T, twenty-five for Y,
reloaded for every batch of 500 sites, which is why its Slurm time is set
higher. It takes the protein id from the whole FASTA header line, so the `>`
and any description are stripped again when its output is normalized.

**DeepPhos** (`USTC-HIlab/DeepPhos`, pinned commit) has no command-line
interface: `predict.py` hard-codes its settings in `main()` and reads a CSV of
protein, position and sequence. `src/deepphos_input.py` writes that CSV with
one pre-cut 51-residue window per S/T/Y (the site in the middle, `*` padding
at the protein ends), which is exactly the window DeepPhos would cut from the
full sequence but without repeating the sequence for every site; residues
outside the 20 standard letters become `*`, because its one-hot table has no
entry for them and raises a `KeyError`. `src/run_deepphos.py` then builds the
51, 33 and 15 residue encodings with the repository's own `getMatrixInput`,
loads `model_general_S,T.h5` and `model_general_Y.h5` through its own
`model_net`, and writes the scores; it checks that DeepPhos kept exactly the
sites the CSV offered before pairing them back up. The conversion is timed
together with the scoring, since the tool cannot run without it.

**ClasPP** (`gravelCompBio/Claspp_forward`, pinned commit) is an ESM-2 150M
multi-label model: one forward pass gives a score for each of 12 PTM types on a
21-residue peptide, and the benchmark reads its three phosphorylation columns.
Its weights are downloaded from Hugging Face (see above). Its FASTA mode
(`-S 1`) cuts a peptide for every residue of the protein, de-duplicates the
peptides and reports one row per peptide with no protein or position, so the
scores cannot be paired with the labels; `src/claspp_input.py` therefore writes
the same 21mers itself, with `-` padding at the protein ends as the tool uses,
and `src/run_claspp.sh` feeds them to the tool's peptide mode (`-S 0`), which
keeps the input order. `src/normalize_claspp.py` pairs each output row with the
site that produced it and fails if the peptide in the row is not the one that
was sent, so a shifted output can never be reported as scores. The residue
decides the column: the tool zeroes `S_Phosphorylation` for a T site and the
other way round, and writes Y from its own output index. `claspp_forward.py`
squeezes the batch dimension away, so a run that would end on a batch holding
one peptide crashes; the batch size is lowered by one until that cannot happen
(a single peptide is sent twice and the repeat dropped). The conversion is
timed with the scoring, as for DeepPhos.

### Positive control: does our ClasPP wrapper reproduce its paper?

ClasPP scores near chance here (AUROC 0.54 on EPSD) while its paper reports
F1 0.85 and AUPRC 0.93 for ST phosphorylation on a 15% holdout of human dbPTM,
whose negatives are residue-matched and filtered to be unlike the positives.
Before that difference is reported as a finding about the model, it is worth
showing that the wrapper reproduces the authors' own number on the authors' own
data. `src/claspp_control.py` does that, in three steps. Only the middle one
needs a GPU, and none of them needs numpy or scikit-learn, so the whole control
runs in ClasPP's own environment.

Download the training and test peptides from the Zenodo record linked in the
tool's README (17674057) on the login node, then:

```bash
# 1. see how the file is read before committing to a run
python src/claspp_control.py inspect --input <test_file> --out-dir results/claspp_control

# 2. write the peptide list and the truth table for one PTM type
python src/claspp_control.py prepare --input <test_file> \
    --out-dir results/claspp_control --group ST_phosphorylation

# 3. score them (GPU), from inside a job on akya-cuda
bash src/run_claspp_peptides.sh resources/tools/claspp/repo \
    results/claspp_control/peptides.txt results/claspp_control/scores.csv

# 4. metrics next to the published ones
python src/claspp_control.py evaluate --out-dir results/claspp_control \
    --group ST_phosphorylation
```

The files to use are the record's per-PTM benchmark sets, which are what the
paper's figures compare on, and whose date matches the checkpoint:
`benchmark_test_HUMAN_hd3_Phosphorylation(ST)-25_05_11.csv` (2,720 peptides,
55% of them positive) and the `(Y)` file. Their columns are `21mer_Peptide` and
a 0/1 `label`, which the script recognizes without flags.

`inspect` prints how the peptide and label columns were found, which centre
residues the file holds and the most common label values, so a file laid out
differently can be handled with `--peptide-column`, `--label-column`,
`--label-field`, `--positive-labels` and `--negative-labels` rather than
guessed at. A file labelled 0/1 takes 1 as the positive; one labelled with the
paper's cluster indices takes the group's own (0 to 4 for ST phosphorylation,
25 for Y), and `prepare` says which rule it used.

Read the result as follows. If AUPRC comes out near 0.93 for
`ST_phosphorylation`, the wrapper is faithful and the low benchmark score is a
property of the model outside its own test distribution, which is a result
worth reporting. If it comes out near the floor, the fault is in how we drive
the tool and the benchmark numbers for ClasPP should be held back. Report the
positive rate the control prints with it: AUPRC cannot be compared between test
sets of different composition, while AUROC can.

**Quality metrics** (proposal 4 to 10) use `evaluation.threshold` (0.5) where
a decision is needed. AUROC and MCC need no threshold. AUPRC and average
precision are still reported, although the updated proposal dropped AUPRC.
Residues a tool did not score are counted in `unscored`.

**Cost metrics** (proposal 1 to 3). The full prediction run is profiled:
wall-clock time and peak RAM from GNU time, peak VRAM from `nvidia-smi`
sampled every second, and throughput as sequences and sites per second. VRAM
is the memory the tool's own processes hold, not the card's total: TensorFlow
1.x (MusiteDeep, DeepPhos) reserves the whole card, and a job that can see
every GPU of a shared node would otherwise count its neighbours' memory. Each
`run.meta` records which was used as `gpu_mem_source=process` (per process) or
`=device` (whole card, where nvidia-smi cannot report per process); a run
profiled before this was added has no such line and measured the whole card,
so its VRAM figure is not comparable - rerun it, or take VRAM from the
`timing` tables, which were all measured the same way. For
the batch-level comparison the statistical plan asks for, the `timing` rules
run each tool on a fixed batch (`timing.batch_size`, 200 sequences) once as a
warm-up and then `timing.repeats` times, and report the medians. That costs
about four extra GPU runs per tool and dataset; set `timing.enable: false` to
skip it.

**Solvent accessibility** (proposal 11). `structure_rsa` downloads the
AlphaFold model of each protein, runs Shrake-Rupley on it, and records the
relative solvent accessibility (RSA) of every S/T/Y; at or above
`structure.rsa_threshold` (0.25) a site counts as exposed and so reachable by
a kinase. `structure_metrics` then reports what share of each tool's predicted
sites is exposed, next to the same figure for the known sites. Raise
`structure.max_proteins` for wider coverage, at the cost of more downloads.

AlphaFold DB is keyed by UniProt accession. EPSD and dbPSP already use those,
and PhosPhAt's AGI codes are translated first: `download_id_map` asks UniProt
for every Arabidopsis entry with its Araport cross-reference and writes
`data/raw/phosphat/id_map.tsv`. A reviewed (Swiss-Prot) entry wins when one
locus maps to several accessions, and `AT1G01010.1` falls back to the locus
`AT1G01010` when the isoform itself is not listed. Another dataset can get the
same treatment by adding an `id_map` block under `sources.<dataset>`, with any
TSV that has an accession column and a column of ids.

A model follows the UniProt sequence, which is not always the isoform the
dataset used. The two sequences are aligned and only positions that carry the
same residue in both are reported, so a site is never scored at a shifted
position; `rsa.tsv` records whether a protein needed alignment and how much of
it matched. A protein below `--min-identity` (0.8) is skipped. Pass
`--no-align` to require identical sequences instead.

`rsa_report.json` says what happened to each protein: `no_uniprot_accession`
counts ids that could not be translated, `no_alphafold_model` the accessions
AlphaFold does not hold, `low_sequence_identity` and
`model_sequence_mismatch` the proteins whose sequence is too far from the
model, and `examples` shows the first few. `structure.max_proteins` counts
proteins that worked, not attempts, so misses do not eat into the budget.

To see the coverage for one dataset before running everything:

```bash
snakemake --profile profiles/truba results/phosphat/structure/rsa.tsv
cat results/phosphat/structure/rsa_report.json
```

The metric compares the two tools on the same sites, so partial coverage is
still a fair comparison as long as you report `proteins_with_structure` and
`sites` next to it. If a dataset ends up with only a handful of proteins,
leave it out of this metric rather than reporting a figure drawn from a few
proteins.

**Malformed input** (proposal 12). `robustness_cases` builds eight inputs: a
valid control, an empty file, a file with no header, bytes that are not FASTA,
and four files that hold valid sequences next to one corrupted entry (empty
sequence, non-amino-acid characters, an over-long sequence, a duplicate id).
Each tool is run on all of them with a timeout, and the result is scored in
the proposal's tiers: 1 when the bad input is reported and the good sequences
still come out, 2 when it passes unnoticed or the run dies, 3 when the tool
hangs. The tier is assigned automatically from the exit code, the timeout, the
rows that came out and whether the tool said anything, and all of that
evidence is kept in the table, so read `robustness.tsv` and correct the tier
by hand where the automatic call is wrong.

**Statistical tests.** `statistics_summary` runs the two-stage plan of the
report over all datasets at once:

1. **Friedman**, one test per dataset and metric over all tools. The metrics
   are sensitivity, specificity, precision, accuracy, F1, MCC, AUROC and
   solvent accessibility, which on three datasets makes 24 tests. The samples
   are proteins.
2. **Wilcoxon signed-rank** for every pair of tools on the same proteins, only
   where the Friedman test is significant.

p values are corrected with Holm-Bonferroni: the Friedman tests together, and
the pairs of one dataset and metric together (10 for five tools, 15 for six).
A test counts as significant when `p_holm` is below `statistics.alpha`.

How to read `statistics_summary.tsv`:

- `n` is the number of proteins the test used. A protein is left out of a
  metric when it is undefined for any tool: precision and MCC when a tool
  predicts no site in that protein, and solvent accessibility also when the
  protein has no structure. F1 is 0, not undefined, when a tool finds no true
  site, so those proteins stay in.
- Solvent accessibility is the share of a protein's predicted sites with an
  RSA at or above `structure.rsa_threshold`.
- `rank_biserial` gives the direction and size of a pairwise difference: 1
  means `tool_a` is higher in every protein, -1 that `tool_b` is. With a
  thousand proteins a very small difference can be significant, so read it
  next to the p value. A p of 0.0 is one too small to store; write it as
  p < 1e-300.
- The `ALL` / `wall_clock_s` rows test the median batch time, with the
  datasets as samples, separately from the 24 quality tests. Three datasets
  are enough for a Friedman test, but a Wilcoxon test on three pairs cannot go
  below p = 0.25, so it cannot tell which pairs differ. Throughput is not
  tested because it is the inverse of the time.

`statistics_summary.json` holds the same results with the mean rank of every
tool (rank 1 is the lowest value).

If you ran an earlier version, `results/<dataset>/statistics.{tsv,json}` are
left over from the old McNemar and bootstrap tests and can be deleted. To
replace the results without re-running anything on the GPU:

```bash
snakemake --profile profiles/truba --rerun-triggers mtime \
    --forcerun structure_metrics statistics_summary -- results/statistics_summary.tsv
```

## Changing the code after a run

Snakemake watches the rules, not the scripts in `src/`, so editing a script
does not by itself re-run anything. After pulling changes that touch a script,
re-run the rules you want with `--forcerun`, for example:

```bash
snakemake --profile profiles/truba --forcerun structure_rsa
```

That is also why pulling new metric code cannot disturb a prediction run that
is already finished or queued.

## Pushing the results back to GitHub

Do not push the whole working copy. `data/raw/`, `resources/` (models and
AlphaFold structures), `.snakemake/`, `logs/`, the per-site `predictions.tsv`
and `rsa.tsv` files and the GPU sample logs are all ignored on purpose; they
are large and every one of them is regenerable from the workflow.

`.gitignore` allowlists only the small final outputs: `results/summary.tsv`,
`results/metrics_per_protein.tsv`, `results/timing_summary.tsv`,
`results/structure_summary.tsv`, `results/robustness_summary.tsv`,
`results/statistics_summary.{tsv,json}`, the per-dataset `metrics.{json,tsv}`, `metrics_per_protein.tsv`,
`structure_metrics.{json,tsv}`, `structure_per_protein.tsv`, `timing_runs.tsv`, `timing_summary.tsv`,
`robustness.tsv`, `rsa_report.json`, `cases.json`, the `*.time.txt` profiles,
`run.meta`, and `data/processed/*/prep_report.json`.

On the login node:

```bash
cd /arf/scratch/kabaykara/ptm-benchmark
git fetch origin
git checkout claude/project-thread-yh3h3z
git pull --ff-only

# see exactly what would be committed before committing anything
git add -A results data/processed
git status --short

git commit -m "Add TRUBA benchmark results"
git push -u origin claude/project-thread-yh3h3z
```

`git add -A results data/processed` touches only those two trees, so local
edits to `config/config.yaml` or `profiles/truba/config.yaml` (your account,
partitions and conda env directory) stay uncommitted. If you do want those in
git, check first that no credential or absolute home path is in them.

If a file you want is still ignored, `git check-ignore -v <path>` says which
rule is hiding it, and `git add -f <path>` overrides it for that one file.

## Tests

```bash
python -m pytest tests
```
