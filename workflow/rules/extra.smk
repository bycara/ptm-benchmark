# Metrics added by the updated proposal:
#   2   throughput, measured on a fixed batch with repeats (timing_* rules)
#   11  solvent accessibility of predicted sites (structure_* rules)
#   12  behaviour on malformed input (robustness_* rules)
#
# These rules only read the prediction outputs or run the tools on small extra
# inputs, so they never invalidate a prediction run that is already done.

TIMING = config.get("timing", {})
STRUCT = config.get("structure", {})
ROBUST = config.get("robustness", {})


# --------------------------------------------------------------------------
# Metric 2: batch wall-clock time and throughput, warm-up plus repeats
# --------------------------------------------------------------------------

rule timing_batch_input:
    input:
        tool_input_fasta,
    output:
        f"{OUT}/{{dataset}}/{{tool}}/timing/batch.fasta",
    params:
        n=TIMING.get("batch_size", 200),
    log:
        "logs/timing_batch_input/{dataset}_{tool}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/subset_fasta.py --fasta {input} --out {output} -n {params.n} 2> {log}"


rule timing_deepmvp:
    input:
        fasta=f"{OUT}/{{dataset}}/deepmvp/timing/batch.fasta",
        repo=f"{RES}/tools/deepmvp/repo.ok",
        models=f"{RES}/models/deepmvp_phospho/models.ok",
    output:
        runs=f"{OUT}/{{dataset}}/deepmvp/timing/timing_runs.tsv",
        summary=f"{OUT}/{{dataset}}/deepmvp/timing/timing_summary.tsv",
    params:
        repo=repo_dir("deepmvp"),
        repeats=TIMING.get("repeats", 3),
        warmup=TIMING.get("warmup", 1),
    log:
        "logs/timing_deepmvp/{dataset}.log",
    threads: DMV["slurm"]["cpus"]
    resources:
        slurm_partition=DMV["slurm"]["partition"],
        nodes=DMV["slurm"].get("nodes", 1),
        gres=f"gpu:{DMV['slurm']['gpus']}",
        cpus_per_task=DMV["slurm"]["cpus"],
        mem_mb=DMV["slurm"]["mem_mb"],
        runtime=DMV["slurm"]["runtime"],
    conda:
        "../envs/deepmvp.yaml"
    shell:
        """
        (
        export LD_LIBRARY_PATH="${{CONDA_PREFIX:-}}/lib:${{LD_LIBRARY_PATH:-}}"
        export TF_FORCE_GPU_ALLOW_GROWTH=true
        python {SRC}/timing_batch.py --out-dir $(dirname {output.summary}) --label deepmvp \
            --dataset {wildcards.dataset} --input-fasta {input.fasta} \
            --repeats {params.repeats} --warmup {params.warmup} -- \
            python {params.repo}/DeepMVP.py predict -m $(dirname {input.models}) \
                -d {input.fasta} -t 2 -o '{{out}}'
        ) > {log} 2>&1
        """


rule timing_mtprompt:
    input:
        fasta=f"{OUT}/{{dataset}}/mtprompt/timing/batch.fasta",
        repo=f"{RES}/tools/mtprompt/repo.ok",
        ckpt=MTP["checkpoint_path"],
        cache=f"{RES}/cache/mtprompt_weights.ok",
    output:
        runs=f"{OUT}/{{dataset}}/mtprompt/timing/timing_runs.tsv",
        summary=f"{OUT}/{{dataset}}/mtprompt/timing/timing_summary.tsv",
    params:
        repo=repo_dir("mtprompt"),
        types=" ".join(MTP_TYPES),
        repeats=TIMING.get("repeats", 3),
        warmup=TIMING.get("warmup", 1),
        torch_home=f"{RES}/cache/torch",
        hf_home=f"{RES}/cache/huggingface",
    log:
        "logs/timing_mtprompt/{dataset}.log",
    threads: MTP["slurm"]["cpus"]
    resources:
        slurm_partition=MTP["slurm"]["partition"],
        nodes=MTP["slurm"].get("nodes", 1),
        gres=f"gpu:{MTP['slurm']['gpus']}",
        cpus_per_task=MTP["slurm"]["cpus"],
        mem_mb=MTP["slurm"]["mem_mb"],
        runtime=MTP["slurm"]["runtime"],
    conda:
        "../envs/mtprompt.yaml"
    shell:
        """
        (
        export TORCH_HOME=$(realpath {params.torch_home}) HF_HOME=$(realpath {params.hf_home})
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        python {SRC}/timing_batch.py --out-dir $(dirname {output.summary}) --label mtprompt \
            --dataset {wildcards.dataset} --input-fasta {input.fasta} \
            --repeats {params.repeats} --warmup {params.warmup} -- \
            bash {SRC}/run_mtprompt.sh {params.repo} {input.ckpt} {input.fasta} \
                '{{out}}' {params.types}
        ) > {log} 2>&1
        """


rule timing_musitedeep:
    input:
        fasta=f"{OUT}/{{dataset}}/musitedeep/timing/batch.fasta",
        repo=f"{RES}/tools/musitedeep/repo.ok",
        patched=f"{RES}/tools/musitedeep/python3.ok",
    output:
        runs=f"{OUT}/{{dataset}}/musitedeep/timing/timing_runs.tsv",
        summary=f"{OUT}/{{dataset}}/musitedeep/timing/timing_summary.tsv",
    params:
        repo=repo_dir("musitedeep"),
        repeats=TIMING.get("repeats", 3),
        warmup=TIMING.get("warmup", 1),
    log:
        "logs/timing_musitedeep/{dataset}.log",
    threads: MSD["slurm"]["cpus"]
    resources:
        slurm_partition=MSD["slurm"]["partition"],
        nodes=MSD["slurm"].get("nodes", 1),
        gres=f"gpu:{MSD['slurm']['gpus']}",
        cpus_per_task=MSD["slurm"]["cpus"],
        mem_mb=MSD["slurm"]["mem_mb"],
        runtime=MSD["slurm"]["runtime"],
    conda:
        "../envs/musitedeep.yaml"
    shell:
        """
        (
        python {SRC}/timing_batch.py --out-dir $(dirname {output.summary}) --label musitedeep \
            --dataset {wildcards.dataset} --input-fasta {input.fasta} \
            --repeats {params.repeats} --warmup {params.warmup} -- \
            bash {SRC}/run_musitedeep.sh {params.repo} {input.fasta} '{{out}}/run' {RESIDUES}
        ) > {log} 2>&1
        """


rule timing_deepphos:
    """Times the CSV conversion with the scoring: DeepPhos cannot read a FASTA."""
    input:
        fasta=f"{OUT}/{{dataset}}/deepphos/timing/batch.fasta",
        repo=f"{RES}/tools/deepphos/repo.ok",
        patched=f"{RES}/tools/deepphos/python3.ok",
    output:
        runs=f"{OUT}/{{dataset}}/deepphos/timing/timing_runs.tsv",
        summary=f"{OUT}/{{dataset}}/deepphos/timing/timing_summary.tsv",
    params:
        repo=repo_dir("deepphos"),
        repeats=TIMING.get("repeats", 3),
        warmup=TIMING.get("warmup", 1),
    log:
        "logs/timing_deepphos/{dataset}.log",
    threads: DPH["slurm"]["cpus"]
    resources:
        slurm_partition=DPH["slurm"]["partition"],
        nodes=DPH["slurm"].get("nodes", 1),
        gres=f"gpu:{DPH['slurm']['gpus']}",
        cpus_per_task=DPH["slurm"]["cpus"],
        mem_mb=DPH["slurm"]["mem_mb"],
        runtime=DPH["slurm"]["runtime"],
    conda:
        "../envs/deepphos.yaml"
    shell:
        """
        (
        python {SRC}/timing_batch.py --out-dir $(dirname {output.summary}) --label deepphos \
            --dataset {wildcards.dataset} --input-fasta {input.fasta} \
            --repeats {params.repeats} --warmup {params.warmup} -- \
            bash {SRC}/run_deepphos.sh {params.repo} {input.fasta} '{{out}}' {RESIDUES}
        ) > {log} 2>&1
        """


rule timing_claspp:
    """Times the peptide conversion with the scoring, as the prediction rule does."""
    input:
        fasta=f"{OUT}/{{dataset}}/claspp/timing/batch.fasta",
        repo=f"{RES}/tools/claspp/repo.ok",
        checkpoint=f"{RES}/tools/claspp/checkpoint.ok",
    output:
        runs=f"{OUT}/{{dataset}}/claspp/timing/timing_runs.tsv",
        summary=f"{OUT}/{{dataset}}/claspp/timing/timing_summary.tsv",
    params:
        repo=repo_dir("claspp"),
        batch=CLP.get("batch_size", 100),
        repeats=TIMING.get("repeats", 3),
        warmup=TIMING.get("warmup", 1),
    log:
        "logs/timing_claspp/{dataset}.log",
    threads: CLP["slurm"]["cpus"]
    resources:
        slurm_partition=CLP["slurm"]["partition"],
        nodes=CLP["slurm"].get("nodes", 1),
        gres=f"gpu:{CLP['slurm']['gpus']}",
        cpus_per_task=CLP["slurm"]["cpus"],
        mem_mb=CLP["slurm"]["mem_mb"],
        runtime=CLP["slurm"]["runtime"],
    conda:
        "../envs/claspp.yaml"
    shell:
        """
        (
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        python {SRC}/timing_batch.py --out-dir $(dirname {output.summary}) --label claspp \
            --dataset {wildcards.dataset} --input-fasta {input.fasta} \
            --repeats {params.repeats} --warmup {params.warmup} -- \
            bash {SRC}/run_claspp.sh {params.repo} {input.fasta} '{{out}}' \
                {RESIDUES} {params.batch}
        ) > {log} 2>&1
        """


rule timing_summary:
    input:
        expand(f"{OUT}/{{dataset}}/{{tool}}/timing/timing_summary.tsv",
               dataset=DATASETS, tool=TOOLS),
    output:
        f"{OUT}/timing_summary.tsv",
    run:
        concat_tsv(input, output[0])


# --------------------------------------------------------------------------
# Metric 11: is the predicted site reachable on the folded protein?
# --------------------------------------------------------------------------

rule structure_rsa:
    """Downloads AlphaFold models, so it runs on the login node.

    AlphaFold DB rate-limits clients (HTTP 429), so the per-dataset jobs take
    the `alphafold` resource, which the TRUBA profile caps at 1: they run one
    after the other instead of all at once.
    """
    input:
        fasta=f"{PROC}/{{dataset}}/proteins.fasta",
        id_map=lambda w: [f"{RAW}/{w.dataset}/id_map.tsv"] if id_map_cfg(w.dataset) else [],
    output:
        rsa=f"{OUT}/{{dataset}}/structure/rsa.tsv",
        report=f"{OUT}/{{dataset}}/structure/rsa_report.json",
    params:
        cache=f"{RES}/alphafold",
        threshold=STRUCT.get("rsa_threshold", 0.25),
        max_proteins=STRUCT.get("max_proteins", 200),
        version=STRUCT.get("model_version", 4),
        id_map=lambda w, input: f"--id-map {input.id_map[0]}" if input.id_map else "",
    log:
        "logs/structure_rsa/{dataset}.log",
    resources:
        alphafold=1,
    # A CPU-time kill on the login node is retried; downloads and per-protein
    # results are cached, so each attempt continues where the last stopped.
    retries: 3
    conda:
        "../envs/structure.yaml"
    shell:
        "python {SRC}/structure_rsa.py --fasta {input.fasta} --out {output.rsa}"
        " --report {output.report} --cache-dir {params.cache} --residues {RESIDUES}"
        " --rsa-threshold {params.threshold} --max-proteins {params.max_proteins}"
        " --model-version {params.version} {params.id_map} 2> {log}"


rule structure_metrics:
    input:
        rsa=f"{OUT}/{{dataset}}/structure/rsa.tsv",
        labels=f"{PROC}/{{dataset}}/labels.tsv",
        preds=f"{OUT}/{{dataset}}/{{tool}}/predictions.tsv",
    output:
        tsv=f"{OUT}/{{dataset}}/{{tool}}/structure_metrics.tsv",
        json=f"{OUT}/{{dataset}}/{{tool}}/structure_metrics.json",
    params:
        threshold=config["evaluation"]["threshold"],
    log:
        "logs/structure_metrics/{dataset}_{tool}.log",
    conda:
        "../envs/structure.yaml"
    shell:
        "python {SRC}/structure_metrics.py --rsa {input.rsa} --labels {input.labels}"
        " --predictions {input.preds} --tool {wildcards.tool} --dataset {wildcards.dataset}"
        " --threshold {params.threshold} --out-tsv {output.tsv} --out-json {output.json}"
        " 2> {log}"


rule structure_summary:
    input:
        expand(f"{OUT}/{{dataset}}/{{tool}}/structure_metrics.tsv",
               dataset=DATASETS, tool=TOOLS),
    output:
        f"{OUT}/structure_summary.tsv",
    run:
        concat_tsv(input, output[0])


# --------------------------------------------------------------------------
# Metric 12: behaviour on malformed input
# --------------------------------------------------------------------------

rule robustness_cases:
    input:
        f"{PROC}/{DATASETS[0]}/proteins.fasta",
    output:
        cases=f"{OUT}/robustness/cases/cases.json",
    params:
        n_good=ROBUST.get("n_good", 3),
        long_length=ROBUST.get("long_length", 6000),
    log:
        "logs/robustness/cases.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/robustness_cases.py --good-fasta {input}"
        " --out-dir $(dirname {output.cases}) --n-good {params.n_good}"
        " --long-length {params.long_length} 2> {log}"


rule robustness_deepmvp:
    input:
        cases=f"{OUT}/robustness/cases/cases.json",
        repo=f"{RES}/tools/deepmvp/repo.ok",
        models=f"{RES}/models/deepmvp_phospho/models.ok",
    output:
        f"{OUT}/robustness/deepmvp/robustness.tsv",
    params:
        repo=repo_dir("deepmvp"),
        timeout=ROBUST.get("timeout", 900),
    log:
        "logs/robustness/deepmvp.log",
    threads: DMV["slurm"]["cpus"]
    resources:
        slurm_partition=DMV["slurm"]["partition"],
        nodes=DMV["slurm"].get("nodes", 1),
        gres=f"gpu:{DMV['slurm']['gpus']}",
        cpus_per_task=DMV["slurm"]["cpus"],
        mem_mb=DMV["slurm"]["mem_mb"],
        runtime=DMV["slurm"]["runtime"],
    conda:
        "../envs/deepmvp.yaml"
    shell:
        """
        (
        export LD_LIBRARY_PATH="${{CONDA_PREFIX:-}}/lib:${{LD_LIBRARY_PATH:-}}"
        export TF_FORCE_GPU_ALLOW_GROWTH=true
        python {SRC}/robustness_run.py --cases {input.cases} --tool deepmvp \
            --out-dir $(dirname {output}) --timeout {params.timeout} -- \
            python $(realpath {params.repo})/DeepMVP.py predict \
                -m $(realpath $(dirname {input.models})) -d '{{input}}' -t 2 -o '{{out}}'
        ) > {log} 2>&1
        """


rule robustness_mtprompt:
    """Calls test.py directly, so the tiers describe the tool and not our wrapper."""
    input:
        cases=f"{OUT}/robustness/cases/cases.json",
        repo=f"{RES}/tools/mtprompt/repo.ok",
        ckpt=MTP["checkpoint_path"],
        cache=f"{RES}/cache/mtprompt_weights.ok",
    output:
        f"{OUT}/robustness/mtprompt/robustness.tsv",
    params:
        repo=repo_dir("mtprompt"),
        ptm=MTP["ptm_types"][config["residues"][0]],
        timeout=ROBUST.get("timeout", 900),
        torch_home=f"{RES}/cache/torch",
        hf_home=f"{RES}/cache/huggingface",
    log:
        "logs/robustness/mtprompt.log",
    threads: MTP["slurm"]["cpus"]
    resources:
        slurm_partition=MTP["slurm"]["partition"],
        nodes=MTP["slurm"].get("nodes", 1),
        gres=f"gpu:{MTP['slurm']['gpus']}",
        cpus_per_task=MTP["slurm"]["cpus"],
        mem_mb=MTP["slurm"]["mem_mb"],
        runtime=MTP["slurm"]["runtime"],
    conda:
        "../envs/mtprompt.yaml"
    shell:
        """
        (
        export TORCH_HOME=$(realpath {params.torch_home}) HF_HOME=$(realpath {params.hf_home})
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        python $(realpath {SRC})/robustness_run.py --cases $(realpath {input.cases}) \
            --tool mtprompt --out-dir $(realpath -m $(dirname {output})) \
            --timeout {params.timeout} --workdir $(realpath {params.repo}) -- \
            python test.py --config_path config/PTM_config_prompt_tuning_test.yaml \
                --model_path $(realpath {input.ckpt}) --data_path '{{input}}' \
                --PTM_type {params.ptm} --save_path '{{out}}'
        ) > {log} 2>&1
        """


rule robustness_musitedeep:
    input:
        cases=f"{OUT}/robustness/cases/cases.json",
        repo=f"{RES}/tools/musitedeep/repo.ok",
        patched=f"{RES}/tools/musitedeep/python3.ok",
    output:
        f"{OUT}/robustness/musitedeep/robustness.tsv",
    params:
        repo=repo_dir("musitedeep"),
        timeout=ROBUST.get("timeout", 900),
    log:
        "logs/robustness/musitedeep.log",
    threads: MSD["slurm"]["cpus"]
    resources:
        slurm_partition=MSD["slurm"]["partition"],
        nodes=MSD["slurm"].get("nodes", 1),
        gres=f"gpu:{MSD['slurm']['gpus']}",
        cpus_per_task=MSD["slurm"]["cpus"],
        mem_mb=MSD["slurm"]["mem_mb"],
        runtime=MSD["slurm"]["runtime"],
    conda:
        "../envs/musitedeep.yaml"
    shell:
        """
        (
        python {SRC}/robustness_run.py --cases {input.cases} --tool musitedeep \
            --out-dir $(dirname {output}) --timeout {params.timeout} -- \
            bash $(realpath {SRC})/run_musitedeep.sh $(realpath {params.repo}) \
                '{{input}}' '{{out}}/run' {RESIDUES} '{{out}}/predictions.tsv'
        ) > {log} 2>&1
        """


rule robustness_deepphos:
    """The tier covers the CSV conversion too, since DeepPhos needs it to run."""
    input:
        cases=f"{OUT}/robustness/cases/cases.json",
        repo=f"{RES}/tools/deepphos/repo.ok",
        patched=f"{RES}/tools/deepphos/python3.ok",
    output:
        f"{OUT}/robustness/deepphos/robustness.tsv",
    params:
        repo=repo_dir("deepphos"),
        timeout=ROBUST.get("timeout", 900),
    log:
        "logs/robustness/deepphos.log",
    threads: DPH["slurm"]["cpus"]
    resources:
        slurm_partition=DPH["slurm"]["partition"],
        nodes=DPH["slurm"].get("nodes", 1),
        gres=f"gpu:{DPH['slurm']['gpus']}",
        cpus_per_task=DPH["slurm"]["cpus"],
        mem_mb=DPH["slurm"]["mem_mb"],
        runtime=DPH["slurm"]["runtime"],
    conda:
        "../envs/deepphos.yaml"
    shell:
        """
        (
        python {SRC}/robustness_run.py --cases {input.cases} --tool deepphos \
            --out-dir $(dirname {output}) --timeout {params.timeout} -- \
            bash $(realpath {SRC})/run_deepphos.sh $(realpath {params.repo}) \
                '{{input}}' '{{out}}' {RESIDUES}
        ) > {log} 2>&1
        """


rule robustness_claspp:
    """The tier covers the peptide conversion, which ClasPP needs to be scorable."""
    input:
        cases=f"{OUT}/robustness/cases/cases.json",
        repo=f"{RES}/tools/claspp/repo.ok",
        checkpoint=f"{RES}/tools/claspp/checkpoint.ok",
    output:
        f"{OUT}/robustness/claspp/robustness.tsv",
    params:
        repo=repo_dir("claspp"),
        batch=CLP.get("batch_size", 100),
        timeout=ROBUST.get("timeout", 900),
    log:
        "logs/robustness/claspp.log",
    threads: CLP["slurm"]["cpus"]
    resources:
        slurm_partition=CLP["slurm"]["partition"],
        nodes=CLP["slurm"].get("nodes", 1),
        gres=f"gpu:{CLP['slurm']['gpus']}",
        cpus_per_task=CLP["slurm"]["cpus"],
        mem_mb=CLP["slurm"]["mem_mb"],
        runtime=CLP["slurm"]["runtime"],
    conda:
        "../envs/claspp.yaml"
    shell:
        """
        (
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        python {SRC}/robustness_run.py --cases {input.cases} --tool claspp \
            --out-dir $(dirname {output}) --timeout {params.timeout} \
            --output-glob predictions.tsv -- \
            bash $(realpath {SRC})/run_claspp.sh $(realpath {params.repo}) \
                '{{input}}' '{{out}}' {RESIDUES} {params.batch} \
                '{{out}}/predictions.tsv'
        ) > {log} 2>&1
        """


rule robustness_summary:
    input:
        expand(f"{OUT}/robustness/{{tool}}/robustness.tsv", tool=TOOLS),
    output:
        f"{OUT}/robustness_summary.tsv",
    run:
        concat_tsv(input, output[0])


# --------------------------------------------------------------------------
# Statistical analysis plan: do the tools actually differ?
# --------------------------------------------------------------------------

STATS = config.get("statistics", {})


rule statistical_tests:
    input:
        labels=f"{PROC}/{{dataset}}/labels.tsv",
        preds=expand(f"{OUT}/{{{{dataset}}}}/{{tool}}/predictions.tsv", tool=TOOLS),
        per_protein=expand(f"{OUT}/{{{{dataset}}}}/{{tool}}/metrics_per_protein.tsv",
                           tool=TOOLS),
    output:
        tsv=f"{OUT}/{{dataset}}/statistics.tsv",
        json=f"{OUT}/{{dataset}}/statistics.json",
    params:
        preds=lambda w: " ".join(
            f"{tool}={OUT}/{w.dataset}/{tool}/predictions.tsv" for tool in TOOLS),
        per_protein=lambda w: " ".join(
            f"{tool}={OUT}/{w.dataset}/{tool}/metrics_per_protein.tsv" for tool in TOOLS),
        threshold=config["evaluation"]["threshold"],
        bootstrap=STATS.get("bootstrap", 2000),
        seed=STATS.get("seed", 42),
    log:
        "logs/statistical_tests/{dataset}.log",
    conda:
        "../envs/stats.yaml"
    shell:
        "python {SRC}/statistical_tests.py --labels {input.labels}"
        " --predictions {params.preds} --per-protein {params.per_protein}"
        " --dataset {wildcards.dataset} --threshold {params.threshold}"
        " --bootstrap {params.bootstrap} --seed {params.seed}"
        " --out-tsv {output.tsv} --out-json {output.json} 2> {log}"


rule statistics_summary:
    input:
        expand(f"{OUT}/{{dataset}}/statistics.tsv", dataset=DATASETS),
    output:
        f"{OUT}/statistics_summary.tsv",
    run:
        concat_tsv(input, output[0])
