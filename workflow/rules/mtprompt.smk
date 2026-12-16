# MTPrompt-PTM site prediction (one GPU job per dataset, S, T and Y in turn).

MTP_TYPES = [MTP["ptm_types"][r] for r in config["residues"]]


rule mtprompt_full_precision:
    """Stop test.py rounding its scores to 3 decimals (see patch_mtprompt.py)."""
    input:
        repo=f"{RES}/tools/mtprompt/repo.ok",
    output:
        f"{RES}/tools/mtprompt/full_precision.ok",
    params:
        repo=repo_dir("mtprompt"),
    log:
        "logs/setup/mtprompt_full_precision.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/patch_mtprompt.py --repo {params.repo} --out {output} 2> {log}"


rule mtprompt_split:
    input:
        f"{PROC}/{{dataset}}/proteins.fasta",
    output:
        fasta=f"{OUT}/{{dataset}}/mtprompt/input/chunks.fasta",
        map=f"{OUT}/{{dataset}}/mtprompt/input/chunks.tsv",
    params:
        length=MTP["chunk_length"],
        overlap=MTP["chunk_overlap"],
    # Cheap login-node step: run it as soon as its input exists, before
    # the next GPU job takes the free slot (see profiles/truba/config.yaml).
    priority: 50
    log:
        "logs/mtprompt_split/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/mtprompt_chunks.py split --fasta {input} --out-fasta {output.fasta}"
        " --out-map {output.map} --length {params.length} --overlap {params.overlap} 2> {log}"


rule mtprompt_predict:
    input:
        fasta=f"{OUT}/{{dataset}}/mtprompt/input/chunks.fasta",
        repo=f"{RES}/tools/mtprompt/repo.ok",
        ckpt=MTP["checkpoint_path"],
        cache=f"{RES}/cache/mtprompt_weights.ok",
        patched=f"{RES}/tools/mtprompt/full_precision.ok",
    output:
        expand(f"{OUT}/{{{{dataset}}}}/mtprompt/raw/{{ptm}}_test_output.csv", ptm=MTP_TYPES),
        meta=f"{OUT}/{{dataset}}/mtprompt/profile/run.meta",
    params:
        repo=repo_dir("mtprompt"),
        prefix=f"{OUT}/{{dataset}}/mtprompt/profile/run",
        types=" ".join(MTP_TYPES),
        torch_home=f"{RES}/cache/torch",
        hf_home=f"{RES}/cache/huggingface",
    benchmark:
        f"{OUT}/{{dataset}}/mtprompt/benchmark.tsv"
    log:
        "logs/mtprompt_predict/{dataset}.log",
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
        python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
        bash {SRC}/profile_run.sh {params.prefix} \
            bash {SRC}/run_mtprompt.sh {params.repo} {input.ckpt} {input.fasta} \
                $(dirname {output[0]}) {params.types}
        ) > {log} 2>&1
        """


rule mtprompt_merge:
    input:
        csv=expand(f"{OUT}/{{{{dataset}}}}/mtprompt/raw/{{ptm}}_test_output.csv", ptm=MTP_TYPES),
        map=f"{OUT}/{{dataset}}/mtprompt/input/chunks.tsv",
        fasta=f"{PROC}/{{dataset}}/proteins.fasta",
    output:
        f"{OUT}/{{dataset}}/mtprompt/predictions.tsv",
    # Cheap login-node step: run it as soon as its input exists, before
    # the next GPU job takes the free slot (see profiles/truba/config.yaml).
    priority: 50
    log:
        "logs/mtprompt_merge/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/mtprompt_chunks.py merge --map {input.map} --fasta {input.fasta}"
        " --out {output} {input.csv} 2> {log}"
