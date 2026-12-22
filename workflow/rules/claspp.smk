# ClasPP general PTM prediction, phosphorylation columns only (one GPU job per
# dataset).
#
# ClasPP is an ESM-2 150M multi-label model: one forward pass scores 12 PTM
# types for a 21 residue peptide. Its FASTA mode (-S 1) scrapes a peptide for
# every residue, de-duplicates them and reports scores per peptide, with no
# protein or position, so the benchmark builds the 21mers itself and feeds the
# peptide mode (-S 0), which keeps the input order. See src/claspp_input.py.
#
# The weights are not in the GitHub repository: they live in the Hugging Face
# copy, and claspp_forward.py loads them from "finalCheckpoint_25_05_11/",
# relative to its working directory, so the checkpoint is linked into the
# checkout and the tool runs from there.


rule claspp_checkpoint:
    """Downloads the checkpoint and links it where claspp_forward.py expects it."""
    input:
        repo=f"{RES}/tools/claspp/repo.ok",
    output:
        f"{RES}/tools/claspp/checkpoint.ok",
    params:
        hf_repo=CLP["checkpoint_hf_repo"],
        revision=CLP.get("checkpoint_revision", "main"),
        name=CLP["checkpoint_name"],
        out_dir=CLP["checkpoint_dir"],
        local=f"--local-path {CLP['checkpoint_local_path']}"
              if CLP.get("checkpoint_local_path") else "",
        repo=repo_dir("claspp"),
    log:
        "logs/setup/claspp_checkpoint.log",
    # The download is about 5.4 GB and runs on the login node, where TRUBA caps
    # the CPU time of a process; every attempt continues where the last one
    # stopped, because huggingface_hub keeps what it already has.
    retries: 3
    conda:
        "../envs/hfhub.yaml"
    shell:
        """
        (
        # Keep the Hugging Face cache next to the workflow: the home quota is
        # small, and older huggingface_hub versions put the blobs in $HOME.
        export HF_HOME=$(realpath -m {RES}/cache/huggingface)
        python {SRC}/setup_claspp_checkpoint.py --hf-repo {params.hf_repo} \
            --revision {params.revision} --name {params.name} \
            --out-dir {params.out_dir} {params.local}
        link="{params.repo}/{params.name}"
        if [ -d "$link" ] && [ ! -L "$link" ]; then
            echo "$link is a real folder, leaving it as it is" >&2
        else
            ln -sfn "$(realpath {params.out_dir}/{params.name})" "$link"
        fi
        echo "{params.hf_repo}@{params.revision}:{params.name}" > {output}
        ) > {log} 2>&1
        """


rule claspp_predict:
    input:
        fasta=f"{PROC}/{{dataset}}/proteins.fasta",
        repo=f"{RES}/tools/claspp/repo.ok",
        checkpoint=f"{RES}/tools/claspp/checkpoint.ok",
    output:
        scores=f"{OUT}/{{dataset}}/claspp/raw/scores.csv",
        sites=f"{OUT}/{{dataset}}/claspp/raw/sites.tsv",
        meta=f"{OUT}/{{dataset}}/claspp/profile/run.meta",
    params:
        repo=repo_dir("claspp"),
        prefix=f"{OUT}/{{dataset}}/claspp/profile/run",
        batch=CLP.get("batch_size", 100),
    benchmark:
        f"{OUT}/{{dataset}}/claspp/benchmark.tsv"
    log:
        "logs/claspp_predict/{dataset}.log",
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
        python -c "import torch; print('GPU:', torch.cuda.is_available())"
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        bash {SRC}/profile_run.sh {params.prefix} \
            bash {SRC}/run_claspp.sh {params.repo} {input.fasta} \
                $(dirname {output.scores}) {RESIDUES} {params.batch}
        ) > {log} 2>&1
        """


rule claspp_normalize:
    input:
        scores=f"{OUT}/{{dataset}}/claspp/raw/scores.csv",
        sites=f"{OUT}/{{dataset}}/claspp/raw/sites.tsv",
    output:
        f"{OUT}/{{dataset}}/claspp/predictions.tsv",
    # Cheap login-node step: run it as soon as its input exists, before
    # the next GPU job takes the free slot (see profiles/truba/config.yaml).
    priority: 50
    log:
        "logs/claspp_normalize/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/normalize_claspp.py --input {input.scores} --sites {input.sites}"
        " --out {output} --residues {RESIDUES} 2> {log}"
