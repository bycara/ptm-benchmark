# DeepPhos general phosphorylation prediction (one GPU job per dataset).
#
# DeepPhos has no command-line interface: predict.py hard-codes its parameters
# in main() and reads a CSV of (protein, position, sequence) rows. The rules
# below build that CSV from the prepared FASTA, score it with the repository's
# own encoding and general models, and are timed together, because the
# conversion is part of what it takes to run the tool. Its prediction code is
# Python 2, so a patch rule fixes the two Python 3 problems on that path.


rule deepphos_patch:
    input:
        repo=f"{RES}/tools/deepphos/repo.ok",
    output:
        f"{RES}/tools/deepphos/python3.ok",
    params:
        repo=repo_dir("deepphos"),
    log:
        "logs/setup/deepphos_patch.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/patch_deepphos.py --repo {params.repo} --out {output} 2> {log}"


rule deepphos_predict:
    input:
        fasta=f"{PROC}/{{dataset}}/proteins.fasta",
        repo=f"{RES}/tools/deepphos/repo.ok",
        patched=f"{RES}/tools/deepphos/python3.ok",
    output:
        scores=f"{OUT}/{{dataset}}/deepphos/raw/scores.tsv",
        sites=f"{OUT}/{{dataset}}/deepphos/raw/sites.csv",
        meta=f"{OUT}/{{dataset}}/deepphos/profile/run.meta",
    params:
        repo=repo_dir("deepphos"),
        prefix=f"{OUT}/{{dataset}}/deepphos/profile/run",
    benchmark:
        f"{OUT}/{{dataset}}/deepphos/benchmark.tsv"
    log:
        "logs/deepphos_predict/{dataset}.log",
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
        python -c "import tensorflow as tf; print('GPU:', tf.test.is_gpu_available())"
        bash {SRC}/profile_run.sh {params.prefix} \
            bash {SRC}/run_deepphos.sh {params.repo} {input.fasta} \
                $(dirname {output.scores}) {RESIDUES}
        ) > {log} 2>&1
        """


rule deepphos_normalize:
    input:
        f"{OUT}/{{dataset}}/deepphos/raw/scores.tsv",
    output:
        f"{OUT}/{{dataset}}/deepphos/predictions.tsv",
    # Cheap login-node step: run it as soon as its input exists, before
    # the next GPU job takes the free slot (see profiles/truba/config.yaml).
    priority: 50
    log:
        "logs/deepphos_normalize/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/normalize_deepphos.py --input {input} --out {output}"
        " --residues {RESIDUES} 2> {log}"
