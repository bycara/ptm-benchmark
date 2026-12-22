# DeepMVP site prediction (one GPU job per dataset).


rule deepmvp_predict:
    input:
        fasta=f"{PROC}/{{dataset}}/proteins.fasta",
        repo=f"{RES}/tools/deepmvp/repo.ok",
        models=f"{RES}/models/deepmvp_phospho/models.ok",
    output:
        f"{OUT}/{{dataset}}/deepmvp/raw/site_prediction.tsv",
        meta=f"{OUT}/{{dataset}}/deepmvp/profile/run.meta",
    params:
        repo=repo_dir("deepmvp"),
        prefix=f"{OUT}/{{dataset}}/deepmvp/profile/run",
    benchmark:
        f"{OUT}/{{dataset}}/deepmvp/benchmark.tsv"
    log:
        "logs/deepmvp_predict/{dataset}.log",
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
        # Allocate GPU memory as needed, so the peak VRAM figure is real use
        # rather than TensorFlow reserving the whole card.
        export TF_FORCE_GPU_ALLOW_GROWTH=true
        python -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"
        bash {SRC}/profile_run.sh {params.prefix} \
            python {params.repo}/DeepMVP.py predict \
                -m $(dirname {input.models}) -d {input.fasta} -t 2 -o $(dirname {output[0]})
        ) > {log} 2>&1
        """


rule deepmvp_normalize:
    input:
        f"{OUT}/{{dataset}}/deepmvp/raw/site_prediction.tsv",
    output:
        f"{OUT}/{{dataset}}/deepmvp/predictions.tsv",
    # Cheap login-node step: run it as soon as its input exists, before
    # the next GPU job takes the free slot (see profiles/truba/config.yaml).
    priority: 50
    log:
        "logs/deepmvp_normalize/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/normalize_deepmvp.py --input {input} --out {output} --residues {RESIDUES} 2> {log}"
