# MusiteDeep general phosphorylation prediction (one GPU job per dataset).
#
# The repository's main folder is the Keras 1.1 / Theano version; this uses the
# MusiteDeep_Keras2.0 folder, which runs on TensorFlow. Its prediction code is
# Python 2, so a patch rule fixes the three Python 3 problems on that path.

MSD_GROUPS = (["SorT"] if set("ST") & set(config["residues"]) else []) + \
             (["Y"] if "Y" in config["residues"] else [])
MSD_RAW = [f"{OUT}/{{dataset}}/musitedeep/raw/run_general_phosphorylation_{g}.txt"
           for g in MSD_GROUPS]


rule musitedeep_patch:
    input:
        repo=f"{RES}/tools/musitedeep/repo.ok",
    output:
        f"{RES}/tools/musitedeep/python3.ok",
    params:
        repo=repo_dir("musitedeep"),
    log:
        "logs/setup/musitedeep_patch.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/patch_musitedeep.py --repo {params.repo} --out {output} 2> {log}"


rule musitedeep_predict:
    input:
        fasta=f"{PROC}/{{dataset}}/proteins.fasta",
        repo=f"{RES}/tools/musitedeep/repo.ok",
        patched=f"{RES}/tools/musitedeep/python3.ok",
    output:
        raw=MSD_RAW,
        meta=f"{OUT}/{{dataset}}/musitedeep/profile/run.meta",
    params:
        repo=repo_dir("musitedeep"),
        prefix=f"{OUT}/{{dataset}}/musitedeep/profile/run",
        out_prefix=f"{OUT}/{{dataset}}/musitedeep/raw/run",
    benchmark:
        f"{OUT}/{{dataset}}/musitedeep/benchmark.tsv"
    log:
        "logs/musitedeep_predict/{dataset}.log",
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
        python -c "import tensorflow as tf; print('GPU:', tf.test.is_gpu_available())"
        bash {SRC}/profile_run.sh {params.prefix} \
            bash {SRC}/run_musitedeep.sh {params.repo} {input.fasta} \
                {params.out_prefix} {RESIDUES}
        ) > {log} 2>&1
        """


rule musitedeep_normalize:
    input:
        MSD_RAW,
    output:
        f"{OUT}/{{dataset}}/musitedeep/predictions.tsv",
    # Cheap login-node step: run it as soon as its input exists, before
    # the next GPU job takes the free slot (see profiles/truba/config.yaml).
    priority: 50
    log:
        "logs/musitedeep_normalize/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/normalize_musitedeep.py {input} --out {output}"
        " --residues {RESIDUES} 2> {log}"
