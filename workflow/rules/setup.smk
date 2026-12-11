# Fetch the tools and their model files. All of these run on the login node,
# because TRUBA compute nodes are not expected to reach the internet.


rule clone_tool:
    output:
        f"{RES}/tools/{{tool}}/repo.ok",
    params:
        url=lambda w: TOOL_CFG[w.tool]["repo"],
        commit=lambda w: TOOL_CFG[w.tool]["commit"],
        dest=lambda w: repo_dir(w.tool),
    log:
        "logs/clone_tool/{tool}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        """
        (
        if [ ! -d {params.dest}/.git ]; then
            git clone {params.url} {params.dest}
        fi
        git -C {params.dest} fetch --quiet origin {params.commit} || true
        git -C {params.dest} checkout --quiet {params.commit}
        test "$(git -C {params.dest} rev-parse HEAD)" = "{params.commit}"
        echo "{params.commit}" > {output}
        ) > {log} 2>&1
        """


rule deepmvp_models:
    output:
        f"{RES}/models/deepmvp_phospho/models.ok",
    params:
        models_dir=DMV["models_dir"],
        url=f"--models-url {DMV['models_url']}" if DMV.get("models_url") else "",
        names=" ".join(DMV["ptm_models"]),
    log:
        "logs/setup/deepmvp_models.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/setup_deepmvp_models.py --models-dir {params.models_dir} {params.url}"
        " --ptm-models {params.names} --out-dir $(dirname {output}) 2> {log}"


rule mtprompt_checkpoint:
    output:
        MTP["checkpoint_path"],
    params:
        gid=MTP["checkpoint_gdrive_id"],
    log:
        "logs/setup/mtprompt_checkpoint.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "gdown \"https://drive.google.com/uc?id={params.gid}\" -O {output} > {log} 2>&1"


rule mtprompt_cache_weights:
    """ESM-2 650M weights and tokenizer, cached so the GPU job can run offline."""
    output:
        f"{RES}/cache/mtprompt_weights.ok",
    params:
        torch_home=f"{RES}/cache/torch",
        hf_home=f"{RES}/cache/huggingface",
    log:
        "logs/setup/mtprompt_cache_weights.log",
    conda:
        "../envs/mtprompt.yaml"
    shell:
        """
        export TORCH_HOME=$(realpath -m {params.torch_home}) HF_HOME=$(realpath -m {params.hf_home})
        python {SRC}/cache_mtprompt_weights.py 2> {log}
        touch {output}
        """
