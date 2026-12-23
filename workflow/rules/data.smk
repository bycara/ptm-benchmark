# Download the three phosphosite databases and turn each into
# proteins.fasta + sites.tsv + labels.tsv.


rule download_source:
    output:
        f"{RAW}/{{dataset}}/source.download",
    params:
        src=lambda w: fetch_args(source_url(w.dataset), source_cfg(w.dataset).get("local_path")),
    log:
        "logs/download_source/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/fetch.py {params.src} --out {output} 2> {log}"


rule download_reference:
    output:
        f"{RAW}/{{dataset}}/reference.fasta.gz",
    params:
        src=lambda w: fetch_args(source_cfg(w.dataset)["reference_fasta"]["url"],
                                 source_cfg(w.dataset)["reference_fasta"].get("local_path")),
    log:
        "logs/download_reference/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/fetch.py {params.src} --out {output} 2> {log}"


rule download_id_map:
    """Protein id -> UniProt accession, for the solvent-accessibility metric."""
    output:
        f"{RAW}/{{dataset}}/id_map.tsv",
    params:
        src=lambda w: fetch_args(id_map_cfg(w.dataset).get("url"),
                                 id_map_cfg(w.dataset).get("local_path")),
        id_col=lambda w: (f"--id-column {shlex_quote(id_map_cfg(w.dataset)['id_column'])}"
                          if id_map_cfg(w.dataset).get("id_column") else ""),
        acc_col=lambda w: (
            f"--accession-column {shlex_quote(id_map_cfg(w.dataset)['accession_column'])}"
            if id_map_cfg(w.dataset).get("accession_column") else ""),
    log:
        "logs/download_id_map/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/fetch_id_map.py {params.src} --out {output}"
        " {params.id_col} {params.acc_col} 2> {log}"


rule prepare_dataset:
    """Runs locally because proteins without a sequence are fetched from UniProt."""
    input:
        raw=f"{RAW}/{{dataset}}/source.download",
        ref=lambda w: [f"{RAW}/{w.dataset}/reference.fasta.gz"] if needs_reference(w.dataset) else [],
        idmap=lambda w: [f"{RAW}/{w.dataset}/id_map.tsv"] if needs_id_map_for_prep(w.dataset) else [],
    output:
        fasta=f"{PROC}/{{dataset}}/proteins.fasta",
        sites=f"{PROC}/{{dataset}}/sites.tsv",
        labels=f"{PROC}/{{dataset}}/labels.tsv",
        report=f"{PROC}/{{dataset}}/prep_report.json",
    params:
        columns=lambda w: shlex_quote(json.dumps(source_cfg(w.dataset).get("columns") or {})),
        seq_source=lambda w: source_cfg(w.dataset).get("sequence_source", "auto"),
        site_mode=lambda w: source_cfg(w.dataset).get("site_mode", "auto"),
        ref=lambda w, input: f"--reference-fasta {input.ref[0]}" if input.ref else "",
        priority=lambda w: source_cfg(w.dataset).get("sequence_priority", "download"),
        idmap=lambda w, input: f"--protein-id-map {input.idmap[0]}" if input.idmap else "",
        max_prot=(f"--max-proteins {config['sampling']['max_proteins']}"
                  if config["sampling"].get("max_proteins") else ""),
        max_len=(f"--max-length {config['sampling']['max_length']}"
                 if config["sampling"].get("max_length") else ""),
        seed=config["sampling"]["seed"],
        up_cache=lambda w: f"{RAW}/{w.dataset}/uniprot_cache.fasta",
        up_batch=config["uniprot"]["batch_size"],
        up_retries=config["uniprot"]["retries"],
    log:
        "logs/prepare_dataset/{dataset}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/prepare_dataset.py"
        " --dataset {wildcards.dataset} --raw {input.raw}"
        " --out-dir $(dirname {output.fasta})"
        " --columns {params.columns}"
        " --sequence-source {params.seq_source} {params.ref}"
        " --sequence-priority {params.priority} {params.idmap}"
        " --site-mode {params.site_mode}"
        " --uniprot-cache {params.up_cache}"
        " --uniprot-batch-size {params.up_batch} --uniprot-retries {params.up_retries}"
        " --residues {RESIDUES} {params.max_prot} {params.max_len} --seed {params.seed}"
        " 2> {log}"
