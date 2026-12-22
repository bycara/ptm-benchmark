# Metrics per tool and dataset, then one summary table.


rule evaluate:
    input:
        labels=f"{PROC}/{{dataset}}/labels.tsv",
        preds=f"{OUT}/{{dataset}}/{{tool}}/predictions.tsv",
        meta=f"{OUT}/{{dataset}}/{{tool}}/profile/run.meta",
        fasta=tool_input_fasta,
    output:
        json=f"{OUT}/{{dataset}}/{{tool}}/metrics.json",
        tsv=f"{OUT}/{{dataset}}/{{tool}}/metrics.tsv",
        per_protein=f"{OUT}/{{dataset}}/{{tool}}/metrics_per_protein.tsv",
    params:
        prefix=f"{OUT}/{{dataset}}/{{tool}}/profile/run",
        threshold=config["evaluation"]["threshold"],
    # Cheap login-node step: run it as soon as its input exists, before
    # the next GPU job takes the free slot (see profiles/truba/config.yaml).
    priority: 50
    log:
        "logs/evaluate/{dataset}_{tool}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/evaluate.py --labels {input.labels} --predictions {input.preds}"
        " --tool {wildcards.tool} --dataset {wildcards.dataset}"
        " --profile-prefix {params.prefix} --threshold {params.threshold}"
        " --input-fasta {input.fasta} --out-per-protein {output.per_protein}"
        " --out-json {output.json} --out-tsv {output.tsv} 2> {log}"


rule summary:
    input:
        expand(f"{OUT}/{{dataset}}/{{tool}}/metrics.tsv", dataset=DATASETS, tool=TOOLS),
    output:
        f"{OUT}/summary.tsv",
    run:
        concat_tsv(input, output[0])


rule per_protein_summary:
    """Long table of paired samples for the Friedman / Wilcoxon tests."""
    input:
        expand(f"{OUT}/{{dataset}}/{{tool}}/metrics_per_protein.tsv",
               dataset=DATASETS, tool=TOOLS),
    output:
        f"{OUT}/metrics_per_protein.tsv",
    run:
        concat_tsv(input, output[0])
