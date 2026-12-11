# Metrics per tool and dataset, then one summary table.


rule evaluate:
    input:
        labels=f"{PROC}/{{dataset}}/labels.tsv",
        preds=f"{OUT}/{{dataset}}/{{tool}}/predictions.tsv",
        meta=f"{OUT}/{{dataset}}/{{tool}}/profile/run.meta",
    output:
        json=f"{OUT}/{{dataset}}/{{tool}}/metrics.json",
        tsv=f"{OUT}/{{dataset}}/{{tool}}/metrics.tsv",
    params:
        prefix=f"{OUT}/{{dataset}}/{{tool}}/profile/run",
        threshold=config["evaluation"]["threshold"],
    log:
        "logs/evaluate/{dataset}_{tool}.log",
    conda:
        "../envs/prep.yaml"
    shell:
        "python {SRC}/evaluate.py --labels {input.labels} --predictions {input.preds}"
        " --tool {wildcards.tool} --dataset {wildcards.dataset}"
        " --profile-prefix {params.prefix} --threshold {params.threshold}"
        " --out-json {output.json} --out-tsv {output.tsv} 2> {log}"


rule summary:
    input:
        expand(f"{OUT}/{{dataset}}/{{tool}}/metrics.tsv", dataset=DATASETS, tool=TOOLS),
    output:
        f"{OUT}/summary.tsv",
    run:
        with open(output[0], "w") as out:
            for i, f in enumerate(input):
                with open(f) as fh:
                    lines = fh.readlines()
                out.writelines(lines if i == 0 else lines[1:])
