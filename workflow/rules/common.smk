# Helper functions and shortcuts shared by the rule files.

import json
import shlex


def source_cfg(dataset):
    return config["sources"][dataset]


def source_url(dataset):
    cfg = source_cfg(dataset)
    return cfg["url"].format(**{k: v for k, v in cfg.items() if isinstance(v, str)})


def fetch_args(url, local):
    return f"--local {shlex_quote(local)}" if local else f"--url {shlex_quote(url)}"


def shlex_quote(s):
    return shlex.quote(str(s))


def id_map_cfg(dataset):
    """The UniProt mapping for a dataset whose ids are not accessions."""
    return source_cfg(dataset).get("id_map") or {}


def needs_reference(dataset):
    return source_cfg(dataset).get("sequence_source") == "reference"


def needs_id_map_for_prep(dataset):
    """True when preparation has to translate the table's ids to the reference's."""
    return bool(source_cfg(dataset).get("protein_id_map")) and bool(id_map_cfg(dataset))


TOOL_CFG = config["tools"]
MTP = TOOL_CFG["mtprompt"]
DMV = TOOL_CFG["deepmvp"]
MSD = TOOL_CFG["musitedeep"]
DPH = TOOL_CFG["deepphos"]
CLP = TOOL_CFG["claspp"]


def repo_dir(tool):
    return f"{RES}/tools/{tool}/repo"


def concat_tsv(paths, out_path):
    """Concatenate TSV files that share a header."""
    with open(out_path, "w") as out:
        for i, f in enumerate(paths):
            with open(f) as fh:
                lines = fh.readlines()
            out.writelines(lines if i == 0 else lines[1:])


def tool_input_fasta(wildcards):
    """The FASTA each tool actually reads: MTPrompt-PTM gets the windowed one.

    MusiteDeep reads the prepared FASTA as it is, while DeepPhos reads a CSV
    and ClasPP a peptide list built from it, so all three count the same
    proteins.
    """
    if wildcards.tool == "mtprompt":
        return f"{OUT}/{wildcards.dataset}/mtprompt/input/chunks.fasta"
    return f"{PROC}/{wildcards.dataset}/proteins.fasta"
