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


def needs_reference(dataset):
    return source_cfg(dataset).get("sequence_source") == "reference"


TOOL_CFG = config["tools"]
MTP = TOOL_CFG["mtprompt"]
DMV = TOOL_CFG["deepmvp"]


def repo_dir(tool):
    return f"{RES}/tools/{tool}/repo"
