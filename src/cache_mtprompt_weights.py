#!/usr/bin/env python3
"""Download the ESM-2 weights and tokenizer MTPrompt-PTM loads at start-up.

Compute nodes usually have no internet, so this runs on the login node and
fills TORCH_HOME and HF_HOME. The prediction job then runs offline.
"""

import os
import sys

import torch
from transformers import AutoTokenizer

MODEL = "esm2_t33_650M_UR50D"
URLS = [
    f"https://dl.fbaipublicfiles.com/fair-esm/models/{MODEL}.pt",
    f"https://dl.fbaipublicfiles.com/fair-esm/regression/{MODEL}-contact-regression.pt",
]


def main() -> None:
    for var in ("TORCH_HOME", "HF_HOME"):
        if not os.environ.get(var):
            sys.exit(f"{var} must be set")
    for url in URLS:
        print(f"caching {url}", file=sys.stderr)
        torch.hub.load_state_dict_from_url(url, progress=False, map_location="cpu")
    AutoTokenizer.from_pretrained(f"facebook/{MODEL}")
    print("ESM-2 weights and tokenizer cached", file=sys.stderr)


if __name__ == "__main__":
    main()
