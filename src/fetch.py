#!/usr/bin/env python3
"""Download a URL (or copy a local file) to a path, atomically and with retries."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path


def quote_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(parts._replace(path=urllib.parse.quote(urllib.parse.unquote(parts.path))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url")
    ap.add_argument("--local", help="copy this file instead of downloading")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--retries", type=int, default=4)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".part")
    if args.local:
        src = Path(args.local).expanduser()
        if not src.is_file():
            sys.exit(f"local file not found: {src}")
        shutil.copyfile(src, tmp)
    else:
        if not args.url:
            sys.exit("give --url or --local")
        url = quote_url(args.url)
        for attempt in range(args.retries + 1):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "ptm-benchmark/1.0"})
                with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
                    shutil.copyfileobj(resp, out, length=1 << 20)
                break
            except Exception as exc:
                if attempt == args.retries:
                    sys.exit(f"download failed: {url}: {exc}")
                wait = 5 * 2 ** attempt
                print(f"download failed ({exc}); retry in {wait}s", file=sys.stderr)
                time.sleep(wait)
    if tmp.stat().st_size == 0:
        tmp.unlink()
        sys.exit("downloaded file is empty")
    tmp.replace(args.out)
    print(f"{args.out}: {args.out.stat().st_size} bytes", file=sys.stderr)


if __name__ == "__main__":
    main()
