"""Build a knowledge pack from a Wikipedia XML dump (any language edition, any size).

    uv run python scripts/build_wiki_pack.py data_raw/simplewiki-20261202-pages-articles-multistream.xml.bz2 \
        --id simplewiki --name "Simple English Wikipedia"

The same can be done in the app: drop the .xml.bz2 file onto the page.
"""
import argparse
import datetime
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.wikidump import build_from_dump, guess_site  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--wiki", default=None, help="site for article links; guessed from the file name")
    ap.add_argument("--description", default="")
    ap.add_argument("--out", default="packs")
    ap.add_argument("--limit", type=int, default=0, help="stop after N articles (for quick tests)")
    args = ap.parse_args()
    site = args.wiki or guess_site(args.dump)
    t0 = time.time()
    docs, chunks = build_from_dump(
        args.dump, os.path.join(args.out, args.id), site=site, limit=args.limit,
        meta={"id": args.id, "name": args.name, "description": args.description or f"Articles from {site}",
              "created": datetime.date.today().isoformat()},
        progress=lambda f, msg: print(f"  {f:.0%} {msg}", flush=True))
    print(f"done: {docs:,} articles, {chunks:,} chunks, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
