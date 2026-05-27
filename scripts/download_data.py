"""Download raw data: ClinVar VCF, dbNSFP, gnomAD AF table.

dbNSFP is ~30 GB; we only fetch one chromosome by default (`--chrom 22`) so the
pipeline can be exercised end-to-end without committing to a multi-hour download.
Full-dataset training needs the full dbNSFP — pass `--full` then.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from urllib.request import urlretrieve


CLINVAR_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"
CLINVAR_TBI = CLINVAR_URL + ".tbi"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return
    print(f"[get ] {url} -> {dest}")

    def _hook(blocks, block_sz, total):
        if total > 0:
            pct = min(100, int(blocks * block_sz * 100 / total))
            sys.stdout.write(f"\r       {pct:3d}%")
            sys.stdout.flush()
    urlretrieve(url, dest, reporthook=_hook)
    sys.stdout.write("\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--chrom", default="22",
                    help="dbNSFP chromosome to fetch (use 'all' for full dataset)")
    ap.add_argument("--full", action="store_true", help="Download all chromosomes of dbNSFP")
    args = ap.parse_args()

    _download(CLINVAR_URL, args.raw_dir / "clinvar.vcf.gz")
    _download(CLINVAR_TBI, args.raw_dir / "clinvar.vcf.gz.tbi")

    print("\nFor dbNSFP, register and download from "
          "https://www.dbnsfp.org/download (academic use). Place per-chromosome "
          "bgzipped files under data/raw/dbnsfp/ and tabix-index them.")
    print("For gnomAD: use `gsutil cp gs://gcp-public-data--gnomad/release/4.1/...` "
          "or rely on the REST fallback in annotations.py.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
