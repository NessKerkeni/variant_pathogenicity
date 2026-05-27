# variant_pathogenicity

Research prototype: multi-modal deep learning for germline variant pathogenicity prediction (SNVs + small indels).

## Architecture

- **Sequence branch:** ESM-2 embeddings of a protein window around the variant (reference vs alternate). Handles missense, in-frame indels, frameshift, stop-gain via a unified protein-window representation.
- **Annotation branch:** MLP over tabular features — conservation (phyloP, phastCons, GERP), allele frequency (gnomAD), consequence type (one-hot), splice scores (SpliceAI / MaxEntScan), CADD components.
- **Fusion:** cross-attention between sequence and annotation embeddings, then classifier head.
- **Loss:** focal BCE with class weights (ClinVar is imbalanced).
- **Splits:** gene-aware — every gene appears in only one of {train, val, test} to prevent leakage.

## Labels

ClinVar germline SNVs + small indels.
- Positive: `Pathogenic`, `Likely_pathogenic`
- Negative: `Benign`, `Likely_benign`
- Filtered: ≥1 review star, drop `Uncertain_significance` and `Conflicting_*`.

## Quickstart

```bash
pip install -e .
python scripts/download_data.py           # ClinVar VCF + dbNSFP subset + gnomAD AF
python scripts/build_dataset.py           # parse, annotate, cache ESM-2 embeddings
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --checkpoint artifacts/best.pt
```

A `--smoke` flag on `build_dataset.py` and `train.py` runs an end-to-end pipeline on a 200-variant subset to verify the wiring.

## Status

Design-first scaffold. Data downloads are real (ClinVar, dbNSFP, gnomAD, UniProt). VEP annotation for indels is invoked via a wrapper script and assumes a local VEP install or Ensembl REST fallback.
