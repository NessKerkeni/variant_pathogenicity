"""UniProt protein sequence fetching with on-disk cache."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests


def _empty_cache() -> pd.DataFrame:
    return pd.DataFrame(columns=["uniprot_id", "sequence", "length"])


class ProteinSequenceStore:
    """Parquet-backed cache for UniProt sequences. Lazily fetches missing entries."""

    def __init__(self, cache_path: Path):
        self.cache_path = Path(cache_path)
        if self.cache_path.exists():
            self.df = pd.read_parquet(self.cache_path)
        else:
            self.df = _empty_cache()
        self._index = {r.uniprot_id: r.sequence for r in self.df.itertuples(index=False)}

    def __contains__(self, uniprot_id: str) -> bool:
        return uniprot_id in self._index

    def get(self, uniprot_id: str) -> Optional[str]:
        return self._index.get(uniprot_id)

    def fetch_missing(self, uniprot_ids: Iterable[str], session: Optional[requests.Session] = None,
                      timeout: float = 10.0) -> None:
        session = session or requests.Session()
        needed = sorted({u for u in uniprot_ids if u and u not in self._index})
        if not needed:
            return
        new_rows: list[dict] = []
        for uid in needed:
            seq = _fetch_uniprot_sequence(uid, session=session, timeout=timeout)
            if seq is None:
                continue
            new_rows.append({"uniprot_id": uid, "sequence": seq, "length": len(seq)})
            self._index[uid] = seq
        if new_rows:
            self.df = pd.concat([self.df, pd.DataFrame(new_rows)], ignore_index=True)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.df.to_parquet(self.cache_path, index=False)


def _fetch_uniprot_sequence(uniprot_id: str, session: requests.Session,
                            timeout: float) -> Optional[str]:
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    try:
        r = session.get(url, timeout=timeout)
        if r.status_code != 200:
            return None
        lines = r.text.strip().splitlines()
        return "".join(lines[1:]) if lines else None
    except requests.RequestException:
        return None
