"""Construct OOD holdout splits for the generalization floor (EVALUATION_PROTOCOL.md §B).

Two axes are derivable from prepared-image basenames alone
(``<site>_<YYYY-MM-DDTHH_MM_SS.sssZ>_<idx>.tif``):

  - **seasonal** — partition by acquisition month (e.g. hold out autumn/winter).
  - **geographic** — hold out whole sites; each site id (the basename prefix) is a
    fixed ground location, so unseen sites approximate unseen geographic regions.

The third axis (**plume-type**) needs an external source-category mapping (EPRTR)
not present in the dataset and is therefore not built here — see EVALUATION_PROTOCOL.md.

All functions are pure and seeded; the CLI (``scripts/build_splits.py``) globs a
prepared data tree and writes ``data/splits/{seasonal,geographic}.json``.
"""

from __future__ import annotations

import datetime
import json
import random
import re
from collections.abc import Iterable
from pathlib import Path

# Matches the acquisition date embedded after the site id, e.g. "_2019-01-21T".
_DATE_RE = re.compile(r"_(\d{4})-(\d{2})-(\d{2})T")


def site_id(basename: str) -> str:
    """Return the site id (prefix before the first '_' of the basename)."""
    return Path(basename).name.split("_", 1)[0]


def acquisition_date(basename: str) -> datetime.date | None:
    """Parse the acquisition date from a prepared-image basename, or None if absent."""
    match = _DATE_RE.search(Path(basename).name)
    if match is None:
        return None
    year, month, day = (int(g) for g in match.groups())
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def seasonal_split(basenames: Iterable[str], holdout_months: Iterable[int]) -> dict[str, list[str]]:
    """Split by acquisition month into train / holdout / undated buckets."""
    holdout = set(holdout_months)
    train: list[str] = []
    held: list[str] = []
    undated: list[str] = []
    for name in basenames:
        acq = acquisition_date(name)
        if acq is None:
            undated.append(name)
        elif acq.month in holdout:
            held.append(name)
        else:
            train.append(name)
    return {"train": sorted(train), "holdout": sorted(held), "undated": sorted(undated)}


def choose_holdout_sites(
    basenames: Iterable[str], fraction: float = 0.2, seed: int = 42
) -> set[str]:
    """Pick a seeded ~``fraction`` of distinct site ids to hold out."""
    sites = sorted({site_id(b) for b in basenames})
    if not sites:
        return set()
    k = max(1, round(len(sites) * fraction))
    return set(random.Random(seed).sample(sites, k))


def geographic_split(
    basenames: Iterable[str], fraction: float = 0.2, seed: int = 42
) -> dict[str, list[str]]:
    """Hold out whole sites (locations) so no site appears in both train and holdout."""
    names = list(basenames)
    holdout_sites = choose_holdout_sites(names, fraction=fraction, seed=seed)
    train = [b for b in names if site_id(b) not in holdout_sites]
    held = [b for b in names if site_id(b) in holdout_sites]
    return {"train": sorted(train), "holdout": sorted(held)}


def write_split(path: str | Path, split: dict[str, list[str]]) -> None:
    """Write a split dict to JSON (creating parent dirs)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=2, sort_keys=True), encoding="utf-8")
