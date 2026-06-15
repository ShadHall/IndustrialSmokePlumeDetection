"""Tests for OOD holdout-split construction (seasonal + geographic-by-site)."""

from __future__ import annotations

import datetime

from smoke_detection.evaluation.ood_splits import (
    acquisition_date,
    choose_holdout_sites,
    geographic_split,
    seasonal_split,
    site_id,
)

# Real Zenodo prepared-image basenames: <site>_<YYYY-MM-DDTHH_MM_SS.sssZ>_<idx>.tif
_JAN = "10003_2019-01-21T10_56_41.330Z_0.tif"
_FEB = "10003_2019-02-20T10_56_40.788Z_1.tif"
_JUL = "20500_2019-07-04T11_20_28.079Z_3.tif"


def test_site_id() -> None:
    assert site_id(_JAN) == "10003"
    assert site_id("data/x/20500_2019-07-04T11_20_28.079Z_3.tif") == "20500"


def test_acquisition_date_real_format() -> None:
    assert acquisition_date(_JAN) == datetime.date(2019, 1, 21)
    assert acquisition_date(_JUL) == datetime.date(2019, 7, 4)


def test_acquisition_date_undated() -> None:
    assert acquisition_date("site00_t000.tif") is None  # synthetic fixture format


def test_seasonal_split_partitions_by_month() -> None:
    split = seasonal_split([_JAN, _FEB, _JUL, "site00_t000.tif"], holdout_months={1, 2})
    assert split["holdout"] == sorted([_JAN, _FEB])
    assert split["train"] == [_JUL]
    assert split["undated"] == ["site00_t000.tif"]


def test_geographic_split_no_site_leakage() -> None:
    names = [f"{s}_2019-0{(s % 9) + 1}-01T10_00_00.000Z_0.tif" for s in range(100, 130)]
    split = geographic_split(names, fraction=0.2, seed=42)
    train_sites = {site_id(b) for b in split["train"]}
    holdout_sites = {site_id(b) for b in split["holdout"]}
    assert train_sites.isdisjoint(holdout_sites)  # a site is never in both
    assert len(holdout_sites) >= 1
    assert len(train_sites) >= 1  # non-degenerate: not everything held out


def test_acquisition_date_invalid_calendar_date() -> None:
    # Regex matches but the date is impossible (month 13 / day 40) -> None.
    assert acquisition_date("10003_2019-13-40T10_00_00.000Z_0.tif") is None


def test_choose_holdout_sites_empty_input() -> None:
    assert choose_holdout_sites([]) == set()


def test_choose_holdout_sites_is_seeded_and_fractional() -> None:
    names = [f"{s}_2019-01-01T10_00_00.000Z_0.tif" for s in range(100, 120)]  # 20 sites
    a = choose_holdout_sites(names, fraction=0.25, seed=7)
    b = choose_holdout_sites(names, fraction=0.25, seed=7)
    assert a == b  # deterministic
    assert len(a) == 5  # 25% of 20
