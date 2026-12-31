import numpy as np
import pandas as pd

from lodes_aggregation import (
    ACS_ESTIMATE_UNAVAILABLE_LABEL,
    EARNINGS_TIER_COLUMNS,
    EDUCATION_COLUMNS,
    EXPANDED_WAC_COLUMNS,
    NAICS_SECTOR_COLUMNS,
    NAICS_SECTOR_LABELS,
    WORKER_AGE_COLUMNS,
    aggregate_wac_chunks,
    build_tract_industry_workforce_profile,
    build_xwalk_map,
)


def _legacy_aggregate_wac_chunks(chunks, xwalk: pd.DataFrame) -> pd.DataFrame:
    """Original merge-and-concat-per-chunk logic from app.py for equivalence checks."""
    acc = pd.DataFrame()
    for chunk in chunks:
        merged = (
            chunk.merge(xwalk, left_on="w_geocode", right_on="tabblk2020")
            .groupby("trct")[["C000", "CE03"]]
            .sum()
            .reset_index()
        )
        acc = pd.concat([acc, merged]).groupby("trct").sum().reset_index()
    return acc


def test_multi_chunk_matches_legacy_merge_and_concat():
    xwalk = pd.DataFrame(
        {
            "tabblk2020": [
                "420030103001000",
                "420030103001001",
                "420030201001000",
                "421010001001000",
            ],
            "trct": ["42003010300", "42003010300", "42003020100", "42101000100"],
        }
    )
    chunks = [
        pd.DataFrame(
            {
                "w_geocode": ["420030103001000", "420030201001000", "999999999999999"],
                "C000": [10, 25, 100],
                "CE03": [4, 12, 50],
            }
        ),
        pd.DataFrame(
            {
                "w_geocode": ["420030103001001", "420030103001000", "421010001001000"],
                "C000": [15, 5, 40],
                "CE03": [6, 2, 18],
            }
        ),
        pd.DataFrame(
            {
                "w_geocode": ["888888888888888"],
                "C000": [99],
                "CE03": [44],
            }
        ),
    ]

    expected = _legacy_aggregate_wac_chunks(chunks, xwalk)
    xwalk_map = build_xwalk_map(xwalk)
    actual = aggregate_wac_chunks(chunks, xwalk_map)

    assert list(actual.columns) == ["trct", "C000", "CE03"]
    pd.testing.assert_frame_equal(actual, expected)


def test_empty_chunk_stream_returns_expected_schema():
    xwalk_map = build_xwalk_map(
        pd.DataFrame({"tabblk2020": ["420030103001000"], "trct": ["42003010300"]})
    )
    actual = aggregate_wac_chunks([], xwalk_map)

    assert actual.empty
    assert list(actual.columns) == ["trct", "C000", "CE03"]


def test_all_unmatched_and_empty_chunks_return_empty_with_schema():
    xwalk_map = build_xwalk_map(
        pd.DataFrame({"tabblk2020": ["420030103001000"], "trct": ["42003010300"]})
    )
    chunks = [
        pd.DataFrame(columns=["w_geocode", "C000", "CE03"]),
        pd.DataFrame({"w_geocode": ["000000000000000"], "C000": [50], "CE03": [20]}),
    ]
    actual = aggregate_wac_chunks(chunks, xwalk_map)

    assert actual.empty
    assert list(actual.columns) == ["trct", "C000", "CE03"]


def test_empty_xwalk_returns_empty_with_schema():
    xwalk_map = build_xwalk_map(pd.DataFrame(columns=["tabblk2020", "trct"]))
    chunks = [
        pd.DataFrame({"w_geocode": ["420030103001000"], "C000": [10], "CE03": [5]}),
    ]
    actual = aggregate_wac_chunks(chunks, xwalk_map)

    assert actual.empty
    assert list(actual.columns) == ["trct", "C000", "CE03"]


def test_duplicate_xwalk_keys_are_deduplicated():
    xwalk = pd.DataFrame(
        {
            "tabblk2020": ["420030103001000", "420030103001000", "420030201001000"],
            "trct": ["42003010300", "42003010300", "42003020100"],
        }
    )
    chunks = [
        pd.DataFrame(
            {
                "w_geocode": ["420030103001000", "420030201001000"],
                "C000": [10, 20],
                "CE03": [3, 7],
            }
        )
    ]

    xwalk_map = build_xwalk_map(xwalk)
    actual = aggregate_wac_chunks(chunks, xwalk_map)

    expected = pd.DataFrame(
        {
            "trct": ["42003010300", "42003020100"],
            "C000": [10, 20],
            "CE03": [3, 7],
        }
    )
    pd.testing.assert_frame_equal(actual, expected)


def test_downstream_outer_merge_with_empty_year():
    xwalk_map = build_xwalk_map(
        pd.DataFrame({"tabblk2020": ["420030103001000"], "trct": ["42003010300"]})
    )
    tract_21 = aggregate_wac_chunks(
        [pd.DataFrame({"w_geocode": ["420030103001000"], "C000": [30], "CE03": [12]})],
        xwalk_map,
    )
    tract_16 = aggregate_wac_chunks([], xwalk_map)

    df_jobs = pd.merge(tract_21, tract_16, on="trct", suffixes=("_21", "_16"), how="outer").fillna(
        0
    )
    assert list(df_jobs["trct"]) == ["42003010300"]
    assert df_jobs["C000_21"].iloc[0] == 30
    assert df_jobs["C000_16"].iloc[0] == 0
    assert df_jobs["CE03_21"].iloc[0] == 12
    assert df_jobs["CE03_16"].iloc[0] == 0


def test_expanded_wac_aggregation_across_multiple_chunks_and_empty_inputs():
    xwalk = pd.DataFrame(
        {
            "tabblk2020": [
                "420030103001000",
                "420030103001001",
                "420030201001000",
            ],
            "trct": ["42003010300", "42003010300", "42003020100"],
        }
    )
    xwalk_map = build_xwalk_map(xwalk)

    # Empty stream with full expanded columns preserves exact 32-column schema
    empty_res = aggregate_wac_chunks([], xwalk_map, value_columns=EXPANDED_WAC_COLUMNS)
    assert empty_res.empty
    assert list(empty_res.columns) == ["trct", *EXPANDED_WAC_COLUMNS]

    row1 = {"w_geocode": "420030103001000", "C000": 100}
    row2 = {"w_geocode": "420030103001001", "C000": 50}
    row3 = {"w_geocode": "420030201001000", "C000": 80}
    for i, col in enumerate(NAICS_SECTOR_COLUMNS, start=1):
        row1[col] = i
        row2[col] = 2 * i
        row3[col] = 1
    for col, vals in zip(
        EARNINGS_TIER_COLUMNS, [(20, 10, 15), (30, 15, 25), (50, 25, 40)], strict=True
    ):
        row1[col], row2[col], row3[col] = vals
    for col, vals in zip(
        WORKER_AGE_COLUMNS, [(25, 10, 20), (50, 25, 40), (25, 15, 20)], strict=True
    ):
        row1[col], row2[col], row3[col] = vals
    for col, vals in zip(
        EDUCATION_COLUMNS, [(10, 5, 8), (20, 10, 16), (30, 15, 24), (40, 20, 32)], strict=True
    ):
        row1[col], row2[col], row3[col] = vals

    chunks = [pd.DataFrame([row1, row3]), pd.DataFrame([row2])]
    actual = aggregate_wac_chunks(chunks, xwalk_map, value_columns=EXPANDED_WAC_COLUMNS)

    assert list(actual.columns) == ["trct", *EXPANDED_WAC_COLUMNS]
    t1 = actual.loc[actual["trct"] == "42003010300"].iloc[0]
    t2 = actual.loc[actual["trct"] == "42003020100"].iloc[0]
    assert t1["C000"] == 150
    assert t1["CE01"] == 30 and t1["CE02"] == 45 and t1["CE03"] == 75
    assert t1["CA01"] == 35 and t1["CA02"] == 75 and t1["CA03"] == 40
    assert t1["CD01"] == 15 and t1["CD02"] == 30 and t1["CD03"] == 45 and t1["CD04"] == 60
    for i, col in enumerate(NAICS_SECTOR_COLUMNS, start=1):
        assert t1[col] == 3 * i
        assert t2[col] == 1


def test_build_tract_industry_workforce_profile_valid_suppressed_zero_and_legacy():
    # Valid tract with rich LODES8 + ACS data
    valid_row = {
        "baseline_jobs": 1000,
        "median_household_income": 78500.0,
        "total_population": 4210.0,
        "CNS16": 350,
        "CNS16_change": 45,
        "CNS12": 220,
        "CNS12_change": 30,
        "CNS05": 150,
        "CNS05_change": -15,
        "CNS07": 120,
        "CNS07_change": 0,
        "CNS15": 100,
        "CNS15_change": 10,
        "CNS18": 60,
        "CNS18_change": 5,
        "CE01": 200,
        "CE02": 300,
        "CE03": 500,
        "CD01": 50,
        "CD02": 150,
        "CD03": 200,
        "CD04": 400,
    }
    profile = build_tract_industry_workforce_profile(valid_row, "2019", "2024", "2024")
    assert profile["lodes_vintage"] == "Census LODES8 (2019-2024)"
    assert profile["acs_vintage"] == "Census ACS 2024 5-Year"
    assert profile["median_household_income_display"] == "$78,500"
    assert profile["total_population_display"] == "4,210"
    assert len(profile["top_sectors"]) == 5
    assert profile["top_sectors"][0]["code"] == "CNS16"
    assert profile["top_sectors"][0]["sector"] == NAICS_SECTOR_LABELS["CNS16"]
    assert profile["top_sectors"][0]["share_pct"] == 35.0
    assert profile["top_sectors"][0]["change_display"] == "+45"
    assert profile["top_sectors"][2]["change_display"] == "-15"
    assert len(profile["earnings_tiers"]) == 3
    assert profile["earnings_tiers"][2]["share_pct"] == 50.0
    assert len(profile["education_mix"]) == 4
    assert profile["education_mix"][3]["share_pct"] == 50.0

    # Zero baseline jobs and suppressed ACS estimates (never synthetic proxies)
    zero_suppressed_row = {
        "baseline_jobs": 0,
        "median_household_income": np.nan,
        "total_population": np.nan,
        "CNS01": 0,
        "CE01": 0,
        "CE02": 0,
        "CE03": 0,
        "CD01": 0,
        "CD02": 0,
        "CD03": 0,
        "CD04": 0,
    }
    zero_profile = build_tract_industry_workforce_profile(
        zero_suppressed_row, "2019", "2024", "2024"
    )
    assert zero_profile["median_household_income"] is None
    assert zero_profile["median_household_income_display"] == ACS_ESTIMATE_UNAVAILABLE_LABEL
    assert zero_profile["total_population"] is None
    assert zero_profile["total_population_display"] == ACS_ESTIMATE_UNAVAILABLE_LABEL
    assert zero_profile["top_sectors"] == []
    assert zero_profile["earnings_tiers"] == []
    assert zero_profile["education_mix"] == []

    # Valid zero population is preserved (not treated as suppressed)
    zero_pop_profile = build_tract_industry_workforce_profile(
        {"baseline_jobs": 0, "total_population": 0.0, "median_household_income": -666666666.0},
        "2019",
        "2024",
        "2024",
    )
    assert zero_pop_profile["total_population_display"] == "0"
    assert zero_pop_profile["median_household_income_display"] == ACS_ESTIMATE_UNAVAILABLE_LABEL
    assert zero_pop_profile["has_naics_data"] is False
    assert zero_pop_profile["has_earnings_data"] is False
    assert zero_pop_profile["has_education_data"] is False
