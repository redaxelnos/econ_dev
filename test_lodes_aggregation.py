import pandas as pd

from lodes_aggregation import aggregate_wac_chunks, build_xwalk_map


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
