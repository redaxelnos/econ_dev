import pandas as pd


def build_xwalk_map(xwalk: pd.DataFrame) -> pd.Series:
    """Build a deduplicated block-to-tract lookup Series from a LODES crosswalk DataFrame."""
    return xwalk.drop_duplicates("tabblk2020").set_index("tabblk2020")["trct"]


def aggregate_wac_chunks(chunks, xwalk_map: pd.Series) -> pd.DataFrame:
    """Aggregate chunked LODES WAC job counts by census tract using a pre-indexed crosswalk."""
    parts = []
    for chunk in chunks:
        if chunk.empty:
            continue
        trct = chunk["w_geocode"].map(xwalk_map)
        grouped = chunk.groupby(trct, sort=False, dropna=True)[["C000", "CE03"]].sum()
        if not grouped.empty:
            parts.append(grouped)

    if not parts:
        return pd.DataFrame(columns=["trct", "C000", "CE03"])

    result = pd.concat(parts).groupby(level=0).sum()
    result.index.name = "trct"
    return result.reset_index()
