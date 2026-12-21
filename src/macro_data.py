"""Build the frozen FRED panel from local downloads. See MACRO_V9.md."""

import re
import pandas as pd
from src.vintage_benchmark import ROOT

PANEL = ROOT / "artifacts/macro_v9_inputs.csv"


def align(frame):
    monthly = frame[["UNRATE", "CPIAUCSL", "FEDFUNDS"]].shift(2)
    monthly["inflation"] = 100 * monthly.pop("CPIAUCSL").pct_change(
        12, fill_method=None
    )
    quarterly = frame.GDPC1.dropna().pct_change(4) * 100
    monthly["growth"] = quarterly.reindex(frame.index).ffill().shift(5)
    return monthly.loc["2007-06":"2015-09"].rename(
        columns={"UNRATE": "unemployment", "FEDFUNDS": "funds"}
    )


def run():
    folder = ROOT / "data/interim/v9"
    frame = pd.DataFrame(index=pd.date_range("2005-01-01", "2015-09-01", freq="MS"))
    for key in ["UNRATE", "CPIAUCSL", "FEDFUNDS", "GDPC1"]:
        if key in ("UNRATE", "CPIAUCSL"):
            pairs = re.findall(
                r">(\d{4}-\d\d-\d\d)</th>\s*<td[^>]*>\s*([0-9.]+)</td>",
                (folder / f"{key}.txt").read_text(),
            )
            raw = pd.Series({pd.Timestamp(d): float(v) for d, v in pairs if v != "."})
        else:
            raw = pd.read_csv(folder / f"{key}.csv", index_col=0, parse_dates=True)[key]
        frame[key] = raw
    if (
        frame.iloc[::3].isna().any().any()
        or frame.drop(columns="GDPC1").isna().any().any()
    ):
        raise ValueError("Missing observations")
    align(frame).to_csv(PANEL, index_label="issue_d", float_format="%.8f")


if __name__ == "__main__":
    run()
