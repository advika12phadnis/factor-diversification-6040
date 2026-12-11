"""Step 6: cumulative returns in eight crisis windows."""
import pandas as pd

from .metrics import cumulative

EPISODES = [
    ("Dot-com bust", "2000-09", "2002-09"),
    ("Global financial crisis", "2007-11", "2009-02"),
    ("Momentum crash", "2009-03", "2009-05"),
    ("Euro debt crisis / US downgrade", "2011-07", "2011-09"),
    ("Covid crash", "2020-02", "2020-03"),
    ("2022 inflation shock", "2022-01", "2022-10"),
    ("French snap election", "2024-06", "2024-06"),
    ("French government collapse", "2024-12", "2024-12"),
]


def stress_table(series: pd.DataFrame, spread_bp: pd.Series) -> pd.DataFrame:
    rows = []
    for name, start, end in EPISODES:
        window = series.loc[start:end]
        row = {"Episode": name, "Start": start, "End": end}
        row.update({col: cumulative(window[col]) for col in series.columns})
        # Spread change: end of window minus the month before it starts.
        before = spread_bp.loc[:start].iloc[-2]
        row["OAT-Bund change (bp)"] = spread_bp.loc[:end].iloc[-1] - before
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Episode")
    df["P3 beats P1"] = df["P3 +20% FP"] > df["P1 60/40"]
    return df
