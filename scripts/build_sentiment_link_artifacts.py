"""Write the seven sentiment-link artifacts. Run from the project root:

    python scripts/build_sentiment_link_artifacts.py

Reads only what `scripts/run_part_b.py` already produced - fund weights, fund
returns, the sector sentiment index and the current holdings - and derives the
sentiment-link tables from them. It downloads nothing, scores no text, re-runs no
optimiser or backtest, and rewrites no existing artifact.

Every frame is built and validated in memory first; the files are written last,
through temporary files, so a failed check leaves the previous set untouched.
Re-running reproduces byte-identical output.

The tables describe how the published funds relate to the news-sentiment system
and how they behaved in past high- and low-mood periods. They rank nothing,
predict nothing, and an interval containing zero is not a significance test.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import sentiment_link as link  # noqa: E402
from src import sentiment_link_artifacts as artifacts  # noqa: E402


def _digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    print("=== Sentiment link: building from the saved Part B artifacts ===")
    for path in artifacts.REQUIRED_INPUTS:
        state = "present" if path.exists() else "MISSING"
        print(f"  reads   {path.relative_to(ROOT)!s:52s} {state}")

    built = artifacts.build_artifacts(ROOT)
    print("\n  Built and validated in memory (nothing written yet)")
    for path, frame in built.as_mapping().items():
        print(f"    {path.relative_to(ROOT)!s:52s} {frame.shape[0]:>6,} rows x "
              f"{frame.shape[1]:>2} cols")

    links = built.links
    counts = links["connection_class"].value_counts().to_dict()
    print(f"\n  Connection classes : {counts} across {len(links)} funds")
    print(f"  Research scenarios : {int((links['overlay_scenario_name'] != '').sum())} "
          f"(metadata only; never offered as funds)")

    mood = built.mood_states
    classified = mood[~mood["is_warmup"]]
    print(f"  Mood states        : {len(mood):,} dates | warm-up "
          f"{int(mood['mood_20d'].notna().sum() - len(classified)):,} | first classified "
          f"{classified['date'].min().date()} | "
          f"{classified['mood_state'].value_counts().to_dict()}")

    contrast = built.mood_contrast
    print(f"  Contrast design    : {int(contrast['bootstrap_replications'].iloc[0]):,} "
          f"replications, block {contrast['bootstrap_block_length'].iloc[0]:.0f}, seed "
          f"{int(contrast['random_seed'].iloc[0])}, lag "
          f"{int(contrast['newey_west_lag'].iloc[0])}")
    print(f"  {'fund':32s} {'high-low':>10s} {'NW se':>9s} {'CI low':>10s} {'CI high':>10s}")
    for _, row in contrast.iterrows():
        print(f"  {row['fund_name']:32s} {row['high_minus_low_annualised']:10.4f} "
              f"{row['newey_west_se']:9.4f} {row['bootstrap_ci_low']:10.4f} "
              f"{row['bootstrap_ci_high']:10.4f}")
    print(f"  status             : {link.CONTRAST_ANALYSIS_STATUS}")

    written = artifacts.write_artifacts(built, root=ROOT)
    print("\n  Artifacts written (each once, atomically)")
    for path in written:
        rows = len(pd.read_csv(path))
        print(f"    {path.relative_to(ROOT)!s:52s} {rows:>6,} rows  sha256 "
              f"{_digest(path)[:16]}...")

    print("\n  Descriptive only: no ranking, no prediction, no recommendation, and an "
          "interval\n  that spans zero is not a significance test.")


if __name__ == "__main__":
    main()
