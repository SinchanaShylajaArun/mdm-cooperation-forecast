"""Step 7: rule-based baselines. Each one scores an (origin, pair) example using only days <= origin.

- persistence: 1 if the pair had any event in the last 30 days, else 0 (SPEC D14, added baseline)
- recent_count: number of events in the last 30 days (SPEC D14, added baseline)
- jaccard, common_neighbors, preferential_attachment: graph scores at the origin (proposal baseline 1)
"""

from __future__ import annotations

import pandas as pd

HEURISTICS = ("persistence", "recent_count", "jaccard", "common_neighbors", "preferential_attachment")


def heuristic_scores(examples: pd.DataFrame) -> dict[str, pd.Series]:
    return {name: examples[name].astype(float) for name in HEURISTICS}
