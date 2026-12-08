"""Re-run the adapter over every stored run's raw spans (no API calls).

Raw spans are the durable artifact; normalized traces are derived and can be
regenerated whenever the adapter improves.
Usage: uv run python scripts/renormalize.py [results_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from adapters.langgraph_openinference import normalize_run  # noqa: E402


def main(results_dir: Path) -> None:
    runs_dir = results_dir / "runs"
    norm_dir = results_dir / "normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(runs_dir.glob("*.json")):
        record = json.loads(f.read_text())
        spans_file = results_dir / record["spans_file"]
        spans = [json.loads(l) for l in open(spans_file)] if spans_file.exists() else []
        norm = normalize_run(record, spans)
        (norm_dir / f.name).write_text(json.dumps(norm, indent=1, default=str))
        n += 1
    print(f"renormalized {n} runs")


if __name__ == "__main__":
    main(REPO / (sys.argv[1] if len(sys.argv) > 1 else "results"))
