from __future__ import annotations

import json
from pathlib import Path

from build_eval_slice_summary import build_eval_slice_summary


REPO_ROOT = Path(__file__).resolve().parents[1]
EXTENDED_REPORT_ROOT = REPO_ROOT / "reports" / "extended_eval" / "latest"
EXTENDED_RESULTS_PATH = EXTENDED_REPORT_ROOT / "offline_eval_results.jsonl"


def main() -> None:
    outputs = build_eval_slice_summary(results_path=EXTENDED_RESULTS_PATH, output_root=EXTENDED_REPORT_ROOT)
    print(json.dumps(outputs, ensure_ascii=False))


if __name__ == "__main__":
    main()
