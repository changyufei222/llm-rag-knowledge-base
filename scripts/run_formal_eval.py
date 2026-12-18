from __future__ import annotations

import json
import sys
from pathlib import Path

from eval_run_lib import run_eval_config


REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAL_CONFIG = REPO_ROOT / "configs" / "formal_eval.yaml"


def main() -> None:
    summary = run_eval_config(FORMAL_CONFIG)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
