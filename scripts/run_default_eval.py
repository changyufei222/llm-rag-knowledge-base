from __future__ import annotations

import json
from pathlib import Path

from ragkb.eval.offline_eval import run_eval


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def main() -> None:
    summary = run_eval(str(DEFAULT_CONFIG))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
