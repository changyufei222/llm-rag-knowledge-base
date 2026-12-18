from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from build_eval_slice_summary import build_eval_slice_summary


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "reports" / "final_release" / "latest"
RAG_READY_ROOT = REPO_ROOT / "data" / "schema_tables_rag_ready"
EVAL_ROOT = REPO_ROOT / "reports" / "latest"
SLICE_SUMMARY_ROOT = EVAL_ROOT
FORMAL_EVAL_ROOT = REPO_ROOT / "reports" / "formal_eval" / "latest"
EXTENDED_EVAL_ROOT = REPO_ROOT / "reports" / "extended_eval" / "latest"
FORMAL_PACK_ROOT = REPO_ROOT / "data" / "eval_packs"


def _check(name: str, ok: bool, *, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "details": details or {}}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _get_float(summary: dict[str, Any], key: str, default: float) -> float:
    value = summary.get(key)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _resolve_docker_executable() -> str | None:
    docker = shutil.which("docker")
    if docker:
        return docker
    candidate = Path(os.environ.get("ProgramFiles", r"<local_path_removed>")) / "Docker" / "Docker" / "resources" / "bin" / "docker.exe"
    if candidate.exists():
        return str(candidate)
    return None


def check_data_summary() -> dict[str, Any]:
    path = RAG_READY_ROOT / "summary.json"
    summary = _read_json(path)
    required_positive = [
        "table_count",
        "raw_record_count",
        "protein_card_count",
        "interaction_card_count",
        "protein_card_v2_count",
        "interaction_card_v2_count",
    ]
    missing = [key for key in required_positive if int(summary.get(key) or 0) <= 0]
    return _check("data_summary", path.exists() and not missing, details={"path": str(path), "summary": summary, "missing_or_zero": missing})


def check_rag_ready_files() -> dict[str, Any]:
    required = [
        "raw_records.jsonl",
        "protein_cards.jsonl",
        "interaction_cards.jsonl",
        "protein_cards_v2.jsonl",
        "interaction_cards_v2.jsonl",
        "fk_report.json",
    ]
    details = {}
    ok = True
    for name in required:
        path = RAG_READY_ROOT / name
        size = path.stat().st_size if path.exists() else 0
        details[name] = {"path": str(path), "exists": path.exists(), "bytes": size}
        ok = ok and path.exists() and size > 0
    return _check("rag_ready_files", ok, details=details)


def check_eval_outputs() -> dict[str, Any]:
    required = [
        "offline_eval_results.jsonl",
        "offline_eval_results.csv",
        "offline_eval_results.md",
        "offline_eval_summary.json",
        "offline_eval_summary.md",
        "offline_eval_summary.png",
    ]
    files = {name: EVAL_ROOT / name for name in required}
    missing = {name: str(path) for name, path in files.items() if not path.exists() or path.stat().st_size <= 0}
    summary = _read_json(EVAL_ROOT / "offline_eval_summary.json")
    metrics_ok = (
        int(summary.get("samples") or 0) >= 20
        and _get_float(summary, "answer_rate", 0.0) >= 0.9
        and _get_float(summary, "error_rate", 1.0) <= 0.1
        and _get_float(summary, "avg_source_hit_rate", 0.0) >= 0.8
    )
    return _check(
        "offline_eval_outputs",
        not missing and metrics_ok,
        details={"missing": missing, "summary": summary, "thresholds": {"samples": ">=20", "answer_rate": ">=0.9", "error_rate": "<=0.1", "avg_source_hit_rate": ">=0.8"}},
    )


def check_eval_slices() -> dict[str, Any]:
    path = SLICE_SUMMARY_ROOT / "offline_eval_slice_summary.json"
    summary = _read_json(path)
    by_record_type = summary.get("by_record_type") if isinstance(summary.get("by_record_type"), dict) else {}
    by_tag = summary.get("by_tag") if isinstance(summary.get("by_tag"), dict) else {}
    required_tags = {"csv", "docx", "interaction"}
    missing_tags = sorted(tag for tag in required_tags if tag not in by_tag)
    ok = path.exists() and len(by_record_type) >= 2 and not missing_tags
    return _check(
        "offline_eval_slices",
        ok,
        details={
            "path": str(path),
            "record_type_slices": sorted(by_record_type),
            "tag_slices": sorted(by_tag)[:20],
            "missing_required_tags": missing_tags,
        },
    )


def check_formal_eval_outputs() -> dict[str, Any]:
    required = [
        "offline_eval_results.jsonl",
        "offline_eval_results.csv",
        "offline_eval_results.md",
        "offline_eval_summary.json",
        "offline_eval_summary.md",
        "offline_eval_summary.png",
        "offline_eval_slice_summary.json",
        "offline_eval_slice_summary.md",
    ]
    files = {name: FORMAL_EVAL_ROOT / name for name in required}
    missing = {name: str(path) for name, path in files.items() if not path.exists() or path.stat().st_size <= 0}
    summary = _read_json(FORMAL_EVAL_ROOT / "offline_eval_summary.json")

    pack_files = {
        "smoke_regression_eval.jsonl": FORMAL_PACK_ROOT / "smoke_regression_eval.jsonl",
        "formal_eval_pack.jsonl": FORMAL_PACK_ROOT / "formal_eval_pack.jsonl",
        "combined_eval_pack.jsonl": FORMAL_PACK_ROOT / "combined_eval_pack.jsonl",
        "formal_eval_pack_manifest.json": FORMAL_PACK_ROOT / "formal_eval_pack_manifest.json",
    }
    missing_pack = {name: str(path) for name, path in pack_files.items() if not path.exists() or path.stat().st_size <= 0}
    manifest = _read_json(FORMAL_PACK_ROOT / "formal_eval_pack_manifest.json")
    metrics_ok = (
        int(summary.get("samples") or 0) >= 50
        and _get_float(summary, "answer_rate", 0.0) >= 0.85
        and _get_float(summary, "error_rate", 1.0) <= 0.15
        and _get_float(summary, "avg_source_hit_rate", 0.0) >= 0.75
    )
    manifest_ok = (
        int(manifest.get("smoke_samples") or 0) >= 25
        and int(manifest.get("formal_samples") or 0) >= 120
        and int(manifest.get("extended_samples") or 0) >= 300
    )
    return _check(
        "formal_eval_outputs",
        not missing and not missing_pack and metrics_ok and manifest_ok,
        details={
            "missing": missing,
            "missing_pack": missing_pack,
            "summary": summary,
            "manifest": manifest,
            "thresholds": {"samples": ">=50", "answer_rate": ">=0.85", "error_rate": "<=0.15", "avg_source_hit_rate": ">=0.75"},
        },
    )


def check_extended_eval_outputs() -> dict[str, Any]:
    required = [
        "offline_eval_results.jsonl",
        "offline_eval_results.csv",
        "offline_eval_results.md",
        "offline_eval_summary.json",
        "offline_eval_summary.md",
        "offline_eval_summary.png",
        "offline_eval_slice_summary.json",
        "offline_eval_slice_summary.md",
    ]
    files = {name: EXTENDED_EVAL_ROOT / name for name in required}
    missing = {name: str(path) for name, path in files.items() if not path.exists() or path.stat().st_size <= 0}
    summary = _read_json(EXTENDED_EVAL_ROOT / "offline_eval_summary.json")
    ok = bool(summary) and int(summary.get("samples") or 0) >= 300 and not missing
    return _check(
        "extended_eval_outputs",
        ok,
        details={
            "missing": missing,
            "summary": summary,
            "thresholds": {"samples": ">=300"},
        },
    )


def check_docker_compose(require_docker_live: bool = False) -> dict[str, Any]:
    compose_path = REPO_ROOT / "docker-compose.yml"
    try:
        compose = yaml.safe_load(compose_path.read_text(encoding="utf-8")) if compose_path.exists() else {}
    except Exception as exc:
        return _check("docker_compose", False, details={"path": str(compose_path), "error": str(exc)})
    services = compose.get("services") if isinstance(compose, dict) and isinstance(compose.get("services"), dict) else {}
    postgres_ok = "postgres" in services and "5432:5432" in [str(item) for item in (services.get("postgres") or {}).get("ports", [])]
    docker_live = {"required": require_docker_live, "checked": False, "ok": not require_docker_live}
    docker = _resolve_docker_executable()
    if docker:
        proc = subprocess.run([docker, "compose", "config"], cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=120)
        docker_live = {"required": require_docker_live, "checked": True, "ok": proc.returncode == 0, "returncode": proc.returncode, "stderr_tail": proc.stderr.strip().splitlines()[-5:]}
    return _check("docker_compose", compose_path.exists() and postgres_ok and bool(docker_live["ok"]), details={"path": str(compose_path), "services": sorted(services), "postgres_ok": postgres_ok, "docker_live": docker_live})


def check_api_controls() -> dict[str, Any]:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8", errors="ignore")
    expected = ["RAGKB_API_TOKEN", "RAGKB_API_CORS_ORIGINS", "RAGKB_ALLOW_LOCAL_PATH_INGEST", "POST /api/v1/query"]
    missing = [item for item in expected if item not in readme]
    return _check("api_security_controls_documented", not missing, details={"missing": missing})


def check_quickstart_assets() -> dict[str, Any]:
    files = {
        "bootstrap_script": REPO_ROOT / "scripts" / "bootstrap_sample_demo.ps1",
        "formal_eval_script": REPO_ROOT / "scripts" / "run_formal_eval.py",
        "extended_eval_script": REPO_ROOT / "scripts" / "run_extended_eval.py",
        "formal_eval_pack_script": REPO_ROOT / "scripts" / "build_formal_eval_pack.py",
        "five_minute_demo_doc": REPO_ROOT / "docs" / "FIVE_MINUTE_DEMO.md",
        "workflow": REPO_ROOT / ".github" / "workflows" / "fbbp-rag-release-gate.yml",
    }
    missing = {name: str(path) for name, path in files.items() if not path.exists()}
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8", errors="ignore") if (REPO_ROOT / "README.md").exists() else ""
    markers = ["bootstrap_sample_demo.ps1", "offline_eval_slice_summary.json", "formal_eval_pack.jsonl", "run_formal_eval.ps1", "run_extended_eval.ps1", "FIVE_MINUTE_DEMO.md"]
    missing_markers = [marker for marker in markers if marker not in readme]
    return _check(
        "quickstart_demo_assets",
        not missing and not missing_markers,
        details={"missing_files": missing, "missing_readme_markers": missing_markers},
    )


def check_data_governance_doc() -> dict[str, Any]:
    path = REPO_ROOT / "docs" / "DATA_GOVERNANCE.md"
    text = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
    required = ["FBBP", "raw_record_count", "Release Gate", "offline_eval_summary.json", "offline_eval_slice_summary.json", "CI-style release gate"]
    missing = [item for item in required if item not in text]
    return _check("data_governance_doc", path.exists() and not missing, details={"path": str(path), "missing": missing})


def check_public_naming() -> dict[str, Any]:
    paths = [REPO_ROOT / "README.md", REPO_ROOT / "docs" / "DATA_GOVERNANCE.md", REPO_ROOT / "FINAL_RESULT_SUMMARY.md"]
    hits = []
    for path in paths:
        if not path.exists():
            continue
        for idx, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            if "FBTP" in line:
                hits.append(f"{path}:{idx}:{line.strip()}")
    return _check("fbbp_public_naming", not hits, details={"uppercase_fbtp_hits": hits})


def write_summary(checks: list[dict[str, Any]], output_root: Path = OUTPUT_ROOT) -> dict[str, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    data_summary = _read_json(RAG_READY_ROOT / "summary.json")
    eval_summary = _read_json(EVAL_ROOT / "offline_eval_summary.json")
    formal_eval_summary = _read_json(FORMAL_EVAL_ROOT / "offline_eval_summary.json")
    extended_eval_summary = _read_json(EXTENDED_EVAL_ROOT / "offline_eval_summary.json")
    summary = {
        "schema_version": "fbbp.rag.final_release.v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "ok": all(item["ok"] for item in checks if item["name"] != "extended_eval_outputs"),
        "passed_count": sum(1 for item in checks if item["ok"]),
        "check_count": len(checks),
        "checks": checks,
        "data_summary": data_summary,
        "eval_summary": eval_summary,
        "formal_eval_summary": formal_eval_summary,
        "extended_eval_summary": extended_eval_summary,
        "artifacts": {
            "data_governance": str(REPO_ROOT / "docs" / "DATA_GOVERNANCE.md"),
            "eval_summary": str(EVAL_ROOT / "offline_eval_summary.json"),
            "eval_slice_summary": str(EVAL_ROOT / "offline_eval_slice_summary.json"),
            "formal_eval_summary": str(FORMAL_EVAL_ROOT / "offline_eval_summary.json"),
            "formal_eval_slice_summary": str(FORMAL_EVAL_ROOT / "offline_eval_slice_summary.json"),
            "extended_eval_summary": str(EXTENDED_EVAL_ROOT / "offline_eval_summary.json"),
            "extended_eval_slice_summary": str(EXTENDED_EVAL_ROOT / "offline_eval_slice_summary.json"),
            "formal_eval_pack_manifest": str(FORMAL_PACK_ROOT / "formal_eval_pack_manifest.json"),
            "five_minute_demo": str(REPO_ROOT / "docs" / "FIVE_MINUTE_DEMO.md"),
            "quickstart_script": str(REPO_ROOT / "scripts" / "bootstrap_sample_demo.ps1"),
            "ci_workflow": str(REPO_ROOT / ".github" / "workflows" / "fbbp-rag-release-gate.yml"),
            "docker_compose": str(REPO_ROOT / "docker-compose.yml"),
        },
    }
    json_path = output_root / "final_release_summary.json"
    md_path = output_root / "final_release_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# FBBP RAG Final Release Summary",
        "",
        f"- ok: {summary['ok']}",
        f"- checks: {summary['passed_count']}/{summary['check_count']}",
        f"- raw records: {data_summary.get('raw_record_count', 'n/a')}",
        f"- eval samples: {eval_summary.get('samples', 'n/a')}",
        f"- formal eval samples: {formal_eval_summary.get('samples', 'n/a')}",
        f"- extended eval samples: {extended_eval_summary.get('samples', 'n/a')}",
        f"- answer keyword hit rate: {eval_summary.get('avg_answer_keyword_hit_rate', 'n/a')}",
        f"- source hit rate: {eval_summary.get('avg_source_hit_rate', 'n/a')}",
        "",
        "## Checks",
        "",
    ]
    for item in checks:
        lines.append(f"- {'PASS' if item['ok'] else 'FAIL'} {item['name']}")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Data governance: `{summary['artifacts']['data_governance']}`",
            f"- Eval summary: `{summary['artifacts']['eval_summary']}`",
            f"- Eval slice summary: `{summary['artifacts']['eval_slice_summary']}`",
            f"- Formal eval summary: `{summary['artifacts']['formal_eval_summary']}`",
            f"- Formal eval slice summary: `{summary['artifacts']['formal_eval_slice_summary']}`",
            f"- Extended eval summary: `{summary['artifacts']['extended_eval_summary']}`",
            f"- Extended eval slice summary: `{summary['artifacts']['extended_eval_slice_summary']}`",
            f"- Five-minute demo: `{summary['artifacts']['five_minute_demo']}`",
            f"- Docker Compose: `{summary['artifacts']['docker_compose']}`",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"summary_json": str(json_path), "summary_md": str(md_path)}


def run_final_release_check(require_docker_live: bool = False) -> dict[str, Any]:
    slice_outputs = build_eval_slice_summary()
    checks = [
        check_data_summary(),
        check_rag_ready_files(),
        check_eval_outputs(),
        check_eval_slices(),
        check_formal_eval_outputs(),
        check_extended_eval_outputs(),
        check_docker_compose(require_docker_live=require_docker_live),
        check_api_controls(),
        check_quickstart_assets(),
        check_data_governance_doc(),
        check_public_naming(),
    ]
    outputs = write_summary(checks)
    return {
        "ok": all(item["ok"] for item in checks if item["name"] != "extended_eval_outputs"),
        "passed_count": sum(1 for item in checks if item["ok"]),
        "check_count": len(checks),
        "outputs": outputs | {"eval_slice_outputs": slice_outputs},
        "checks": [{"name": item["name"], "ok": item["ok"]} for item in checks],
    }


def main() -> None:
    require_docker_live = "--require-docker-live" in sys.argv
    result = run_final_release_check(require_docker_live=require_docker_live)
    print(json.dumps(result, ensure_ascii=False))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
