# FBBP RAG Final Release Summary

- ok: True
- checks: 11/11
- raw records: 86564
- eval samples: 25
- formal eval samples: 120
- extended eval samples: 300
- answer keyword hit rate: 0.9733
- source hit rate: 1.0

## Checks

- PASS data_summary
- PASS rag_ready_files
- PASS offline_eval_outputs
- PASS offline_eval_slices
- PASS formal_eval_outputs
- PASS extended_eval_outputs
- PASS docker_compose
- PASS api_security_controls_documented
- PASS quickstart_demo_assets
- PASS data_governance_doc
- PASS fbbp_public_naming

## Artifacts

- Data governance: `<local_repo_path>\docs\DATA_GOVERNANCE.md`
- Eval summary: `<local_repo_path>\reports\latest\offline_eval_summary.json`
- Eval slice summary: `<local_repo_path>\reports\latest\offline_eval_slice_summary.json`
- Formal eval summary: `<local_repo_path>\reports\formal_eval\latest\offline_eval_summary.json`
- Formal eval slice summary: `<local_repo_path>\reports\formal_eval\latest\offline_eval_slice_summary.json`
- Extended eval summary: `<local_repo_path>\reports\extended_eval\latest\offline_eval_summary.json`
- Extended eval slice summary: `<local_repo_path>\reports\extended_eval\latest\offline_eval_slice_summary.json`
- Five-minute demo: `<local_repo_path>\docs\FIVE_MINUTE_DEMO.md`
- Docker Compose: `<local_repo_path>\docker-compose.yml`
