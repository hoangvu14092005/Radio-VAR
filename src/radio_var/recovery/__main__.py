"""CLI entrypoint: python -m radio_var.recovery <command> [options]."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .config import ShardSpec, load_recovery_config
from .merge import export_worker_shard_zip, import_partner_shard_zip
from .orchestrator import build_dry_run_plan, merge_and_advance, run_autonomous_pipeline, run_stage
from .quality import evaluate_signed_blind_review
from .report import build_handover_release
from .state import resolve_run_context


def _common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="Path to recovery_full.yaml")
    parser.add_argument("--run-id", type=str, default=None, help="Explicit run_id (recommended for 2-person Colab runs)")
    parser.add_argument("--resume", type=str, default="auto", help="auto | none | <run_id>")
    parser.add_argument("--runs-root", type=Path, default=None, help="Override runs output root (e.g. Google Drive path)")
    parser.add_argument("--p2-archive", type=str, default=None, help="Override path to P2-results.private.zip or cache")
    parser.add_argument("--prompt-pool", type=str, default=None, help="Override path to external prompt JSONL for G6")
    parser.add_argument("--shard", type=str, default=None, help="Shard spec e.g. '0/2' (Worker A) or '1/2' (Worker B)")
    parser.add_argument("--worker-name", type=str, default=None, help="Explicit worker folder name (e.g. worker_A, worker_B)")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="Repository root directory")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m radio_var.recovery", description="RADIO-VAR P2 Recovery Orchestrator")
    sub = p.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run full autonomous pipeline or a single sharded stage")
    _common_args(p_run)
    p_run.add_argument("--auto-route", action="store_true", help="Automatically route from G3 to registered G4 branch")
    p_run.add_argument("--dry-run", action="store_true", help="Print plan, shard counts, and cost estimate without loading models")
    p_run.add_argument("--stage", type=str, default=None, help="Run only one stage: PRECHECK, REPLAY, TRACE_CONTROL, DIAGNOSE, REMEDIATE, QA_LOCK, VALIDATE, REPORT")
    p_run.add_argument("--substage", type=str, default="all", choices=["all", "f3", "bitmark"], help="For TRACE_CONTROL: run all, f3 only, or bitmark only")
    p_run.add_argument("--round", type=int, default=1, help="Development round index (1 or 2) for REMEDIATE")
    p_run.add_argument("--branch", type=str, default=None, help="Optional registered branch override for REMEDIATE")

    p_merge = sub.add_parser("merge", help="Merge Worker A + Worker B shards for a stage and advance gate")
    _common_args(p_merge)
    p_merge.add_argument("--stage", type=str, required=True, help="Stage to merge: TRACE_CONTROL, REMEDIATE, VALIDATE")
    p_merge.add_argument("--expected-shards", type=int, default=2, help="Number of expected worker shards")
    p_merge.add_argument("--round", type=int, default=1, help="Round index for REMEDIATE")

    p_exp = sub.add_parser("export-shard", help="Export this worker's shard folder to a ZIP for offline sharing")
    _common_args(p_exp)
    p_exp.add_argument("--stage", type=str, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_imp = sub.add_parser("import-shard", help="Import partner worker's shard ZIP safely")
    _common_args(p_imp)
    p_imp.add_argument("--zip", type=Path, required=True)

    p_status = sub.add_parser("status", help="Display current run state and per-worker progress")
    _common_args(p_status)

    p_rep = sub.add_parser("report-only", help="Generate G7 release package from existing run artifacts")
    _common_args(p_rep)

    p_fin = sub.add_parser("finalize-review", help="Finalize blind quality review from signed CSV/JSON")
    _common_args(p_fin)
    p_fin.add_argument("--review-file", type=Path, required=True)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = {}
    if args.runs_root is not None:
        overrides["inputs.runs_root"] = str(args.runs_root)
    if args.p2_archive is not None:
        overrides["inputs.p2_archive_path"] = args.p2_archive
    if args.prompt_pool is not None:
        overrides["inputs.prompt_pool_path"] = args.prompt_pool

    cfg = load_recovery_config(args.config, overrides=overrides)
    shard = ShardSpec.parse(args.shard, worker_name=args.worker_name)
    ctx = resolve_run_context(cfg, shard, run_id=args.run_id, resume=args.resume, runs_root=args.runs_root)
    repo_root = args.repo_root.resolve()

    if args.command == "run":
        if args.stage:
            result = run_stage(
                ctx, repo_root, args.stage,
                dry_run=args.dry_run, substage=args.substage, round_idx=args.round, branch_override=args.branch,
            )
        elif args.dry_run:
            result = build_dry_run_plan(ctx, repo_root)
        else:
            result = run_autonomous_pipeline(ctx, repo_root, auto_route=args.auto_route, dry_run=False)
    elif args.command == "merge":
        result = merge_and_advance(ctx, repo_root, args.stage, expected_shards=args.expected_shards, round_idx=args.round)
    elif args.command == "export-shard":
        out = export_worker_shard_zip(ctx, args.stage, args.out)
        result = {"status": "EXPORTED", "zip": str(out)}
    elif args.command == "import-shard":
        result = import_partner_shard_zip(ctx, args.zip)
    elif args.command == "status":
        status_path = ctx.state_dir / "status.json"
        result = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else ctx.load_state()
    elif args.command == "report-only":
        result = build_handover_release(ctx, repo_root)
    elif args.command == "finalize-review":
        result = evaluate_signed_blind_review(ctx, args.review_file)
    else:
        raise SystemExit(2)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
