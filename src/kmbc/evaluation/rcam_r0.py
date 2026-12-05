"""Read-only RCAM R0: freeze baseline inputs and audit split readiness.

No feature extraction, score projection, fitting, generation or training belongs here.
Receipts include sensitive fingerprints and must remain outside Git.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from kmbc.data.prompts import canonical_prompt
from kmbc.reader.key_manager import load_key
from kmbc.reader.projection import projection
from kmbc.utils.logging import write_json


RCAM_ROLES = ("cov_fit", "pilot_signal", "development", "image_calibration",
              "run_calibration", "final_test")
BASELINE_COUNTS = {"hard": 32, "soft": 32, "threshold": 100, "bridge_fit": 32,
                   "bridge_val": 100, "train": 16, "quality_ref": 32, "validation": 32}


class R0Error(ValueError):
    """Stable reason code; never include raw detector parameters in errors."""


def require(condition, code):
    if not condition:
        raise R0Error(code)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def read_json(path):
    def nonfinite(_):
        raise R0Error("NONFINITE_JSON")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=nonfinite)


def child_path(parent, value):
    require(isinstance(value, str) and bool(value), "CHILD_PATH")
    root = Path(parent).resolve()
    path = (root / value).resolve()
    require(path.is_relative_to(root), "PATH_ESCAPE")
    return path


def audit_bundle(bundle_path, key_path, *, expected_hash, expected_codec):
    """Check the frozen pilot's exact A/F0/0,1,2 contract without scoring."""
    bundle_path = Path(bundle_path)
    require(file_hash(bundle_path) == expected_hash, "BUNDLE_HASH")
    bundle = read_json(bundle_path)
    require(bundle["bank"] == {"groups": ["F0"], "cyclic": True,
                               "centered": False, "bit_order": None}, "FEATURE_BANK")
    require(bundle["sampling"] == [3., 1., 900, .97]
            and bundle["prefix"] == "teacher-forced", "SAMPLING_PROFILE")
    require(bundle["alpha"] == .01, "ALPHA")
    threshold = bundle["threshold"]
    require(threshold["alpha"] == .01 and threshold["n"] == 100
            and threshold["order"] == 100 and np.isfinite(threshold["value"]), "THRESHOLD")
    secret = load_key(Path(key_path))
    fingerprints = {}
    for branch in ("hard", "soft"):
        path = child_path(bundle_path.parent, bundle[branch])
        require(file_hash(path) == bundle[branch+"_hash"], "READER_HASH")
        reader = read_json(path)
        require(reader["version"] == 1 and reader["branch"] == branch
                and reader["score_convention"] == "higher_is_more_watermarked", "READER_SCHEMA")
        require(reader["codec_id"] == expected_codec, "CODEC")
        require(np.isfinite(reader["bias"]) and reader["bias"] == 0., "BIAS")
        require([s["index"] for s in reader["scales"]] == [0, 1, 2], "SCALE_ORDER")
        for scale in reader["scales"]:
            require(scale["names"] == [f"mean:{i}" for i in range(32)]
                    and scale["invalid"] == [], "FEATURE_SCHEMA")
            require(len(scale["mask"]) == 32 and all(x is True for x in scale["mask"]), "MASK")
            require(scale["rows"] is None, "READER_A_ONLY")
            require(np.isfinite(scale["weight"])
                    and abs(scale["weight"]-1/3) <= 1e-12, "WEIGHT")
            mean, std, carrier = (np.asarray(scale[k], dtype=np.float64)
                                  for k in ("mean", "std", "direction"))
            require(mean.shape == std.shape == carrier.shape == (32,), "FEATURE_WIDTH")
            require(np.isfinite(mean).all() and np.isfinite(std).all()
                    and (std >= 1e-6).all(), "NORMALIZATION")
            expected = projection(secret, scale["index"], 32)[1]
            require(np.isfinite(carrier).all()
                    and np.allclose(carrier, expected, atol=1e-12, rtol=0), "KEY_CARRIER")
        fingerprints[branch] = {
            "file_sha256": file_hash(path),
            "feature_schema_fingerprint": canonical_hash([
                {k: s[k] for k in ("index", "names", "invalid")} for s in reader["scales"]]),
            "mask_fingerprint": canonical_hash([s["mask"] for s in reader["scales"]]),
            "normalization_fingerprint": canonical_hash([
                {k: s[k] for k in ("mean", "std")} for s in reader["scales"]]),
            "carrier_fingerprint": canonical_hash([s["direction"] for s in reader["scales"]]),
        }
    require(fingerprints["hard"]["carrier_fingerprint"] == fingerprints["soft"]["carrier_fingerprint"]
            and fingerprints["hard"]["mask_fingerprint"] == fingerprints["soft"]["mask_fingerprint"],
            "HARD_SOFT_CARRIER_MASK")
    return {"status": "PASS", "reader_type": "A", "branch": "hard",
            "bundle_sha256": expected_hash, "codec_id": expected_codec,
            "scales": [0, 1, 2], "features_kept": [32, 32, 32],
            "weights": [1/3]*3, "bias": 0., "threshold": threshold,
            "key_carrier_match": True, "fingerprints": fingerprints}


def audit_splits(protected, rcam):
    """Audit metadata and available file hashes, never tokenize or score RGB.

    Absence of data/lineage is BLOCKED, not a successful independence check.
    Only aggregate counts and overlap counts enter the returned receipt.
    """
    require(isinstance(protected, dict) and isinstance(rcam, dict), "SPLIT_MAPPING")
    require(set(rcam) <= set(RCAM_ROLES), "UNKNOWN_RCAM_ROLE")
    owners = {k: {} for k in ("id", "group", "source", "prompt", "rgb", "training_run")}
    overlap = baseline_overlap = 0
    available = supplied = missing_lineage = 0
    baseline_counts, new_counts = {}, {}
    for is_new, mapping in ((False, protected), (True, rcam)):
        for role, rows in mapping.items():
            require(isinstance(rows, list), "SPLIT_ROWS")
            label = ("rcam/" if is_new else "baseline/") + role
            (new_counts if is_new else baseline_counts)[role] = len(rows)
            seen_ids, seen_groups, seen_prompts = set(), set(), set()
            for row in rows:
                require(all(isinstance(row.get(k), str) and row[k].strip()
                            for k in ("id", "group", "prompt")), "ROW_METADATA")
                require(type(row.get("seed")) is int and 0 <= row["seed"] < 2**63, "ROW_SEED")
                sid = row["id"].casefold()
                group = row["group"].strip().casefold()
                prompt = canonical_prompt(row["prompt"])
                require(sid not in seen_ids, "DUPLICATE_ID_WITHIN_ROLE")
                if not is_new:
                    require(group not in seen_groups and prompt not in seen_prompts,
                            "DUPLICATE_BASELINE_GROUP_PROMPT")
                seen_ids.add(sid)
                seen_groups.add(group)
                seen_prompts.add(prompt)
                source = row.get("source_id", row["group"])
                require(isinstance(source, str) and source.strip(), "SOURCE_ID")
                values = {"id": sid, "group": group, "prompt": prompt,
                          "source": source.strip().casefold()}
                if row.get("rgb_sha256"):
                    require(isinstance(row["rgb_sha256"], str)
                            and len(row["rgb_sha256"]) == 64
                            and all(c in "0123456789abcdef" for c in row["rgb_sha256"]), "RGB_DIGEST")
                    values["rgb"] = row["rgb_sha256"]
                if row.get("rgb"):
                    supplied += 1
                    path = Path(row["rgb"])
                    if path.is_file():
                        digest = file_hash(path)
                        require(not row.get("rgb_sha256") or digest == row["rgb_sha256"], "RGB_HASH")
                        values["rgb"] = digest
                        available += 1
                if row.get("training_run_id"):
                    require(isinstance(row["training_run_id"], str), "TRAINING_RUN_ID")
                    values["training_run"] = row["training_run_id"]
                if is_new:
                    needed = ("source_id", "codec_id", "profile")
                    missing_lineage += int(any(not row.get(k) for k in needed)
                                           or not row.get("rgb"))
                    if role in ("pilot_signal", "run_calibration", "final_test"):
                        missing_lineage += int(not row.get("training_run_id"))
                for kind, value in values.items():
                    previous = owners[kind].get(value)
                    if previous is not None and previous != label:
                        overlap += 1
                        baseline_overlap += int(not is_new)
                    owners[kind][value] = label
    missing = [role for role in RCAM_ROLES if not rcam.get(role)]
    baseline_n = sum(baseline_counts.values())
    total_n = baseline_n + sum(new_counts.values())
    complete_rgb = total_n > 0 and available == total_n
    status = "FAIL" if overlap else "BLOCKED" if missing or missing_lineage or not complete_rgb else "PASS"
    return {"status": status, "baseline_role_counts": baseline_counts,
            "rcam_role_counts": {r: new_counts.get(r, 0) for r in RCAM_ROLES},
            "baseline_metadata_disjoint": baseline_overlap == 0,
            "all_roles_metadata_disjoint": overlap == 0,
            "overlap_count": overlap, "missing_rcam_roles": missing,
            "rows_missing_new_lineage": missing_lineage,
            "rgb_paths_supplied": supplied, "rgb_files_hash_verified": available,
            "rows_without_verified_rgb": total_n-available,
            "rgb_content_check": "PASS" if complete_rgb else "INCOMPLETE",
            "near_duplicate_lineage": "NOT_INDEPENDENTLY_VERIFIED",
            "independence_claim": "metadata_and_available_byte_hashes_only"}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def bind_recovered_assets(protected, registry_path, *, expected_codec, expected_profile):
    """Apply a verified local path overlay without changing frozen manifests."""
    registry_path = Path(registry_path)
    registry = read_json(registry_path)
    require(registry["schema_version"] == 1, "RECOVERY_SCHEMA")
    entries = registry["entries"]
    expected = {r["id"]: (role, r) for role, rows in protected.items() for r in rows}
    require(len(entries) == len(expected)
            and {r["id"] for r in entries} == set(expected), "RECOVERED_IDS")
    watched = {}
    for entry in entries:
        role, row = expected[entry["id"]]
        require(entry["role"] == role and all(entry[k] == row[k] for k in ("group", "prompt", "seed")),
                "RECOVERED_METADATA")
        require(entry["codec_id"] == expected_codec and entry["profile"] == expected_profile,
                "RECOVERED_PROFILE")
        for field in ("rgb", "codes"):
            path = child_path(registry_path.parent, entry[field])
            require(path.is_file() and file_hash(path) == entry[field+"_sha256"], "RECOVERED_ASSET_HASH")
            row[field] = str(path)
            watched["recovered/"+entry["id"]+"/"+field] = path
        row["rgb_sha256"] = entry["rgb_sha256"]
    return watched


def audit_planned_roles(protected, planned):
    """Plans reserve metadata only; they never satisfy available-data gates."""
    for rows in planned.values():
        for row in rows:
            require(row.get("data_status") == "PLANNED_NOT_GENERATED", "PLANNED_DATA_STATUS")
            require(not row.get("rgb") and not row.get("codes") and not row.get("training_run_id"),
                    "PLANNED_ROLE_HAS_ACTUAL_ASSETS")
    result = audit_splits(protected, planned)
    require(result["overlap_count"] == 0, "PLANNED_ROLE_OVERLAP")
    return {"status": "PASS_METADATA_ONLY", "planned_counts": result["rcam_role_counts"],
            "available_generated_samples": 0, "overlap_count": 0,
            "scope": "prospective metadata registration, not generated data or training evidence"}


def run_r0(config_path, output):
    """Run one R0 audit and write private receipts. No automatic next stage."""
    started = datetime.now(timezone.utc).isoformat()
    timer = time.perf_counter()
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    config = read_json(config_path)
    require(config["schema_version"] == 1, "CONFIG_SCHEMA")
    root = (config_path.parent / config["repo_root"]).resolve()
    # Keep all fingerprints, ledgers and receipts in an ignored private output tree.
    require(output != root / "outputs" and output.is_relative_to(root / "outputs"), "PRIVATE_OUTPUT_REQUIRED")
    paths = {k: (root / v).resolve() for k, v in config["inputs"].items()}
    require(all(p.is_relative_to(root) for p in paths.values()), "INPUT_PATH_OUTSIDE_REPO")
    require(not any(p.is_relative_to(output) for p in paths.values()), "OUTPUT_OVERLAPS_INPUT")
    contract = {"schema_version": 1, "stage": "R0", "status": "BLOCKED",
                "source_revision": git(root, "rev-parse", "HEAD"), "started_at": started,
                "implementation_sha256": file_hash(Path(__file__)),
                "worktree_dirty": bool(git(root, "status", "--porcelain")),
                "config_sha256": file_hash(config_path)}
    split = {"status": "BLOCKED", "reason": "BASELINE_NOT_VERIFIED"}
    resources = {"stage": "R0", "scope": "CPU metadata/key/hash audit only",
                 "new_gpu_hours_authorized": 0, "new_cost_vnd": 0,
                 "generation": "NOT_EXECUTED", "training": "NOT_EXECUTED",
                 "feature_extraction": "NOT_EXECUTED", "score_projection": "NOT_EXECUTED",
                 "baseline_carrier_rederivation": "key verification only, no feature projection",
                 "heldout_scores_opened": False,
                 "future_gpu_plan": "Separate budget required before new generation/training"}
    status, reason = "BLOCKED", "INPUTS_MISSING"
    snapshots = {}
    watched = {"config": config_path, **paths}
    try:
        for k, p in watched.items():
            snapshots[k] = file_hash(p)
        lock, plan, roles = (read_json(paths[k]) for k in ("lock", "fit_plan", "baseline_roles"))
        require(lock["status"] == "PASS_FIT", "BASELINE_FIT_STATUS")
        require(lock["reader_type"] == "A" and lock["feature_groups"] == ["F0"]
                and lock["scales"] == [0, 1, 2]
                and lock["features_kept"] == {"0": 32, "1": 32, "2": 32}
                and [lock[k] for k in ("hard_calibration_n", "soft_calibration_n", "threshold_calibration_n")]
                == [32, 32, 100], "LOCK_READER_SCHEMA")
        require(snapshots["bundle"] == lock["reader_bundle_sha256"] == config["expected_bundle_sha256"], "BUNDLE_HASH")
        require(snapshots["fit_plan"] == lock["fit_plan_sha256"], "FIT_PLAN_HASH")
        require(lock["source_revision"] == plan["source_revision"] == config["expected_fit_revision"], "FIT_REVISION")
        require(lock["profile"] == plan["profile"] == config["expected_profile"], "PROFILE")
        require(plan["groups"] == ["F0"] and plan["scales"] == [0, 1, 2], "FIT_PLAN_SCHEMA")
        require([plan[k] for k in ("cfg", "temperature", "top_k", "top_p")] == [3., 1., 900, .97]
                and plan["pn"] == "1M" and plan["patchify"] is False, "FIT_PLAN_SAMPLING")
        require(plan["roles"] == {k: len(v) for k, v in roles.items()} == BASELINE_COUNTS, "ROLE_COUNTS")
        require(canonical_hash(roles) == plan["roles_sha256"], "BASELINE_ROLES_HASH")
        provenance = read_json(root / "manifests/research_inputs.json")["RCAM"]
        watched["proposal"] = root / provenance["archive_path"]
        snapshots["proposal"] = file_hash(watched["proposal"])
        require(file_hash(root / provenance["archive_path"]) == provenance["sha256"], "PROPOSAL_HASH")
        upstream = read_json(root / "manifests/upstream_revisions.json")
        for name, entry in upstream.items():
            repo = root / "third_party" / name
            require(git(repo, "rev-parse", "HEAD") == entry["commit"]
                    and not git(repo, "status", "--porcelain", "--untracked-files=no"), "UPSTREAM_REVISION")
        # Audit the exact dependency sources used for the frozen fit, not copies in old bundles.
        require(not git(root, "diff", config["expected_fit_revision"], "--", "src/kmbc/reader",
                        "src/kmbc/features", "src/kmbc/data/prompts.py"), "BASELINE_SOURCE_DRIFT")
        verified = audit_bundle(paths["bundle"], paths["key"], expected_hash=config["expected_bundle_sha256"],
                                expected_codec=config["expected_codec"])
        manifest = read_json(paths["bundle"])
        for label in ("hard", "soft"):
            watched[label+"_reader"] = child_path(paths["bundle"].parent, manifest[label])
            snapshots[label+"_reader"] = verified["fingerprints"][label]["file_sha256"]
        require(verified["threshold"] == lock["threshold"], "LOCK_THRESHOLD")
        contract.update(status="PASS", baseline=verified, fit_plan_sha256=snapshots["fit_plan"],
                        baseline_roles_fingerprint=canonical_hash(roles), proposal_sha256=provenance["sha256"],
                        upstream_revisions={k: v["commit"] for k, v in upstream.items()})
        protected = deepcopy(roles)
        # Original Kaggle manifest paths remain unchanged; map their metadata in memory.
        for label in ("hard", "soft", "threshold"):
            manifest = paths["bundle"].parent.parent / (label+".jsonl")
            watched[label+"_manifest"] = manifest
            snapshots[label+"_manifest"] = file_hash(manifest)
            rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            expected = {r["id"]: r for r in protected[label]}
            require(len(rows) == len(expected), "BASELINE_MANIFEST_COUNT")
            for row in rows:
                require(row["id"] in expected and all(row[k] == expected[row["id"]][k]
                        for k in ("group", "prompt", "seed")), "BASELINE_MANIFEST_METADATA")
                expected[row["id"]]["rgb"] = str((manifest.parent / row["rgb"]).resolve())
            contract.setdefault("baseline_manifest_hashes", {})[label] = file_hash(manifest)
        ledger = read_json(paths["rcam_ledger"])
        require(ledger["schema_version"] == 1 and ledger["baseline_roles_sha256"] == canonical_hash(roles), "LEDGER_BASELINE")
        require(ledger["profile"] == config["expected_profile"]
                and ledger["codec_id"] == config["expected_codec"], "LEDGER_PROFILE")
        if "baseline_assets" in paths:
            require(snapshots["baseline_assets"] == ledger["baseline_assets_sha256"], "RECOVERY_REGISTRY_HASH")
            assets = bind_recovered_assets(protected, paths["baseline_assets"],
                                          expected_codec=config["expected_codec"],
                                          expected_profile=config["expected_profile"])
            for name, path in assets.items():
                watched[name] = path
                snapshots[name] = file_hash(path)
            contract["recovered_assets"] = {"status": "PASS", "samples": len(assets)//2,
                                            "registry_sha256": snapshots["baseline_assets"]}
        new_roles = deepcopy(ledger["roles"])
        for rows in new_roles.values():
            for row in rows:
                if row.get("rgb"):
                    row["rgb"] = str((paths["rcam_ledger"].parent / row["rgb"]).resolve())
                require(row.get("codec_id") == config["expected_codec"]
                        and row.get("profile") == config["expected_profile"], "ROW_PROFILE")
        # Stage A was used to select the provisional scales; protect it too.
        stage_a = []
        if "stage_a_manifest" in paths:
            p = paths["stage_a_manifest"]
            stage_a = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
            for row in stage_a:
                row["rgb"] = str((p.parent / row["rgb"]).resolve())
            protected["stage_a_selection"] = stage_a
        split = audit_splits(protected, new_roles)
        if "planned_roles" in ledger:
            split["prospective_ledger"] = audit_planned_roles(protected, ledger["planned_roles"])
        split["stage_a_protected_count"] = len(stage_a)
        split["existing_pilot_role_counts"] = {k: len(v) for k, v in roles.items()}
        split.update(schema_version=1, baseline_roles_sha256=canonical_hash(roles),
                     rcam_ledger_sha256=snapshots["rcam_ledger"],
                     prompt_policy="NFKC + casefold + whitespace collapse",
                     protected_roles=list(protected))
        status = split["status"]
        reason = "SPLIT_OVERLAP" if status == "FAIL" else "MISSING_RCAM_DATA_OR_LINEAGE" if status == "BLOCKED" else "R0_INPUTS_VERIFIED"
    except FileNotFoundError:
        reason = "INPUT_FILE_UNAVAILABLE"
    except (R0Error, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        status, reason = "FAIL", str(error) if isinstance(error, R0Error) else type(error).__name__
        contract["status"] = "FAIL"
    unchanged = all(watched[k].is_file() and file_hash(watched[k]) == value for k, value in snapshots.items())
    if not unchanged:
        status, reason = "FAIL", "INPUT_CHANGED_DURING_AUDIT"
    if not snapshots:
        unchanged = None
    elapsed = time.perf_counter()-timer
    resources.update(elapsed_wall_seconds=elapsed, python=platform.python_version(), numpy=np.__version__)
    summary = {"stage": "R0", "status": status, "reason": reason,
               "baseline_contract_status": contract["status"], "split_status": split["status"],
               "input_files_unchanged": unchanged, "automatic_stage_transition": False,
               "next_stage_executed": False, "next_stage_requires_user_review": True,
               "started_at": started, "ended_at": datetime.now(timezone.utc).isoformat(),
               "source_revision": contract["source_revision"],
               "implementation_sha256": contract["implementation_sha256"],
               "worktree_dirty": contract["worktree_dirty"],
               "resource_plan": {"device": "cpu", "gpu_hours": 0, "cost_vnd": 0}}
    summary["baseline_replay_assets_ready"] = bool(
        unchanged is True and status != "FAIL" and contract["status"] == "PASS"
        and contract.get("recovered_assets", {}).get("status") == "PASS"
        and split.get("baseline_metadata_disjoint") is True)
    # Original AR traces contain pre-decode bits, not RGB re-encoded hard features.
    # File restoration must never be reported as numerical Hard Reader replay.
    summary["hard_rgb_feature_cache_verified"] = False
    summary["r1_hard_rgb_replay_status"] = "REENCODE_OR_VERIFIED_POST_RGB_CACHE_REQUIRED"
    for name, data in (("input_contract", contract), ("split_audit", split), ("resource_plan", resources)):
        write_json(output / (name+".json"), data, private=True)
    summary["output_hashes"] = {name: file_hash(output / (name+".json"))
                                for name in ("input_contract", "split_audit", "resource_plan")}
    write_json(output / "r0_result.json", summary, private=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_r0(args.config, args.output)
    except (OSError, R0Error, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        result = {"stage": "R0", "status": "FAIL",
                  "reason": str(error) if isinstance(error, R0Error) else type(error).__name__}
    print(json.dumps({k: result[k] for k in ("stage", "status", "reason", "baseline_contract_status", "split_status") if k in result}))
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
