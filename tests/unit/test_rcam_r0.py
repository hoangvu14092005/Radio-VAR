"""Synthetic fixtures exercise the R0 gate without images or detector secrets."""
import json
from pathlib import Path
import shutil

import pytest

from kmbc.evaluation.rcam_r0 import (
    BASELINE_COUNTS, R0Error, audit_bundle, audit_splits, bind_recovered_assets,
    audit_planned_roles, canonical_hash, file_hash, main, run_r0,
)
from kmbc.reader.projection import projection


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


@pytest.fixture
def bundle(tmp_path):
    key = bytes(range(32))  # public synthetic fixture, never a research key
    (tmp_path / "fixture.key").write_bytes(key)
    data = {"version": 1, "codec_id": "fixture/alt-t4-fp16", "branch": "hard",
            "score_convention": "higher_is_more_watermarked", "bias": 0., "scales": []}
    for s in range(3):
        data["scales"].append({"index": s, "names": [f"mean:{i}" for i in range(32)],
                               "invalid": [], "mask": [True]*32, "mean": [0.]*32,
                               "std": [1.]*32, "direction": projection(key, s, 32)[1].tolist(),
                               "rows": None, "weight": 1/3})
    save(tmp_path / "hard.private.json", data)
    data["branch"] = "soft"
    save(tmp_path / "soft.private.json", data)
    manifest = {"hard": "hard.private.json", "soft": "soft.private.json",
                "hard_hash": file_hash(tmp_path / "hard.private.json"),
                "soft_hash": file_hash(tmp_path / "soft.private.json"),
                "bank": {"groups": ["F0"], "cyclic": True, "centered": False, "bit_order": None},
                "alpha": .01, "threshold": {"value": 1.9, "alpha": .01, "n": 100, "order": 100},
                "sampling": [3., 1., 900, .97], "prefix": "teacher-forced"}
    save(tmp_path / "bundle.private.json", manifest)
    return tmp_path


def inspect_bundle(path):
    return audit_bundle(path / "bundle.private.json", path / "fixture.key",
                        expected_hash=file_hash(path / "bundle.private.json"),
                        expected_codec="fixture/alt-t4-fp16")


def rewrite_hard(path, mutate):
    hard = json.loads((path / "hard.private.json").read_text())
    mutate(hard)
    save(path / "hard.private.json", hard)
    manifest = json.loads((path / "bundle.private.json").read_text())
    manifest["hard_hash"] = file_hash(path / "hard.private.json")
    save(path / "bundle.private.json", manifest)


def test_bundle_freeze_is_read_only_and_has_no_directions_in_receipt(bundle):
    before = {p.name: file_hash(p) for p in bundle.iterdir()}
    receipt = inspect_bundle(bundle)
    assert receipt["status"] == "PASS" and receipt["features_kept"] == [32, 32, 32]
    assert receipt["key_carrier_match"] is True
    assert "direction" not in json.dumps(receipt).replace("carrier_fingerprint", "")
    assert before == {p.name: file_hash(p) for p in bundle.iterdir()}


@pytest.mark.parametrize("mutation,code", [
    (lambda d: d["scales"].reverse(), "SCALE_ORDER"),
    (lambda d: d["scales"][0].update(weight=0.), "WEIGHT"),
    (lambda d: d["scales"][0]["std"].__setitem__(0, 0.), "NORMALIZATION"),
    (lambda d: d["scales"][0]["names"].reverse(), "FEATURE_SCHEMA"),
    (lambda d: d.update(codec_id="wrong"), "CODEC"),
    (lambda d: d["scales"][0]["direction"].__setitem__(0, 7.), "KEY_CARRIER"),
    (lambda d: d.update(bias=float("inf")), "NONFINITE"),
])
def test_bundle_rejects_incompatible_state(bundle, mutation, code):
    if code == "NONFINITE":
        # Malformed JSON with nonfinite numbers is rejected at the parser boundary.
        p = bundle / "hard.private.json"
        p.write_text(p.read_text().replace('"bias": 0.0', '"bias": Infinity'))
    else:
        rewrite_hard(bundle, mutation)
    with pytest.raises(R0Error, match=code if code != "NONFINITE" else "HASH|NONFINITE"):
        inspect_bundle(bundle)


def test_bundle_rejects_tamper_wrong_key_and_path_escape(bundle):
    (bundle / "hard.private.json").write_text("{}")
    with pytest.raises(R0Error, match="HASH"):
        inspect_bundle(bundle)


def test_wrong_key_does_not_match_carrier(bundle):
    (bundle / "fixture.key").write_bytes(b"x"*32)
    with pytest.raises(R0Error, match="KEY_CARRIER"):
        inspect_bundle(bundle)


def test_bundle_child_path_cannot_escape(bundle):
    manifest = json.loads((bundle / "bundle.private.json").read_text())
    manifest["hard"] = "../escaped.private.json"
    save(bundle / "bundle.private.json", manifest)
    with pytest.raises(R0Error, match="PATH_ESCAPE"):
        inspect_bundle(bundle)


def row(i, **extra):
    return {"id": f"id-{i}", "group": f"group-{i}", "prompt": f"prompt {i}", "seed": i, **extra}


def test_empty_rcam_roles_block_instead_of_claiming_independence():
    result = audit_splits({"hard": [row(0)], "validation": [row(1)]}, {})
    assert result["status"] == "BLOCKED"
    assert result["baseline_metadata_disjoint"] is True
    assert result["missing_rcam_roles"] and result["rgb_content_check"] == "INCOMPLETE"


@pytest.mark.parametrize("duplicate", [
    row(8, group="group-0"),
    row(8, prompt="  PROMPT\u30000  "),
    row(8, id="ID-0"),
    row(8, source_id="group-0"),
    row(8, rgb_sha256="a"*64),
])
def test_split_overlap_is_failure(duplicate):
    result = audit_splits({"hard": [row(0, rgb_sha256="a"*64)]}, {"cov_fit": [duplicate]})
    assert result["status"] == "FAIL" and result["overlap_count"] >= 1


def test_cross_role_training_runs_are_not_independent():
    result = audit_splits({}, {"pilot_signal": [row(1, training_run_id="run-a")],
                                "final_test": [row(2, training_run_id="run-a")]})
    assert result["status"] == "FAIL"


def test_canonical_hash_ignores_json_formatting_but_not_content():
    assert canonical_hash({"a": 1, "b": 2}) == canonical_hash({"b": 2, "a": 1})
    assert canonical_hash({"a": 1}) != canonical_hash({"a": 2})


@pytest.fixture
def r0_case(bundle, monkeypatch):
    root = bundle
    private = root / "private" / "reader"
    private.mkdir(parents=True)
    for name in ("hard.private.json", "soft.private.json", "bundle.private.json"):
        shutil.copyfile(root / name, private / name)
    roles, i = {}, 0
    for role, n in BASELINE_COUNTS.items():
        roles[role] = [row(j) for j in range(i, i+n)]
        i += n
    save(root / "roles.private.json", roles)
    for role in ("hard", "soft", "threshold"):
        (private.parent / (role+".jsonl")).write_text("\n".join(
            json.dumps({**r, "rgb": "missing.png"}) for r in roles[role]), encoding="utf-8")
    plan = {"source_revision": "fixture-fit", "profile": "alt-t4-fp16", "groups": ["F0"],
            "scales": [0, 1, 2], "roles": BASELINE_COUNTS, "roles_sha256": canonical_hash(roles),
            "cfg": 3., "temperature": 1., "top_k": 900, "top_p": .97, "pn": "1M", "patchify": False}
    save(root / "plan.json", plan)
    manifest = json.loads((private / "bundle.private.json").read_text())
    lock = {"status": "PASS_FIT", "reader_type": "A", "feature_groups": ["F0"], "scales": [0,1,2],
            "features_kept": {"0": 32, "1": 32, "2": 32}, "hard_calibration_n": 32,
            "soft_calibration_n": 32, "threshold_calibration_n": 100,
            "reader_bundle_sha256": file_hash(private / "bundle.private.json"),
            "fit_plan_sha256": file_hash(root / "plan.json"), "source_revision": "fixture-fit",
            "profile": "alt-t4-fp16", "threshold": manifest["threshold"]}
    save(root / "lock.json", lock)
    (root / "manifests").mkdir()
    (root / "proposal.md").write_text("Synthetic proposal fixture", encoding="utf-8")
    save(root / "manifests/research_inputs.json", {"RCAM": {
        "archive_path": "proposal.md", "sha256": file_hash(root / "proposal.md")}})
    save(root / "manifests/upstream_revisions.json", {"fixture": {"commit": "fixture-commit"}})
    save(root / "ledger.private.json", {"schema_version": 1, "roles": {},
        "baseline_roles_sha256": canonical_hash(roles), "profile": "alt-t4-fp16",
        "codec_id": "fixture/alt-t4-fp16"})
    config = {"schema_version": 1, "repo_root": ".", "expected_bundle_sha256": lock["reader_bundle_sha256"],
              "expected_fit_revision": "fixture-fit", "expected_profile": "alt-t4-fp16",
              "expected_codec": "fixture/alt-t4-fp16", "inputs": {
                  "bundle": "private/reader/bundle.private.json", "key": "fixture.key",
                  "lock": "lock.json", "fit_plan": "plan.json", "baseline_roles": "roles.private.json",
                  "rcam_ledger": "ledger.private.json"}}
    save(root / "config.json", config)
    monkeypatch.setattr("kmbc.evaluation.rcam_r0.git", lambda root, *args:
                        "fixture-commit" if args == ("rev-parse", "HEAD") else "")
    return root


def test_r0_writes_private_blocked_receipts_without_advancing(r0_case):
    root = r0_case
    result = run_r0(root / "config.json", root / "outputs/r0")
    assert result["status"] == "BLOCKED" and result["baseline_contract_status"] == "PASS"
    assert result["input_files_unchanged"] is True
    assert result["next_stage_executed"] is False
    assert result["hard_rgb_feature_cache_verified"] is False
    assert result["r1_hard_rgb_replay_status"] == "REENCODE_OR_VERIFIED_POST_RGB_CACHE_REQUIRED"
    assert result["automatic_stage_transition"] is False
    assert (root / "outputs/r0/input_contract.json").exists()
    assert (root / "outputs/r0/split_audit.json").exists()
    assert main(["--config", str(root/"config.json"), "--output", str(root/"outputs/cli")]) == 2


def test_r0_refuses_public_output_and_baseline_manifest_mismatch(r0_case):
    root = r0_case
    with pytest.raises(R0Error, match="PRIVATE_OUTPUT"):
        run_r0(root / "config.json", root / "reports")
    path = root / "private/hard.jsonl"
    rows = path.read_text().splitlines()
    record = json.loads(rows[0])
    record["prompt"] = "tampered"
    rows[0] = json.dumps(record)
    path.write_text("\n".join(rows))
    result = run_r0(root / "config.json", root / "outputs/failure")
    assert result["status"] == "FAIL" and result["reason"] == "BASELINE_MANIFEST_METADATA"


def test_r0_detects_a_file_changed_while_auditing(r0_case, monkeypatch):
    root = r0_case
    original = audit_splits
    def changing(*args):
        (root / "plan.json").write_text("{}")
        return original(*args)
    monkeypatch.setattr("kmbc.evaluation.rcam_r0.audit_splits", changing)
    result = run_r0(root / "config.json", root / "outputs/changed")
    assert result["status"] == "FAIL" and result["reason"] == "INPUT_CHANGED_DURING_AUDIT"


def test_recovery_overlay_binds_exact_metadata_and_preserves_original_files(tmp_path):
    protected = {"hard": [row(1)]}
    rgb = tmp_path / "fixture.png"
    codes = tmp_path / "fixture.pt"
    rgb.write_bytes(b"synthetic PNG bytes")
    codes.write_bytes(b"synthetic trace bytes")
    entry = {**row(1), "role": "hard", "codec_id": "fixture", "profile": "fixture",
             "rgb": rgb.name, "codes": codes.name,
             "rgb_sha256": file_hash(rgb), "codes_sha256": file_hash(codes)}
    registry = tmp_path / "registry.private.json"
    save(registry, {"schema_version": 1, "entries": [entry]})
    watched = bind_recovered_assets(protected, registry, expected_codec="fixture", expected_profile="fixture")
    assert protected["hard"][0]["rgb"] == str(rgb)
    assert len(watched) == 2 and rgb.read_bytes() == b"synthetic PNG bytes"
    codes.write_bytes(b"tampered")
    with pytest.raises(R0Error, match="RECOVERED_ASSET_HASH"):
        bind_recovered_assets({"hard": [row(1)]}, registry, expected_codec="fixture", expected_profile="fixture")


def test_recovery_rejects_missing_rows_and_wrong_prompt(tmp_path):
    p = tmp_path / "registry.private.json"
    save(p, {"schema_version": 1, "entries": []})
    with pytest.raises(R0Error, match="RECOVERED_IDS"):
        bind_recovered_assets({"hard": [row(1)]}, p, expected_codec="f", expected_profile="f")
    save(p, {"schema_version": 1, "entries": [{**row(1), "prompt": "wrong", "role": "hard"}]})
    with pytest.raises(R0Error, match="RECOVERED_METADATA"):
        bind_recovered_assets({"hard": [row(1)]}, p, expected_codec="f", expected_profile="f")


def test_planned_roles_do_not_become_available_generated_data():
    result = audit_planned_roles({"hard": [row(1)]}, {
        "cov_fit": [row(2, data_status="PLANNED_NOT_GENERATED")]})
    assert result["status"] == "PASS_METADATA_ONLY"
    assert result["planned_counts"]["cov_fit"] == 1
    assert result["available_generated_samples"] == 0
    with pytest.raises(R0Error, match="PLANNED_ROLE_OVERLAP"):
        audit_planned_roles({"hard": [row(1)]}, {
            "cov_fit": [row(2, group="group-1", data_status="PLANNED_NOT_GENERATED")]})
