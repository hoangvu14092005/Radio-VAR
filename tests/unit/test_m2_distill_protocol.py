"""Unit tests for Student M2 provenance, dual evaluation protocol, sharding, laundering, and configs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from radio_var.common import freeze, image_name, read_json, sha256, verify_image_folder, write_json
from radio_var.m2.cli import CONFIG_MAP
from radio_var.m2.dataset_gen import apply_scrub_pil
from radio_var.m2.distill_var import VarLoRALinear
from radio_var.m2.prompts import build_imagenet1k_splits, build_or_load_coco_disjoint, shard_indices, verify_zero_overlap
from radio_var.protocol import (
    UnifiedPhiReader,
    aggregate_detection,
    build_coarse_heavy_w_read,
    compute_color_contrast_audit,
    eval_continuous_and_multik,
    make_keyed_spec,
    theoretical_null_fpr_bits,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_common_atomic_freeze_and_image_verification(tmp_path: Path) -> None:
    p = tmp_path / "receipt.json"
    freeze(p, {"a": 1, "b": "ok"})
    freeze(p, {"a": 1, "b": "ok"})  # idempotent on identical data
    with pytest.raises(RuntimeError):
        freeze(p, {"a": 2, "b": "tampered"})

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = [{"text": "a cat"}, {"text": "a dog"}]
    hashes = []
    for i, r in enumerate(rows):
        im_p = img_dir / image_name(i)
        Image.fromarray(np.full((16, 16, 3), 50 + i * 20, dtype=np.uint8)).save(im_p)
        hashes.append({"file_name": image_name(i), "text": r["text"], "sha256": sha256(im_p)})
    write_json(img_dir / "image_hashes.json", hashes)
    digest = verify_image_folder(img_dir, rows)
    assert len(digest) == 64


def test_reader_and_dual_evaluation_protocol(tmp_path: Path) -> None:
    assert abs(theoretical_null_fpr_bits(32, 24) - (15033173 / (2 ** 32))) < 1e-15

    spec_a = make_keyed_spec(key_seed=20261220)
    w_read = build_coarse_heavy_w_read(spec_a)
    rng = np.random.default_rng(123)

    clean_cal = [{pk: rng.normal(0.0, 0.2, 32) for pk in spec_a} for _ in range(120)]
    rdr = UnifiedPhiReader(spec_a, read_weights=w_read).fit_null(clean_cal)
    rdr_p = tmp_path / "rdr_a.json"
    rdr.save(rdr_p)
    rdr_loaded = UnifiedPhiReader.load(rdr_p)
    assert abs(rdr.tau_1pct - rdr_loaded.tau_1pct) < 1e-12

    signs = rdr_loaded.base_signs
    null_test = [{pk: rng.normal(0.0, 0.2, 32) for pk in spec_a} for _ in range(64)]
    wm_test = [{pk: rng.normal(0.0, 0.2, 32) + 0.30 * signs for pk in spec_a} for _ in range(64)]

    sc_null = [rdr_loaded.score(d) for d in null_test]
    sc_wm = [rdr_loaded.score(d) for d in wm_test]

    coords_null = np.stack([s["coord_32"] for s in sc_null], axis=0)
    coords_wm = np.stack([s["coord_32"] for s in sc_wm], axis=0)
    vecs_wm = np.stack([s["vec_32"] for s in sc_wm], axis=0)
    z_null = np.array([s["z"] for s in sc_null])
    z_wm = np.array([s["z"] for s in sc_wm])

    agg = aggregate_detection(coords_wm, signs, sizes=(1, 16, 32), null=coords_null, repeats=20)
    by_sz = {r["size"]: r for r in agg}
    assert by_sz[16]["tpr"] == 1.0 and by_sz[32]["tpr"] == 1.0
    assert by_sz[32]["fpr"] == 0.0

    cont = eval_continuous_and_multik(z_wm, z_null, vecs_wm, tau_fixed_1pct=rdr_loaded.tau_1pct, ks=(16, 32), n_boot=300)
    assert cont["AUROC"] == 1.0
    assert cont["Neg_Bits(/32)"] == 0
    assert cont["TPR@1%_k16(%)"] == 100.0

    im_a = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    arr_b = np.zeros((64, 64, 3), dtype=np.uint8)
    arr_b[:32] = 60
    arr_b[32:] = 180
    aud = compute_color_contrast_audit(im_a, Image.fromarray(arr_b))
    assert aud["abs_d_by_global"] == 0.0
    assert aud["abs_contrast_dev"] > 1.0


def test_m2_prompts_sharding_laundering_and_configs(tmp_path: Path) -> None:
    # Sharding partitions 5000 indices cleanly
    merged = []
    for sid in range(3):
        merged.extend(shard_indices(5000, num_shards=3, shard_id=sid))
    assert merged == list(range(5000))

    cats = [f"class_{i:04d}" for i in range(1000)]
    imnet = build_imagenet1k_splits(train_per_class=1, val_count=128, test_per_class=1, categories=cats)
    assert len(imnet["train"]) == 1000 and len(imnet["validation"]) == 128 and len(imnet["test"]) == 1000
    verify_zero_overlap(imnet, forbidden_prompts=["A polar bear standing on a rock formation"])

    with pytest.raises(RuntimeError):
        verify_zero_overlap(imnet, forbidden_prompts=[imnet["train"][0]["text"]])

    coco_src = tmp_path / "coco.json"
    write_json(
        coco_src,
        {
            "train": [{"text": f"train caption {i}"} for i in range(20)],
            "validation": [{"text": f"val caption {i}"} for i in range(8)],
            "test": [{"text": f"test caption {i}"} for i in range(10)],
        },
    )
    coco = build_or_load_coco_disjoint(coco_disjoint_json=coco_src, forbidden_prompts=["train caption 0"], train_n=15, val_n=8, test_n=10)
    assert len(coco["train"]) == 15 and coco["train"][0]["text"] == "train caption 1"

    # CPU laundering transforms
    sample = Image.fromarray(np.random.default_rng(0).integers(0, 256, size=(128, 128, 3), dtype=np.uint8))
    for mode in ("jpeg50_resize05", "blur15_noise002"):
        out = apply_scrub_pil(sample, mode=mode, seed=5)
        assert out.size == (128, 128)

    # VarLoRALinear supports both F.linear(..., layer.weight) and layer(x)
    base_lin = nn.Linear(16, 24)
    var_lora = VarLoRALinear(base_lin, r=4, alpha=8.0)
    var_lora.lora_B.data.normal_(0.0, 0.1)
    x = torch.randn(2, 10, 16)
    out_fwd = var_lora(x)
    out_w = torch.nn.functional.linear(x, var_lora.weight, var_lora.bias)
    assert torch.allclose(out_fwd, out_w, atol=1e-6)

    # All M2 configs & model manifest parse cleanly
    manifest = read_json(REPO_ROOT / "manifests/m2_models.json")
    assert set(manifest["students_m2"].keys()) == {"var256", "var512", "janus1b", "sana600m", "sd21"}
    for name, cfg_p in CONFIG_MAP.items():
        cfg = read_json(cfg_p)
        assert cfg["student"] == name and len(cfg["milestones"]) >= 1

    # Server job orchestrator env resolution & asset guard
    from radio_var.m2.server_job import REQUIRED_ASSET_FILES, check_m1_assets, resolve_server_env

    env_cfg = resolve_server_env({"RADIO_VAR_ROOT": str(tmp_path / "srv"), "RADIO_VAR_ASSETS": str(tmp_path / "assets")})
    assert env_cfg["root"] == (tmp_path / "srv").resolve()
    with pytest.raises(RuntimeError):
        check_m1_assets(env_cfg["assets_dir"])
    env_cfg["assets_dir"].mkdir(parents=True)
    for fname in REQUIRED_ASSET_FILES:
        (env_cfg["assets_dir"] / fname).write_text("dummy", encoding="utf-8")
    resolved = check_m1_assets(env_cfg["assets_dir"])
    assert set(resolved.keys()) == set(REQUIRED_ASSET_FILES)
