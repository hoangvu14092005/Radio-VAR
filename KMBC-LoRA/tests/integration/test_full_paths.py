import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from kmbc.cli import main
from kmbc.config import Config
from kmbc.data.prompts import Example
from kmbc.evaluation.quality_extract import extract
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.hard_reader import fit_reader
from kmbc.training.cycle import codec_objectives
from kmbc.training.full_student import command, prepare


class Quantizer:
    channel_first = True
    num_codebooks = 1

    def __init__(self):
        self.project_in = torch.nn.Identity()

    def indices_to_codes(self, bits, label_type):
        assert label_type == "bit_label"
        return (bits * 2 - 1).movedim(-1, 1)


class Codec:
    def __init__(self):
        self.quantizer = SimpleNamespace(lfq=Quantizer())

    def decode_from_indices(self, parts, schedule, label_type):
        latent = self.quantizer.lfq.indices_to_codes(parts[0], label_type).squeeze(2)
        return latent, latent * 0.8

    def encode(self, rgb, scale_schedule):
        projected = self.quantizer.lfq.project_in(rgb.movedim(1, -1).flatten(1, 2))
        bits = (projected > 0).long().reshape(rgb.shape[0], 1, *rgb.shape[-2:], 3)
        return None, None, None, [bits]


def test_cycle_surrogate_keeps_hard_values_and_backpropagates():
    codec = Codec()
    runtime = SimpleNamespace(vae=codec, codec_schedule=[(1, 2, 2)], cfg=Config())
    generator = torch.Generator().manual_seed(40)
    bank = FeatureBank(("F0", "F3"))
    calibration = torch.randint(0, 2, (20, 2, 2, 3), generator=generator)
    reader = fit_reader(bank.extract([calibration]), b"test-only key", "toy-codec")
    x = torch.randn((1, 2, 2, 3), generator=generator, requires_grad=True)
    cycle, after = codec_objectives(runtime, bank, reader, [x.sigmoid()], [calibration[:1]])
    assert cycle.item() == 0.0
    after.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.count_nonzero() > 0
    assert runtime._cycle_checked


def example(path: Path, name, value, *, group=None):
    Image.new("RGB", (3, 3), (value, value, value)).save(path)
    return Example(name, f"prompt {name}", group or name, 31, path, Path("teacher-bits-ignored.pt"))


def test_native_full_student_writes_only_image_and_prompt_targets(tmp_path):
    cfg = Config(contamination=100, max_images=8, accumulate=3)
    clean = [example(tmp_path / f"a{i}.png", f"s{i}", i) for i in range(2)]
    marked = [example(tmp_path / f"b{i}.png", f"s{i}", 100+i) for i in range(2)]
    out = tmp_path / "output"
    prepared = prepare(cfg, clean, marked, out)
    native = [json.loads(line) for line in Path(prepared["upstream_rgb"]).read_text().splitlines()]
    assert prepared["watermarked_n"] == 2 and len(native) == 2
    assert [Path(x["image_path"]).name for x in native] == ["b0.png", "b1.png"]
    assert set(native[0]) == {"image_path", "h_div_w", "text", "long_caption", "long_caption_type"}
    argv = command(cfg, tmp_path, out)
    assert "--ac=3" in argv and "--noise_apply_layers=0" in argv
    assert f"--rush_resume={tmp_path / cfg.model}" in argv


def test_quality_extract_writes_aligned_metric_features(tmp_path):
    clean = [example(tmp_path / f"a{i}.png", f"pair{i}", i+1) for i in range(2)]
    marked = [example(tmp_path / f"b{i}.png", f"pair{i}", i+21) for i in range(2)]
    reference = [example(tmp_path / f"ref{i}.png", f"ref{i}", i+100) for i in range(2)]
    def inception(x):
        assert x.dtype == torch.uint8 and x.shape[1] == 3
        return (torch.ones(1, 2048) * x.float().mean(),)
    def processor(**kwargs):
        assert kwargs["text"][0].startswith("prompt ")
        return {"pixel_values": torch.ones((1, 2))}
    def clip(**values):
        return SimpleNamespace(image_embeds=values["pixel_values"], text_embeds=values["pixel_values"])
    def lpips(a, b):
        assert 0 >= float(a.max()) >= -1
        return (a - b).abs().mean()
    result = extract(clean, marked, reference, tmp_path / "quality", inception, processor, clip,
                     lpips, torch.device("cpu"), "fixture")
    with np.load(result["features"], allow_pickle=False) as report:
        assert report["inception_clean"].shape == (2, 2048)
        assert list(report["image_ids"]) == ["pair0", "pair1"]
        np.testing.assert_allclose(report["clip_marked"], [1, 1])
        assert (report["lpips"] > 0).all()


def test_full_training_cannot_start_without_budget(tmp_path):
    rc = main(["train-m2-full", "--config", "configs/radioactivity_full.yaml", "--output", str(tmp_path)])
    assert rc == 2

def test_pinned_var_tokenizer_imports_its_distributed_module():
    import sys

    import pytest

    from kmbc.evaluation.var_audit import tokenizer_class

    checkout = Path(__file__).resolve().parents[2] / "third_party/VAR"
    if not (checkout / "dist.py").is_file():
        pytest.skip("Run scripts/bootstrap.py first")
    ambient = sys.modules.get("dist")
    loaded = tokenizer_class(checkout)
    quantizer_module = sys.modules[loaded.__module__.rsplit(".", 1)[0] + ".quant"]
    assert Path(quantizer_module.dist.__file__).resolve() == (checkout / "dist.py").resolve()
    assert sys.modules.get("dist") is ambient
    assert tokenizer_class(checkout) is loaded

def test_native_launcher_flags_exist_in_pinned_infinity(tmp_path):
    import ast

    import pytest

    checkout = Path(__file__).resolve().parents[2]
    definitions = checkout / "third_party/Infinity/infinity/utils/arg_util.py"
    if not definitions.is_file():
        pytest.skip("Run scripts/bootstrap.py first")
    source = ast.parse(definitions.read_text(encoding="utf-8"))
    parser = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "Args")
    fields = {node.target.id for node in parser.body
              if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)}
    call = command(Config(), checkout, tmp_path)
    options = call[call.index(str(checkout / "scripts/infinity_full_worker.py"))+1:]
    assert {flag.partition("=")[0].removeprefix("--") for flag in options} <= fields
