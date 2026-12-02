"""Observe the official sampler while preserving its logits modification and RNG."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from unittest.mock import patch

from torch import Tensor


@dataclass
class Trace:
    raw_logits: list[Tensor] = field(default_factory=list)
    guided_temperature_logits: list[Tensor] = field(default_factory=list)
    filtered_logits: list[Tensor] = field(default_factory=list)
    sampler_bits: list[Tensor] = field(default_factory=list)
    codec_bits: list[Tensor] = field(default_factory=list)


@contextmanager
def capture(model, sampler_module, lfq):
    data = Trace()
    name = "sample_with_top_k_top_p_also_inplace_modifying_logits_"
    original_sample = getattr(sampler_module, name)
    original_head = model.get_logits
    original_codes = lfq.indices_to_codes

    def logits(*args, **kwargs):
        value = original_head(*args, **kwargs)
        data.raw_logits.append(value.detach().cpu().clone())
        return value

    def sample(value, *args, **kwargs):
        data.guided_temperature_logits.append(value.detach().cpu().clone())
        bits = original_sample(value, *args, **kwargs)
        data.filtered_logits.append(value.detach().cpu().clone())
        data.sampler_bits.append(bits.detach().cpu().clone())
        return bits

    def codes(value, label_type="int_label", *args, **kwargs):
        if label_type == "bit_label":
            data.codec_bits.append(value.detach().cpu().clone())
        return original_codes(value, label_type, *args, **kwargs)

    with patch.object(model, "get_logits", logits), patch.object(sampler_module, name, sample), \
         patch.object(lfq, "indices_to_codes", codes):
        yield data
