"""Sample complete upstream prefixes for the experimental exposure-bias ablation."""


def sample_prefix(runtime, prompt: str, seed: int):
    _, trace, _ = runtime.generate(prompt, seed)
    return trace.codec_bits
