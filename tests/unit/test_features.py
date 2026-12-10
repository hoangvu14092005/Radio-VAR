import pytest
import torch

from kmbc.adapters.infinity_codec import codec_to_prediction, pack_msb, prediction_to_codec, unpack_msb
from kmbc.features.feature_bank import FeatureBank
from kmbc.evaluation.scale_audit import raw_feature_provenance
from kmbc.reader.key_manager import hkdf, keyed_order
from kmbc.reader.soft_reader import bit_probability


def test_exact_feature_values_and_no_spatial_wrap():
    bits = torch.tensor([[[[0, 0], [0, 1], [1, 1]]]])
    bank = FeatureBank(("F0", "F3", "F4"), cyclic=False)
    measured = bank.extract([bits])[0]
    assert measured.names == ("mean:0", "mean:1", "intra:0,1", "spatial:0", "spatial:1", "green:01,10")
    torch.testing.assert_close(measured.values, torch.tensor([[-1/3, 1/3, 1/3, 0, 0, 1/5]]))
    degenerate = bank.extract([bits[:, :, :1]])[0]
    assert degenerate.invalid == ("spatial:0", "spatial:1")
    assert "spatial:0" not in degenerate.names


def test_batch_independence_and_centered_statistic():
    bits = torch.randint(0, 2, (8, 2, 3, 4), generator=torch.Generator().manual_seed(5))
    bank = FeatureBank(("F0", "F3"), centered=True)
    result = bank.extract([bits])[0]
    assert "cov:0,1" in result.names
    for i in range(len(bits)):
        assert torch.equal(bank.extract([bits[i:i + 1]])[0].values, result.values[i:i + 1])


@pytest.mark.parametrize(("cyclic", "pair_count"), [(False, 31), (True, 32)])
def test_raw_feature_provenance_records_grid_mapping_and_signed_input(cyclic, pair_count):
    bits = torch.zeros((2, 2, 3, 32), dtype=torch.uint8)
    bits[..., ::2] = 1
    report = raw_feature_provenance(
        [bits], source="synthetic test fixture", groups=("F3",), cyclic=cyclic,
    )
    scale = report["scales"][0]
    assert scale["binary_code"]["shape"] == [2, 2, 3, 32]
    assert scale["binary_code"]["dtype"] == "uint8"
    assert scale["binary_code"]["observed_values"] == [0, 1]
    assert scale["feature_tensor"]["shape"] == [2, 2, 3, 32]
    assert scale["feature_tensor"]["dtype"] == "float32"
    assert scale["feature_tensor"]["used_by"] == ["Intra", "Spatial"]
    assert scale["intra"]["pair_count"] == pair_count
    assert scale["spatial"]["horizontal_pairs_per_image"] == 4
    assert scale["spatial"]["vertical_pairs_per_image"] == 3
    assert scale["spatial"]["total_pairs_in_batch"] == 14
    with pytest.raises(ValueError, match="observed codec grids"):
        raw_feature_provenance([bits.flatten(1, 2)], source="synthetic test fixture")


def test_conditional_soft_determinism_and_finite_gradient():
    bank = FeatureBank(("F0", "F3", "F4", "F5"))
    torch.manual_seed(3)
    first = torch.randint(0, 2, (3, 1, 1, 4))
    second = torch.randint(0, 2, (3, 2, 4, 4))
    for hard, soft in zip(bank.extract([first, second]),
                          bank.extract([first, second], soft=True, fixed_prefix=[first, second])):
        assert torch.equal(hard.values, soft.values)
    logits = torch.randn(3, 2, 4, 4, 2, requires_grad=True)
    probability = bit_probability(logits, .75)
    with pytest.raises(ValueError, match="hard prefixes"):
        bank.extract([first, probability], soft=True)
    objective = bank.extract([first, probability], soft=True, fixed_prefix=[first, second])[1].values.sum()
    objective.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert torch.allclose(probability, torch.sigmoid((logits[..., 1] - logits[..., 0]) / .75))


def test_patchify_order_and_msb_roundtrip():
    bits = torch.arange(1 * 4 * 6 * 3).reshape(1, 4, 6, 3)
    patch = codec_to_prediction(bits, True)
    assert patch.shape == (1, 6, 12)
    assert patch[0, 0].tolist() == [0, 3, 18, 21, 1, 4, 19, 22, 2, 5, 20, 23]
    assert torch.equal(prediction_to_codec(patch, 2, 3, True), bits)
    plain = codec_to_prediction(bits, False)
    assert torch.equal(prediction_to_codec(plain, 4, 6, False), bits)
    ints = torch.tensor([0, 1, 9, (1 << 32) - 1])
    assert unpack_msb(ints[2:3], 4).tolist() == [[1, 0, 0, 1]]
    assert torch.equal(pack_msb(unpack_msb(ints, 32)), ints)


def test_hkdf_matches_rfc5869_case_1_and_pair_order_is_keyed():
    key = bytes.fromhex("0b" * 22)
    salt = bytes(range(13))
    info = bytes(range(0xf0, 0xfa))
    assert hkdf(key, info, 42, salt=salt).hex() == (
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865")
    a, b = keyed_order(b"public fixture a", 17), keyed_order(b"public fixture b", 17)
    assert a == keyed_order(b"public fixture a", 17) and a != b
    assert sorted(a) == list(range(17))
