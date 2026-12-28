"""Canonical 32-bit Keyed Cross-Scale BSQ Operator, Reader, and Dual M1/M2 Evaluation Protocol.

Implements:
1. Bit-for-bit identical `SPEC_A` (`key_seed=20261220`) & `SPEC_B` (`key_seed=99991220`) and `UnifiedPhiReader`
   from Run 4 (`15_radio_var_m1_run4_twophase_antishortcut_colab_v2.ipynb`).
2. Mentor's multi-size coordinate-aggregation `>= 24/32` bit protocol (`aggregate_detection`, 100 disjoint
   partitions, `seed=20261029`, empirical TPR & FPR vs clean student null, theoretical binomial null FPR)
   from `tungserver99/Malicious_quantization/sd21_janus/protocol.py`.
3. Continuous z-score & BitMark-compatible evaluation (`AUROC`, `TPR@1%FPR` at `k=1, 16, 32`, `BA_k*`,
   `Weakest_Bit`, `Neg_Bits`, `KeyB_FPR`) plus paired visual quality (`PSNR`, `LPIPS`, `|ΔBY|`, `|Ct-1|`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

KEY_A_SEED_DEFAULT = 20261220
KEY_B_SEED_DEFAULT = 99991220
GROUPING_SEED_DEFAULT = 20261029

# Infinity-2B 1M (1024x1024, 1:1) canonical 13-scale schedule
INFINITY_1M_SCALE_SCHEDULE: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1),
    (1, 2, 2),
    (1, 4, 4),
    (1, 6, 6),
    (1, 8, 8),
    (1, 12, 12),
    (1, 16, 16),
    (1, 20, 20),
    (1, 24, 24),
    (1, 32, 32),
    (1, 40, 40),
    (1, 48, 48),
    (1, 64, 64),
)


def build_scale_offsets(
    scale_schedule: Sequence[tuple[int, int, int]] = INFINITY_1M_SCALE_SCHEDULE,
) -> tuple[list[tuple[int, int, int, int]], int]:
    """Return `[(start, end, h, w), ...]` and `total_tokens` (`10521` for 1M 1:1)."""
    offsets: list[tuple[int, int, int, int]] = []
    cur = 0
    for (_, h, w) in scale_schedule:
        offsets.append((cur, cur + h * w, int(h), int(w)))
        cur += int(h) * int(w)
    return offsets, cur


def get_core_7_pairs(phase_mode: str = "phase1_from_base") -> list[tuple[int, int, str, float]]:
    """Return the 7 core cross-scale/identity pairs in strict RNG-preserving order."""
    w_s6 = 0.90 if str(phase_mode).startswith("phase1") else 0.75
    return [
        (6, 6, "identity", w_s6),
        (8, 8, "identity", 0.85),
        (10, 10, "identity", 0.50),
        (5, 8, "nearest", 1.00),
        (6, 8, "bilinear", 1.30),
        (6, 9, "nearest", 1.30),
        (7, 10, "nearest", 1.10),
    ]


def pair_key(sc: int, sf: int, interp: str) -> str:
    return f"s{int(sc)}->s{int(sf)}_{interp}"


def make_keyed_spec(
    pairs: Sequence[tuple[int, int, str, float]] | None = None,
    key_seed: int = KEY_A_SEED_DEFAULT,
) -> dict[str, dict[str, Any]]:
    """Deterministically generate `perm` (derangement of 0..31) and balanced `signs` (+/-1)."""
    if pairs is None:
        pairs = get_core_7_pairs("phase2_refine")
    rng = np.random.default_rng(int(key_seed))
    spec: dict[str, dict[str, Any]] = {}
    base_signs = rng.permutation(np.array([1.0] * 16 + [-1.0] * 16, dtype=np.float32))
    for (sc, sf, interp, w_loss) in pairs:
        pk = pair_key(sc, sf, interp)
        while True:
            perm = rng.permutation(32).astype(np.int64)
            if np.all(perm != np.arange(32)):
                break
        spec[pk] = {
            "sc": int(sc),
            "sf": int(sf),
            "interp": str(interp),
            "w_loss": float(w_loss),
            "perm": perm,
            "signs": base_signs.copy(),
        }
    return spec


def build_coarse_heavy_w_read(spec: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    """Fixed read weights matching `cal600` (`tau_1% = 0.924`) across v3, Run 2, Run 3, and Run 4."""
    preferred = {
        "s6->s6_identity": 1.5,
        "s8->s8_identity": 1.0,
        "s10->s10_identity": 0.3,
        "s5->s8_nearest": 1.0,
        "s6->s8_bilinear": 1.4,
        "s6->s9_nearest": 1.3,
        "s7->s10_nearest": 0.6,
    }
    return {pk: float(preferred.get(pk, cfg["w_loss"])) for pk, cfg in spec.items()}


def pil_to_vae_tensor(pil_img: Image.Image, target_hw: tuple[int, int] = (1024, 1024)) -> torch.Tensor:
    """Convert any RGB PIL image to `[-1, 1]` FP32 `[3, H, W]` with LANCZOS resize to `1024x1024`."""
    im = pil_img.convert("RGB")
    if im.size != (target_hw[1], target_hw[0]):
        im = im.resize((target_hw[1], target_hw[0]), resample=Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


@torch.no_grad()
def vae_encode_bit_indices(
    vae: Any,
    img_b3hw: torch.Tensor,
    scale_schedule: Sequence[tuple[int, int, int]] = INFINITY_1M_SCALE_SCHEDULE,
) -> tuple[Sequence[torch.Tensor], Any]:
    """Encode `[-1, 1]` image tensor in strict FP32 to match `cal600` calibration bit-for-bit."""
    raw = vae.encode_for_raw_features(img_b3hw.float(), scale_schedule=scale_schedule)
    h = raw[0] if isinstance(raw, (tuple, list)) else raw
    h_in = h.unsqueeze(2) if (h.ndim == 4 and getattr(vae.quantizer, "detail_scale_min_tokens", -1) != 0) else h
    try:
        q_out = vae.quantizer(h_in, scale_schedule=scale_schedule)
    except Exception:
        q_out = vae.quantizer(h.unsqueeze(2) if h.ndim == 4 else h.squeeze(2), scale_schedule=scale_schedule)
    bit_list = None
    if isinstance(q_out, (tuple, list)):
        for item in q_out:
            if isinstance(item, (list, tuple)) and len(item) == len(scale_schedule):
                if isinstance(item[-1], torch.Tensor) and item[-1].shape[-1] == 32:
                    bit_list = item
                    break
    if bit_list is None:
        raise RuntimeError("Could not locate all_bit_indices in vae.quantizer output")
    return bit_list, q_out


def compute_phi_from_pm1_maps(
    pm1_maps: Mapping[int, torch.Tensor],
    spec: Mapping[str, Mapping[str, Any]],
    detach_parent: bool = False,
    spatial_demean: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute 32-D cross-scale/intra-scale feature vectors `Phi(x)`.

    - `spatial_demean=False` during Reader calibration & evaluation (`RDR_A` / `RDR_B` standard).
    - `spatial_demean=True` during training (Zero-Mean Spatial Covariance: zero gradient to DC color tint).
    """
    out: dict[str, torch.Tensor] = {}
    for pk, cfg in spec.items():
        sc, sf, interp = int(cfg["sc"]), int(cfg["sf"]), str(cfg["interp"])
        b_c = pm1_maps[sc].detach() if (detach_parent and sc < sf) else pm1_maps[sc]
        b_f = pm1_maps[sf]
        perm_t = torch.as_tensor(cfg["perm"], device=b_f.device, dtype=torch.long)
        b_f_perm = b_f.index_select(1, perm_t)
        if sc == sf or interp == "identity":
            p_c = b_c
        elif interp == "nearest":
            p_c = F.interpolate(b_c, size=(b_f.shape[2], b_f.shape[3]), mode="nearest")
        elif interp == "bilinear":
            p_c = F.interpolate(b_c, size=(b_f.shape[2], b_f.shape[3]), mode="bilinear", align_corners=False)
        else:
            raise ValueError(f"Unsupported interpolation mode: {interp}")
        if spatial_demean:
            p_c = p_c - p_c.mean(dim=(2, 3), keepdim=True)
            b_f_perm = b_f_perm - b_f_perm.mean(dim=(2, 3), keepdim=True)
        out[pk] = (p_c * b_f_perm).mean(dim=(2, 3)).squeeze(0)
    return out


def extract_phi_from_bit_list(
    idx_bl_list: Sequence[torch.Tensor],
    spec: Mapping[str, Mapping[str, Any]],
    scale_schedule: Sequence[tuple[int, int, int]] = INFINITY_1M_SCALE_SCHEDULE,
    device: torch.device | str | None = None,
) -> dict[str, np.ndarray] | None:
    """Extract raw `spatial_demean=False` `Phi` dictionary from 13-scale BSQ bit list."""
    needed = sorted({int(cfg["sc"]) for cfg in spec.values()} | {int(cfg["sf"]) for cfg in spec.values()})
    pm1_maps: dict[int, torch.Tensor] = {}
    for s in needed:
        _, h, w = scale_schedule[s]
        bits = idx_bl_list[s].float()
        if device is not None:
            bits = bits.to(device)
        if bits.numel() != h * w * 32:
            return None
        bits = bits.reshape(1, h, w, 32)
        pm1 = bits if float(bits.min().item()) < -0.5 else (bits * 2.0 - 1.0)
        pm1_maps[s] = pm1.permute(0, 3, 1, 2).contiguous()
    phi_t = compute_phi_from_pm1_maps(pm1_maps, spec, detach_parent=False, spatial_demean=False)
    return {pk: v.detach().cpu().numpy().astype(np.float64) for pk, v in phi_t.items()}


@torch.inference_mode()
def extract_phi_from_pil(
    vae: Any,
    pil_img: Image.Image,
    spec: Mapping[str, Mapping[str, Any]],
    device: torch.device | str = "cuda",
    scale_schedule: Sequence[tuple[int, int, int]] = INFINITY_1M_SCALE_SCHEDULE,
) -> dict[str, np.ndarray]:
    x = pil_to_vae_tensor(pil_img).unsqueeze(0).to(device)
    idx_bl_list, _ = vae_encode_bit_indices(vae, x, scale_schedule=scale_schedule)
    phi = extract_phi_from_bit_list(idx_bl_list, spec, scale_schedule=scale_schedule, device=device)
    if phi is None:
        raise RuntimeError("Bit tensor shape mismatch during extract_phi_from_pil")
    return phi


class UnifiedPhiReader:
    """Frozen calibrated cross-scale BSQ covariance reader (`cal600` compatible)."""

    def __init__(
        self,
        spec: Mapping[str, Mapping[str, Any]],
        read_weights: Mapping[str, float] | None = None,
        center_per_image: bool = False,
    ) -> None:
        self.spec: dict[str, dict[str, Any]] = {
            pk: {
                "sc": int(cfg["sc"]),
                "sf": int(cfg["sf"]),
                "interp": str(cfg["interp"]),
                "w_loss": float(cfg["w_loss"]),
                "perm": np.asarray(cfg["perm"], dtype=np.int64).copy(),
                "signs": np.asarray(cfg["signs"], dtype=np.float32).copy(),
            }
            for pk, cfg in spec.items()
        }
        self.center_per_image = bool(center_per_image)
        self.mu_d: dict[str, np.ndarray] = {}
        self.sd_d: dict[str, np.ndarray] = {}
        self.s_mu: dict[str, float] = {}
        self.s_sd: dict[str, float] = {}
        self.pair_weights: dict[str, float] = {
            pk: float(read_weights[pk]) if (read_weights and pk in read_weights) else float(cfg["w_loss"])
            for pk, cfg in self.spec.items()
        }
        self.tau_1pct: float = 1.645
        self.calibrated: bool = False

    def _preprocess_vec(self, f_vec: Sequence[float] | np.ndarray) -> np.ndarray:
        v = np.asarray(f_vec, dtype=np.float64)
        return (v - v.mean()) if self.center_per_image else v

    def fit_null(self, clean_phi_list: Sequence[Mapping[str, Sequence[float] | np.ndarray]]) -> "UnifiedPhiReader":
        if len(clean_phi_list) < 2:
            raise ValueError("Need at least 2 calibration samples to fit UnifiedPhiReader")
        for pk in self.spec.keys():
            mat = np.stack([self._preprocess_vec(d[pk]) for d in clean_phi_list], axis=0)
            mu = mat.mean(axis=0)
            sd = np.maximum(mat.std(axis=0, ddof=1), 1e-8)
            self.mu_d[pk], self.sd_d[pk] = mu, sd
            signs = self.spec[pk]["signs"].astype(np.float64)
            w = signs / np.linalg.norm(signs)
            raw_s = ((mat - mu) / sd) @ w
            self.s_mu[pk] = float(raw_s.mean())
            self.s_sd[pk] = float(max(raw_s.std(ddof=1), 1e-8))
        self.calibrated = True
        z_null = np.asarray([self.score(d)["z"] for d in clean_phi_list], dtype=np.float64)
        n_null = len(z_null)
        k_ord = min(int(math.ceil((n_null + 1) * 0.99)), n_null)
        self.tau_1pct = float(np.partition(z_null, k_ord - 1)[k_ord - 1])
        return self

    def score(
        self,
        phi_dict: Mapping[str, Sequence[float] | np.ndarray],
        w_override: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        if not self.calibrated:
            raise RuntimeError("UnifiedPhiReader must be calibrated or loaded before scoring")
        weights_map = w_override if w_override is not None else self.pair_weights
        z_by_pair: dict[str, float] = {}
        per_dim_signed: dict[str, np.ndarray] = {}
        per_dim_unsigned: dict[str, np.ndarray] = {}
        active_pks: list[str] = []
        active_ws: list[float] = []
        w_sum, z_acc = 0.0, 0.0
        for pk, cfg in self.spec.items():
            f = self._preprocess_vec(phi_dict[pk])
            f_norm = (f - self.mu_d[pk]) / self.sd_d[pk]
            signs = cfg["signs"].astype(np.float64)
            w = signs / np.linalg.norm(signs)
            z_p = (float(f_norm @ w) - self.s_mu[pk]) / self.s_sd[pk]
            z_by_pair[pk] = z_p
            per_dim_signed[pk] = signs * f_norm
            per_dim_unsigned[pk] = f_norm
            wp = float(weights_map.get(pk, 0.0))
            if wp > 0.0:
                z_acc += wp * z_p
                w_sum += wp
                active_pks.append(pk)
                active_ws.append(wp)
        vec_32 = np.average(np.stack([per_dim_signed[pk] for pk in active_pks], axis=0), axis=0, weights=active_ws)
        coord_32 = np.average(np.stack([per_dim_unsigned[pk] for pk in active_pks], axis=0), axis=0, weights=active_ws)
        return {
            "z": float(z_acc / max(w_sum, 1e-8)),
            "z_by_pair": z_by_pair,
            "vec_32": vec_32,
            "coord_32": coord_32,
            "ba_1": float((vec_32 > 0).mean()),
        }

    @property
    def base_signs(self) -> np.ndarray:
        """Shared 32-bit sign key (`+/-1`) across the 7 pairs."""
        first_pk = next(iter(self.spec))
        return self.spec[first_pk]["signs"].astype(np.int64)

    def save(self, path: str | Path) -> None:
        payload = {
            "spec": {
                pk: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cfg.items()}
                for pk, cfg in self.spec.items()
            },
            "center_per_image": self.center_per_image,
            "mu_d": {k: v.tolist() for k, v in self.mu_d.items()},
            "sd_d": {k: v.tolist() for k, v in self.sd_d.items()},
            "s_mu": self.s_mu,
            "s_sd": self.s_sd,
            "pair_weights": self.pair_weights,
            "tau_1pct": self.tau_1pct,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "UnifiedPhiReader":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        spec = {
            pk: {
                "sc": int(c["sc"]),
                "sf": int(c["sf"]),
                "interp": str(c["interp"]),
                "w_loss": float(c["w_loss"]),
                "perm": np.array(c["perm"], dtype=np.int64),
                "signs": np.array(c["signs"], dtype=np.float32),
            }
            for pk, c in data["spec"].items()
        }
        obj = cls(spec, center_per_image=data.get("center_per_image", False))
        obj.mu_d = {k: np.array(v, dtype=np.float64) for k, v in data["mu_d"].items()}
        obj.sd_d = {k: np.array(v, dtype=np.float64) for k, v in data["sd_d"].items()}
        obj.s_mu = {k: float(v) for k, v in data["s_mu"].items()}
        obj.s_sd = {k: float(v) for k, v in data["s_sd"].items()}
        obj.pair_weights = {k: float(v) for k, v in data["pair_weights"].items()}
        obj.tau_1pct = float(data["tau_1pct"])
        obj.calibrated = True
        return obj


# ==============================================================================
# DUAL EVALUATION PROTOCOL (Mentor `Malicious_quantization` + Continuous/BitMark)
# ==============================================================================


def theoretical_null_fpr_bits(num_bits: int = 32, threshold_bits: int = 24) -> float:
    """Exact symmetric Binomial(32, 0.5) tail `P(X >= 24) = 0.0035002239...` (~0.35%)."""
    return float(sum(math.comb(num_bits, k) for k in range(threshold_bits, num_bits + 1)) / (2 ** num_bits))


def aggregate_detection(
    coordinates: np.ndarray | Sequence[Sequence[float]],
    signs: np.ndarray | Sequence[int],
    sizes: Sequence[int] = (1, 16, 32, 64, 128, 256, 512),
    null: np.ndarray | Sequence[Sequence[float]] | None = None,
    repeats: int = 100,
    seed: int = GROUPING_SEED_DEFAULT,
    threshold_bits: int = 24,
) -> list[dict[str, Any]]:
    """Exact multi-size disjoint-partition `>= 24/32` detection from `Malicious_quantization/sd21_janus/protocol.py`.

    - To evaluate raw `coord_32` from `UnifiedPhiReader.score`, pass `signs = reader.base_signs`.
    - To evaluate pre-signed `vec_32`, pass `signs = np.ones(32, dtype=np.int64)`.
    """
    q = np.asarray(coordinates, dtype=np.float64)
    key = np.sign(np.asarray(signs)).astype(np.int64)
    if q.ndim != 2 or q.shape[1] != 32 or key.shape != (32,) or not np.isfinite(q).all() or not np.isin(key, [-1, 1]).all():
        raise ValueError("Invalid coordinates (expected [N, 32] finite) or key (expected [32] in {-1, +1})")
    null_arr: np.ndarray | None = None
    if null is not None:
        null_arr = np.asarray(null, dtype=np.float64)
        if null_arr.shape != q.shape or not np.isfinite(null_arr).all():
            raise ValueError("Invalid null coordinates (must match coordinates shape and be finite)")

    def decode(x: np.ndarray) -> np.ndarray:
        return (np.where(x >= 0.0, 1, -1) == key).sum(axis=-1)

    rows: list[dict[str, Any]] = []
    for size in sizes:
        size_i = int(size)
        if size_i < 1 or len(q) < size_i:
            continue
        rng = np.random.default_rng(int(seed) + size_i)
        n_parts = 1 if size_i == 1 else int(repeats)
        hits: list[bool] = []
        false: list[bool] = []
        bit_accs: list[float] = []
        n_groups = len(q) // size_i
        for _ in range(n_parts):
            ids = rng.permutation(len(q))[: n_groups * size_i].reshape(-1, size_i)
            bits_ok = decode(q[ids].mean(axis=1))
            hits.extend((bits_ok >= int(threshold_bits)).tolist())
            bit_accs.extend((bits_ok / 32.0).tolist())
            if null_arr is not None:
                null_bits_ok = decode(null_arr[ids].mean(axis=1))
                false.extend((null_bits_ok >= int(threshold_bits)).tolist())
        rows.append(
            {
                "size": size_i,
                "tpr": float(np.mean(hits)),
                "fpr": float(np.mean(false)) if false else None,
                "bit_accuracy": float(np.mean(bit_accs)),
                "groups_per_partition": int(n_groups),
                "partitions": int(n_parts),
            }
        )
    return rows


def _roc_auc_rank(y_null: np.ndarray, y_pos: np.ndarray) -> float:
    """Exact Mann-Whitney U / rank-based AUROC without requiring external sklearn at import time."""
    n0, n1 = len(y_null), len(y_pos)
    if n0 == 0 or n1 == 0:
        return float("nan")
    all_v = np.concatenate([y_null, y_pos])
    order = np.argsort(all_v, kind="mergesort")
    ranks = np.empty(len(all_v), dtype=np.float64)
    i = 0
    while i < len(all_v):
        j = i + 1
        while j < len(all_v) and all_v[order[j]] == all_v[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    r_pos = ranks[n0:].sum()
    u_stat = r_pos - n1 * (n1 + 1) / 2.0
    return float(u_stat / (n0 * n1))


def eval_continuous_and_multik(
    z_wm: Sequence[float] | np.ndarray,
    z_null: Sequence[float] | np.ndarray,
    vecs_wm: Sequence[Sequence[float]] | np.ndarray,
    tau_fixed_1pct: float | None = None,
    z_key_b: Sequence[float] | np.ndarray | None = None,
    tau_key_b_1pct: float | None = None,
    ks: Sequence[int] = (16, 32, 64, 96),
    n_boot: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate continuous `z` (`AUROC`, `TPR@1%FPR` at `k=1` and `k in ks`) + 32-bit health."""
    zw = np.asarray(z_wm, dtype=np.float64)
    zn = np.asarray(z_null, dtype=np.float64)
    vw = np.asarray(vecs_wm, dtype=np.float64)
    auc = _roc_auc_rank(zn, zw)

    # Empirical 1% FPR threshold on paired clean/null samples (order-statistic)
    k_ord = min(int(math.ceil((len(zn) + 1) * 0.99)), len(zn))
    tau_emp_k1 = float(np.partition(zn, k_ord - 1)[k_ord - 1])

    mean_bits = vw.mean(axis=0)
    res: dict[str, Any] = {
        "n_wm": int(len(zw)),
        "n_null": int(len(zn)),
        "z_wm": round(float(zw.mean()), 4),
        "z_null": round(float(zn.mean()), 4),
        "delta_z": round(float(zw.mean() - zn.mean()), 4),
        "AUROC": round(float(auc), 4),
        "TPR@1%_emp_k1(%)": round(float((zw > tau_emp_k1).mean()) * 100.0, 2),
        "BA_1(%)": round(float((vw > 0).mean()) * 100.0, 2),
        "Weakest_Bit": round(float(mean_bits.min()), 4),
        "Neg_Bits(/32)": int((mean_bits <= 0.0).sum()),
    }
    if tau_fixed_1pct is not None:
        res["TPR@tau_fixed_k1(%)"] = round(float((zw > float(tau_fixed_1pct)).mean()) * 100.0, 2)
        res["Null_FPR@tau_fixed(%)"] = round(float((zn > float(tau_fixed_1pct)).mean()) * 100.0, 2)
    if z_key_b is not None and tau_key_b_1pct is not None:
        zb = np.asarray(z_key_b, dtype=np.float64)
        res["KeyB_FPR(%)"] = round(float((zb > float(tau_key_b_1pct)).mean()) * 100.0, 2)

    rng = np.random.default_rng(int(seed))
    for k in ks:
        ki = int(k)
        cl_m = rng.choice(zn, size=(n_boot, ki), replace=True).mean(axis=1)
        wm_m = rng.choice(zw, size=(n_boot, ki), replace=True).mean(axis=1)
        idx = rng.integers(0, len(vw), size=(n_boot, ki))
        bits_ok = (vw[idx].mean(axis=1) > 0).sum(axis=1)
        res[f"TPR@1%_k{ki}(%)"] = round(float((wm_m > np.quantile(cl_m, 0.99)).mean()) * 100.0, 2)
        res[f"BA_k{ki}(%)"] = round(float(bits_ok.mean() / 32.0) * 100.0, 2)
        res[f">=24/32_k{ki}(%)"] = round(float((bits_ok >= 24).mean()) * 100.0, 2)
    return res


def compute_psnr(pil_a: Image.Image, pil_b: Image.Image) -> float:
    a = np.asarray(pil_a.convert("RGB"), dtype=np.float64)
    b = np.asarray(pil_b.convert("RGB").resize(pil_a.size, Image.Resampling.BICUBIC), dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_color_contrast_audit(pil_clean: Image.Image, pil_wm: Image.Image) -> dict[str, float]:
    """Measure yellow-blue color cast (`|ΔBY|`, `P95_32`) and contrast inflation/deflation (`|Ct-1|`)."""
    c = np.asarray(pil_clean.convert("RGB"), dtype=np.float32)
    w = np.asarray(pil_wm.convert("RGB").resize(pil_clean.size, Image.Resampling.BICUBIC), dtype=np.float32)
    by_c = 0.5 * (c[..., 0] + c[..., 1]) - c[..., 2]
    by_w = 0.5 * (w[..., 0] + w[..., 1]) - w[..., 2]
    abs_global = float(abs(by_w.mean() - by_c.mean()))
    h, w_px = by_c.shape
    gh, gw = max(h // 32, 1), max(w_px // 32, 1)
    ph, pw = min(32, h), min(32, w_px)
    by_c_p = by_c[: gh * ph, : gw * pw].reshape(gh, ph, gw, pw).mean(axis=(1, 3))
    by_w_p = by_w[: gh * ph, : gw * pw].reshape(gh, ph, gw, pw).mean(axis=(1, 3))
    p95_patch = float(np.percentile(np.abs(by_w_p - by_c_p), 95))
    y_c = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
    y_w = 0.299 * w[..., 0] + 0.587 * w[..., 1] + 0.114 * w[..., 2]
    c_ratio = float((y_w.std() + 1e-5) / (y_c.std() + 1e-5))
    return {
        "abs_d_by_global": abs_global,
        "p95_d_by_patch32": p95_patch,
        "contrast_ratio": c_ratio,
        "abs_contrast_dev": float(abs(c_ratio - 1.0)),
    }


def compute_paired_lpips_psnr(
    paths_a: Sequence[str | Path],
    paths_b: Sequence[str | Path],
    eval_size: int = 512,
    batch_size: int = 4,
    device: str = "cuda",
) -> dict[str, float]:
    """Paired LPIPS (AlexNet v0.1) + PSNR at `512x512` matching `Malicious_quantization`."""
    if len(paths_a) != len(paths_b) or len(paths_a) == 0:
        raise ValueError("paths_a and paths_b must have equal non-zero length")
    use_lpips = False
    net = None
    try:
        import lpips

        net = lpips.LPIPS(net="alex", version="0.1").to(device).eval().requires_grad_(False)
        use_lpips = True
    except Exception:
        use_lpips = False

    def _load(p: str | Path) -> torch.Tensor:
        with Image.open(p) as im:
            im_rgb = im.convert("RGB").resize((eval_size, eval_size), Image.Resampling.LANCZOS)
            arr = np.array(im_rgb, copy=True, dtype=np.float32) / 127.5 - 1.0
            return torch.from_numpy(arr).permute(2, 0, 1)

    lp_vals: list[float] = []
    ps_vals: list[float] = []
    for start in range(0, len(paths_a), batch_size):
        end = min(start + batch_size, len(paths_a))
        xa = torch.stack([_load(paths_a[i]) for i in range(start, end)]).to(device)
        xb = torch.stack([_load(paths_b[i]) for i in range(start, end)]).to(device)
        with torch.inference_mode():
            mse = (xa - xb).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
            ps_vals.extend((10.0 * torch.log10(4.0 / mse)).cpu().tolist())
            if use_lpips and net is not None:
                lp_vals.extend(net(xa, xb).flatten().cpu().tolist())
    return {
        "psnr_db": float(np.mean(ps_vals)),
        "lpips_alex": float(np.mean(lp_vals)) if lp_vals else float("nan"),
    }
