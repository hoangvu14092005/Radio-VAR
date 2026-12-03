# Kaggle bundle for P0

This folder prepares a small upload bundle and a Kaggle notebook for the first architecture audit (P0). It does not include datasets, checkpoints, generated images, keys, or upstream repositories. The notebook fetches only the pinned Infinity source needed by the static audit.

## Upload and run

1. From the repository root, run `python3 kaggle/p0/build_bundle.py` to refresh the code-only upload folder.
2. Upload the **contents** of `kaggle/p0/radio_var_p0_upload/` as a private Kaggle Dataset named `P0_radio`. Kaggle will expose the files already expanded under `/kaggle/input/P0_radio`.
3. Upload `kaggle/p0/01_p0_audit.ipynb` as a Kaggle Notebook and add `P0_radio` as an input.
4. Turn **Internet** on in Notebook settings. The notebook fetches the Infinity commit pinned in `manifests/upstream_revisions.json`.
5. Run the notebook top to bottom. It performs the environment preflight, runs the source-only P0 audit, and saves the receipts under `/kaggle/working/kmbc_p0_results`.
6. Download `kmbc_p0_results.zip` from the notebook output and keep it with the run's environment information.

## P0 runtime audit

The first pass is source-only and does not need model weights or a GPU. It writes `source_shapes.json` and a receipt that explicitly says `runtime_shapes: false`.

To continue P0 with a real Infinity inference, edit the runtime cell in the notebook:

- Set `FETCH_CHECKPOINTS = True` to download and SHA-256 verify the pinned model, VAE, and T5 files. The checkpoint manifest totals about 21.8 GB. Kaggle Internet must be enabled, and the notebook must have enough disk space.
- Set `RUN_P0_RUNTIME = True` only on a GPU that passes the notebook's CUDA and bfloat16 checks. This runs the one-prompt official/instrumented smoke and writes runtime shapes, candidate LoRA modules, the generated image, and logs.

The two flags default to `False`; the notebook will not start a large checkpoint download or GPU inference without you changing them. This bundle runs P0 only. It does not run feasibility, feature calibration, training, M1/M2, or full research.

## Files

- `01_p0_audit.ipynb` — Kaggle notebook for source audit, optional runtime audit, and output packaging.
- `build_bundle.py` — creates a code-only upload ZIP from this checkout.
- `radio_var_p0_upload/` — expanded, code-only Dataset folder; upload its contents to Kaggle.
