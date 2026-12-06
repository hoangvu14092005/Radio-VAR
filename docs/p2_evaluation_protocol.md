# Phase 2 acceptance protocol

Status before CUDA scoring: preregistered. The Word specification supplies qualitative criteria. The numerical criteria below operationalize them for a screening run with 100 held-out evaluation images per transform.

## Scoring and held-out roles

- Use 32 normalization records, 100 calibration records and 100 evaluation records. All three roles must have distinct prompts and seeds. Group clean and marked variants by ledger ID.
- For each component, transform and dimension, standardize with the clean normalization sample median and sample standard deviation, floored by the configuration's `min_std`. Average the standardized components for the configuration. Compute all numerical metrics in CUDA float64.
- Score each marked image with the true key and each of five wrong keys. Score the matching clean image with the true key. Use all individual wrong-key scores in the pooled descriptive AUROC. Also compute AUROC separately against each null group. AUROC counts ties as one half.
- Derive clean-only cutoffs on the 100 calibration images using the 99th order statistic in ascending order. Count detections strictly above the cutoff. For the fixed cutoff use calibration images without attack, and score every attacked image using the no-attack normalization statistics. For the transform-specific cutoff use calibration images with the corresponding attack. Report held-out FPR and TPR for both. A nominal 1% calibration target does not establish 1% deployment FPR with 100 samples.
- Report empirical upper-tail p-values against transform-matched, independent clean calibration scores using `(1 + count(null >= score))/(1 + n_null)`. Wrong-key scores provide a separate held-out descriptive null. No independent-event interpretation or significance claim.
- Compute 32-dimensional balance on the mean of paired marked-minus-clean shifts aligned to the true key. Report population standard deviation across the 32 dimensions and the sum of the two largest absolute mean shifts divided by the sum over all 32 dimensions. An all-zero shift fails balance. Pearson correlation compares dimensionwise mean paired shift with the normalization agreement vector. Undefined correlation is recorded as missing.
- Use equal weights as the baseline. Rescore the same images with agreement weights to isolate the scoring effect. Average agreement equally over the distinct scales represented by each configuration. Divide by its mean, then use a shared additive offset with clipping to [0.85, 1.15] to attain mean 1. Compute bit matches with strict positive key-aligned standardized coordinates. Positive weighting preserves bit matches.

## Acceptance and selection

A weighting mode must pass both gates on all six transforms (clean, JPEG, resize, crop, blur and noise):

1. Pooled AUROC and both null-specific AUROCs ≥ 0.80. TPR at the transform-specific cutoff ≥ 0.50 and no more than 0.20 below clean TPR. Held-out clean FPR at the transform-specific cutoff ≤ 0.05.
2. Mean paired shift > 0, top-two share ≤ 0.20 and weakest dimension ≥ −0.25 times mean paired shift.

Accept agreement weighting only when it passes both gates and improves worst-transform TPR by ≥ 0.05 or lowers worst-transform top-two share by ≥ 0.02. Under every transform, it may lose at most 0.02 TPR, 0.01 pooled AUROC or 0.02 top-two share relative to uniform scoring, and the mean paired shift must stay within 15% of the uniform magnitude. A uniform mean of zero permits only zero difference. Otherwise keep eligible uniform scoring. Rank eligible configurations by descending worst-transform TPR, descending worst-transform pooled AUROC, ascending worst-transform top-two share, then lexical configuration ID. An incomplete configuration matrix yields no selection. If the full matrix has no eligible configuration, record no winner and report the descriptive leader by the same ranking among all runs.

The result is a screening recommendation for the observed cohort. It does not authorize Bridge or Reader training. Public aggregate files contain no keys or row-level signed vectors. Keep the detailed Parquet and private inputs in controlled storage.
