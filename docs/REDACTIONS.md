# Redactions

This package was prepared for double-blind review from a private research repository by a
packaging script. The script applied the following changes and nothing else:

1. Absolute paths of the machines that ran the campaigns were replaced by package-relative paths
   in manifests, receipts, logs and guides; Windows separators were made portable.
2. User names, the authors' names and e-mail addresses, and folder names of the private repository
   were removed. Wording that named people or tools by role (repository owner, coding assistants)
   was neutralized.
3. The saved campaigns were moved to `results/`; guides were adjusted to this layout and commands
   that call scripts outside the package were removed.
4. Every hash receipt (`artifact_hashes.json`, `receipts.json`, the summary manifests and report
   provenance files) was recomputed over the shipped files, because the sanitized manifests differ
   from the originals and per-run state arrays are not shipped.

Frozen protocols and code snapshots are otherwise verbatim. Data files (`.csv`, `.npz`) are byte-identical
to the originals; the recorded digests of every shipped data file were unchanged by step 4.

## Snapshot files whose recorded digest was updated

- `results/many_worker_real_20260913_pilot_v1/sources/MANY_WORKER_EXPERIMENT_CONTRACT.md` (digest recorded in `results/many_worker_real_20260913_pilot_v1/manifest.json`)
- `results/many_worker_synthetic_20260913_pilot_v1/sources/MANY_WORKER_EXPERIMENT_CONTRACT.md` (digest recorded in `results/many_worker_synthetic_20260913_pilot_v1/manifest.json`)
- `results/original_baselines_largeq_20260916_main_v1/sources/docs/BASELINE_RULES.md` (digest recorded in `results/original_baselines_largeq_20260916_main_v1/manifest.json`)
- `results/original_baselines_powerlaw_20260916_main_v1_k1000/sources/docs/BASELINE_RULES.md` (digest recorded in `results/original_baselines_powerlaw_20260916_main_v1_k1000/manifest.json`)
- `results/original_baselines_powerlaw_20260916_main_v1_k250/sources/docs/BASELINE_RULES.md` (digest recorded in `results/original_baselines_powerlaw_20260916_main_v1_k250/manifest.json`)
- `results/original_baselines_powerlaw_20260916_main_v1_k4000/sources/docs/BASELINE_RULES.md` (digest recorded in `results/original_baselines_powerlaw_20260916_main_v1_k4000/manifest.json`)
- `results/original_baselines_real_20260916_main_v1/sources/docs/BASELINE_RULES.md` (digest recorded in `results/original_baselines_real_20260916_main_v1/manifest.json`)

## Frozen protocols that differ from the originals by a wording redaction

- `protocols/MANY_WORKER_EXPERIMENT_CONTRACT.md`
