# Reproduction guide

## Version and scope

The manuscript references [PCND v1.0.0](https://github.com/Adam-Bai/brain-PCND/releases/tag/v1.0.0), commit [597bfc1](https://github.com/Adam-Bai/brain-PCND/commit/597bfc1c049cd42606bc3cde88612b3d983cfd8f). That release is retained as the historical reproducibility snapshot. The main branch adds documentation and convenience tools without replacing the frozen checkpoint, historical protocols or expected results.

The executable confirmatory chain starts from the released **derived external feature table**, not raw EEG or development training. See the [historical verification record](../REPRODUCTION_VERIFICATION.md) and [release notes](../RELEASE_NOTES_v1.0.0.md).

## CPU verification

```bash
conda env create -f environment-minimal.yml
conda activate pcnd-minimal
python reproduce.py --mode audit
python reproduce.py --mode statistics
python tools/build_release_manifest.py --check
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

The integrity audit checks the frozen model source, checkpoint and feature-table hashes and expected primary result metadata. The statistics mode uses the frozen patient-level summary, reruns the primary sign-flip and bootstrap inference, sensitivities and six Holm-adjusted secondary endpoints, and verifies scientific values against the released outputs. Generated statistics CSV hashes are verified against the files; numerical values are compared at relative tolerance 1e-12, with zero absolute tolerance. Timestamps and harmless serialization differences are not scientific endpoints.

## Full external inference

Install PyTorch using the [official installation selector](https://pytorch.org/get-started/locally/) and run:

```bash
python reproduce.py --mode external
```

This reconstructs the historical directory layout in a temporary workspace, uses the exact frozen model definitions and checkpoint, and executes all 74 patients and their frozen context/query plans. The two regenerated inference outputs (44,400 repeat-level rows and 2,220 patient-summary rows) must match the historical SHA256 values before statistical verification.

The documented author-side run used an RTX 3090 (24 GB VRAM) and took approximately 154 minutes. The historical environment was Python 3.10.21, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.2, PyTorch 2.10.0+cu130 and MNE 1.12.1. Full details are in [RUNTIME_INFO.txt](../provenance/RUNTIME_INFO.txt). The full environment files are historical snapshots, not portable installation recipes. GPU kernels, TF32, library versions and CSV serialization can affect exact cross-environment reproduction; exact historical hashes are intentionally retained as the strict check. A failure to match those hashes is not by itself a demonstration of a changed scientific conclusion.

## Paper source data

```bash
python tools/export_paper_tables.py --output outputs/paper
```

Exports machine-readable Table 2 and source tables for Figures 4–5 from the existing frozen patient-level summaries. It does not regenerate the original manuscript graphics, perform a new inference run or modify any historical file.

## Exploratory controls

```bash
python tools/run_exploratory.py --output outputs/exploratory
```

The wrapper reconstructs the historical input layout in a temporary directory and runs the published robustness analysis with the frozen model and external features. It checks that all 74 expected patients are represented in each patient-level output, then copies the generated artifacts into a new output directory. This is a post-lockbox analysis and is separate from the prespecified confirmatory family. A PyTorch environment is required. The original analysis implementation is unchanged.

## Historical provenance

- [Original release README](https://github.com/Adam-Bai/brain-PCND/blob/v1.0.0/README.md) contains detailed architecture, response phenotype, ROI bridge, context plans and statistical operationalization.
- [Historical release provenance](../provenance/RELEASE_PROVENANCE.md) distinguishes original experiment artifacts from portable copies.
- [External lockbox manifest](../frozen_protocol/external/DS004080_FINAL_LOCKBOX_MANIFEST.json) documents the historical eligibility and analysis plan; [statistical operationalization](../reproduction_inputs/statistics/PREINFERENCE_STATISTICAL_OPERATIONALIZATION.json) records the fixed Monte Carlo implementation.
- [Paper artifact index](paper-artifacts.md) states which historical inputs and manuscript artifacts are not currently included.
- The release manifest on the current branch covers the current checkout. The v1.0.0 tag retains its own original manifest. Historical freeze seals and the original checksum list are not regenerated.

The published verification record documents author-side inference and statistical reruns. It is not evidence of independent raw-EEG reproduction.
