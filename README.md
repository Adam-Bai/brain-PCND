# PCND

**Reconstructing Patient-Specific Intracranial Stimulation Response Maps from Sparse Observations**

Single-pulse intracranial electrical stimulation samples the response organization of an individual's implanted neural system. PCND investigates whether a small set of measured stimulation responses provides information about responses at the remaining implanted stimulation sites.

[Versioned reproducibility release (v1.0.0)](https://github.com/Adam-Bai/brain-PCND/releases/tag/v1.0.0) · [Reproduction guide](docs/reproduction.md) · [Paper results and figure data](docs/paper-artifacts.md)

## Study design

| | Development | Frozen external evaluation |
|---|---:|---:|
| Dataset | [HAPwave](https://openneuro.org/datasets/ds004696) | [RESPect](https://openneuro.org/datasets/ds004080) |
| Patients | 8 | 74 |
| Usable stimulation sites | 347 | 4,135 |
| Recording context | Primarily SEEG | Predominantly ECoG |

The external cohort contains 290,758 stimulation–recording response pairs. The primary analysis uses ten measured stimulation sites per patient and evaluates the remaining eligible sites, averaging 20 fixed context selections within each patient.

PCND combines a population anatomical prediction, patient-wide response calibration, recording-contact susceptibility and stimulation-specific relational correction. A within-contact permutation tests the contribution of correct stimulation–response correspondence while retaining the same residual values and lower-order predictions.

## Main results

| Late response, 10 measured sites | Mean patient-level Spearman correlation |
|---|---:|
| Population prediction | 0.2295 |
| Recording-contact model | 0.2811 |
| Permuted relational control | 0.2737 |
| Preserved correspondence | **0.3110** |

**Paired gain: +0.0373 (95% patient-bootstrap CI 0.0313–0.0436); 71 of 74 patients improved.**

| Observed stimulation sites | Mean paired gain | Patients improved |
|---:|---:|---:|
| 3 | +0.0269 | 72/74 |
| 5 | +0.0344 | 70/74 |
| 10 | +0.0373 | 71/74 |

These results establish the predictive value of stimulation-site assignment for sparse perturbational mapping. In post-lockbox exploratory analyses, ROI-matched and ROI/distance-matched permutations attenuated the gain to 0.00575 and 0.00448, respectively, indicating substantial anatomy-related structure.

See [primary result](expected_outputs/PRIMARY_EXTERNAL_RESULT.json), [patient-level effects](expected_outputs/PRIMARY_PATIENT_DELTAS.csv) and [secondary endpoints](expected_outputs/SECONDARY_FAMILY_RESULTS.csv).

## Quick start

The public executable workflow starts from the released derived external features. CPU verification reproduces the primary and secondary statistics; full inference uses the frozen checkpoint.

```bash
git clone https://github.com/Adam-Bai/brain-PCND.git
cd brain-PCND
conda env create -f environment-minimal.yml
conda activate pcnd-minimal
python reproduce.py --mode audit
python reproduce.py --mode statistics
```

For full external inference, install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) and run:

```bash
python reproduce.py --mode external
```

See the [reproduction guide](docs/reproduction.md) for the historical GPU environment, verification scope, exploratory analyses and the distinction between the public release and current documentation.

## Paper results

Generate source tables for the primary endpoint, secondary endpoints and the patient-level results in Figures 4–5:

```bash
python tools/export_paper_tables.py
```

Run the post-lockbox exploratory correspondence controls (PyTorch required):

```bash
python tools/run_exploratory.py
```

See the [paper artifact index](docs/paper-artifacts.md) for available source data and remaining dependencies.

## Repository

| Path | Contents |
|---|---|
| [frozen_protocol/](frozen_protocol/) | Development, external evaluation and anatomical protocol records |
| [frozen_source/](frozen_source/) | Historical model, training, inference and statistics source |
| [checkpoints/](checkpoints/) | Frozen deployment model |
| [reproduction_inputs/](reproduction_inputs/) | External features and patient/repeat-level metrics |
| [expected_outputs/](expected_outputs/) | Primary and secondary statistical results |
| [pcnd/](pcnd/) | Research code organized by component |
| [exploratory/](exploratory/) | Post-lockbox robustness analysis |
| [provenance/](provenance/) | Historical and release integrity records |

## Data, code and citation

Raw electrophysiological recordings are available from the original OpenNeuro datasets: [HAPwave ds004696](https://openneuro.org/datasets/ds004696) and [RESPect ds004080](https://openneuro.org/datasets/ds004080).

For the frozen reproducibility materials, cite [PCND v1.0.0](https://github.com/Adam-Bai/brain-PCND/releases/tag/v1.0.0) and the associated manuscript when available. Software citation metadata is provided in [CITATION.cff](CITATION.cff). Software is [Apache-2.0](LICENSE); checkpoint and derived-data terms are described in [DATA_AND_WEIGHTS_NOTICE.md](DATA_AND_WEIGHTS_NOTICE.md).
