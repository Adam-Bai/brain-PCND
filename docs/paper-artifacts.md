# Paper results and artifact index

Manuscript: *Reconstructing Patient-Specific Intracranial Stimulation Response Maps from Sparse Observations*.

## Main results

| Manuscript item | Public artifact or reproduction entry | Scope |
|---|---|---|
| Table 1 | [Development deployment manifest](../frozen_protocol/development/ALL8_DEPLOYMENT_MANIFEST.json), [external lockbox manifest](../frozen_protocol/external/DS004080_FINAL_LOCKBOX_MANIFEST.json), [external eligibility](../frozen_protocol/external/subject_strict_eligibility.csv) and upstream OpenNeuro metadata | Cohort and protocol sources; original formatted table not included |
| Table 2 | [Primary JSON](../expected_outputs/PRIMARY_EXTERNAL_RESULT.json), [secondary CSV](../expected_outputs/SECONDARY_FAMILY_RESULTS.csv) | All primary and six secondary effects |
| Figure 1 | [Response extraction code](../pcnd/response/extract_external_response.py), external features and upstream raw recordings | Original waveform/figure assembly not included |
| Figure 2 | [Frozen inference code](../frozen_source/scripts/42_run_ds004080_frozen_v3f_inference.py) | Model implementation; original query-level prediction export and figure assembly not included |
| Figure 3 | [External features](../reproduction_inputs/external_features/DS004080_V3F_EXTERNAL_FEATURES.csv.gz), [eligibility](../frozen_protocol/external/subject_strict_eligibility.csv), [ROI bridge](../frozen_protocol/roi_bridge/electrode_roi_bridge.csv) | Released cohort and anatomy inputs; original plotting pipeline not included |
| Figure 4 | [Patient summary](../reproduction_inputs/statistics/FROZEN_PATIENT_METRIC_SUMMARY.csv), [primary deltas](../expected_outputs/PRIMARY_PATIENT_DELTAS.csv) | Exportable paired effects, context-size comparisons and hierarchy means |
| Figure 5 | [Patient summary](../reproduction_inputs/statistics/FROZEN_PATIENT_METRIC_SUMMARY.csv), [primary deltas](../expected_outputs/PRIMARY_PATIENT_DELTAS.csv) | Exportable patient distributions, increments and leave-one-patient-out influence |
| Figure 6 | [Frozen inference code](../frozen_source/scripts/42_run_ds004080_frozen_v3f_inference.py) | Original spatial query-level predictions and figure assembly not included |
| Supplementary Fig. S2 | [Exploratory correspondence script](../exploratory/run_correspondence_robustness.py), [public entry point](../tools/run_exploratory.py) | Regenerates patient-level matched-permutation and spatial-stress results; historical exploratory output tables not bundled |

Generate the available figure source tables with:

```bash
python tools/export_paper_tables.py --output outputs/paper
```

These are newly exported views of the frozen results, not the original manuscript plotting files. The exact manuscript artwork and its plotting dependencies are not currently distributed.

## Historical protocol coverage

The public release contains the final lockbox manifest, freeze seal, external eligibility and context/query plans, ROI bridge and crosswalk, development protocol and deployment manifest, response protocol seal, external inference manifest, and statistical operationalization. Some historical files referenced by those manifests are not included in the release:

- External cohort, usable-site and recording-channel inventories (`lockbox_cohort.csv`, `strict_usable_stimulation_sites.csv`, `recording_channel_inventory.csv`).
- Standalone anatomical adapter and ROI coverage/clarification records.
- The full response protocol referenced by its seal.
- The development per-patient feature tables and internal-site split referenced by the deployment manifest.

Their historical checksums remain in the respective manifests. The original files, if released in the future, should be checked against those historical values. This index does not reconstruct or replace historical evidence.

## Data access

The underlying recordings are available from [HAPwave](https://openneuro.org/datasets/ds004696) and [RESPect](https://openneuro.org/datasets/ds004080). See the [data and weights notice](../DATA_AND_WEIGHTS_NOTICE.md) for permissions and upstream dataset versions.
