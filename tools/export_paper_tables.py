#!/usr/bin/env python3
"""Export paper source tables from frozen patient-level results; no new inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STAGES = ["population", "global", "node", "relation", "relation_perm"]


def export(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frozen = pd.read_csv(REPO / "reproduction_inputs/statistics/FROZEN_PATIENT_METRIC_SUMMARY.csv")
    primary = pd.read_csv(REPO / "expected_outputs/PRIMARY_PATIENT_DELTAS.csv")
    result = json.loads((REPO / "expected_outputs/PRIMARY_EXTERNAL_RESULT.json").read_text())
    p = result["primary"]
    late = frozen.loc[frozen.target.eq("late") & frozen.context_k.isin([3, 5, 10])]
    wide = late.pivot(index=["subject", "context_k"], columns="condition", values="spearman")
    wide = wide[STAGES]
    if len(wide) != 222 or wide.isna().any().any() or wide.index.get_level_values("subject").nunique() != 74:
        raise ValueError("Unexpected frozen patient/context coverage")
    k10 = wide.xs(10, level="context_k")
    delta = k10.relation - k10.relation_perm
    expected = primary.set_index("subject").reindex(delta.index)
    if expected.isna().any().any() or not np.allclose(delta, expected.delta, atol=1e-12, rtol=0):
        raise ValueError("Primary paired deltas do not match frozen outputs")
    if not np.isclose(delta.mean(), p["mean_delta"], atol=1e-12, rtol=0):
        raise ValueError("Primary mean does not match frozen output")

    wide.assign(delta=wide.relation - wide.relation_perm).reset_index().to_csv(
        output / "figure4_patient_context_spearman.csv", index=False)
    k10.mean().rename("mean_spearman").rename_axis("condition").reset_index().to_csv(
        output / "figure4_hierarchy_means.csv", index=False)
    frozen.loc[frozen.target.eq("late") & frozen.context_k.eq(10)].to_csv(
        output / "figure5_patient_metrics.csv", index=False)
    increments = pd.DataFrame({"patient": k10["global"] - k10.population,
                               "node": k10.node - k10["global"],
                               "relation": k10.relation - k10.node})
    increments.to_csv(output / "figure5_patient_increments.csv")
    ((delta.sum() - delta) / (len(delta) - 1)).rename("mean_delta_after_omission").to_csv(
        output / "figure5_leave_one_patient_out.csv")

    rows = [{"endpoint": p["endpoint"], "mean_delta": p["mean_delta"],
             "ci_low": p["bootstrap_95ci_mean"][0], "ci_high": p["bootstrap_95ci_mean"][1],
             "wins": p["wins"], "ties": p["ties"], "losses": p["losses"],
             "p_value": p["randomization"]["p_mc"], "adjustment": "none (primary)"}]
    for item in result["secondary_family"]:
        rows.append({"endpoint": item["endpoint"], "mean_delta": item["mean_delta"],
                     "wins": item["wins"], "ties": item["ties"], "losses": item["losses"],
                     "p_value": item["holm_adjusted_p"], "adjustment": "Holm"})
    pd.DataFrame(rows).to_csv(output / "table2_endpoints.csv", index=False)
    print(f"Paper source tables: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "outputs/paper")
    export(parser.parse_args().output)
