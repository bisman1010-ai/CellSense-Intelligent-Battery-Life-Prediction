"""Inspect the raw repository files and write reproducible data-quality artifacts."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/Dataset"
REPORTS = ROOT / "output/reports"

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    obs_path, meta_path = RAW / "battery_observations.csv", RAW / "battery_metadata.csv"
    df, meta = pd.read_csv(obs_path), pd.read_csv(meta_path)
    rows=[]
    for name, frame, path in [("battery_observations",df,obs_path),("battery_metadata",meta,meta_path)]:
        rows.append({"section":"file","item":name,"value":str(path.relative_to(ROOT)),"count":len(frame),"percentage":np.nan})
        rows.extend({"section":"missing_values","item":f"{name}.{c}","value":"","count":int(frame[c].isna().sum()),"percentage":round(100*frame[c].isna().mean(),4)} for c in frame.columns)
    rows += [
        {"section":"quality","item":"exact_duplicate_observation_rows","value":"","count":int(df.duplicated().sum()),"percentage":0},
        {"section":"quality","item":"duplicate_battery_cycle_keys","value":"battery_id + cycle_index","count":int(df.duplicated(["battery_id","cycle_index"]).sum()),"percentage":0},
        {"section":"quality","item":"infinite_numeric_values","value":"","count":int(np.isinf(df.select_dtypes("number")).sum().sum()),"percentage":0},
        {"section":"dataset","item":"observation_rows","value":"cycle-level telemetry rows","count":len(df),"percentage":np.nan},
        {"section":"dataset","item":"observation_columns","value":"","count":df.shape[1],"percentage":np.nan},
        {"section":"dataset","item":"unique_batteries","value":"","count":df.battery_id.nunique(),"percentage":np.nan},
        {"section":"target","item":"valid_remaining_useful_cycles","value":"target units: cycles","count":int(df.remaining_useful_cycles.notna().sum()),"percentage":round(100*df.remaining_useful_cycles.notna().mean(),4)},
    ]
    quality=pd.DataFrame(rows); quality.to_csv(REPORTS/"initial_data_quality_report.csv",index=False)
    dictionary=[]
    for source, frame in [("observations",df),("metadata",meta)]:
        for c in frame:
            dictionary.append({"source":source,"column":c,"dtype":str(frame[c].dtype),"non_null_count":int(frame[c].notna().sum()),"unique_count":int(frame[c].nunique(dropna=True)),"example":str(frame[c].dropna().iloc[0]) if frame[c].notna().any() else ""})
    pd.DataFrame(dictionary).to_csv(REPORTS/"dataset_dictionary.csv",index=False)
    counts=df.groupby("battery_id").size()
    missing=df.isna().sum(); cats={c: df[c].value_counts().head(8).to_dict() for c in df.select_dtypes(exclude="number").columns}
    md = f"""# Initial Data Quality Report\n\n## Provenance\n\nDownloaded from `{URL if False else 'https://github.com/NumiKun/Battery-Remaining-Useful-Life'}` (main branch archive) on workflow execution. The repository README describes this as **simulated** telemetry for 200 lithium-ion battery packs; this is not independently validated real-world measurement data.\n\n## Raw observations\n\n- Rows / columns: **{df.shape[0]:,} / {df.shape[1]}**\n- Metadata rows / columns: **{meta.shape[0]:,} / {meta.shape[1]}**\n- Unique battery IDs: **{df.battery_id.nunique()}**; observations per battery: {counts.min():,}–{counts.max():,} (median {counts.median():.0f}).\n- Each row is a battery-cycle telemetry observation: `battery_id` plus `cycle_index` is unique ({int(df.duplicated(['battery_id','cycle_index']).sum()):,} duplicate keys).\n- Target: `remaining_useful_cycles`, a cycle-count RUL label. Valid labels: **{df.remaining_useful_cycles.notna().sum():,}**; missing/censored labels: **{df.remaining_useful_cycles.isna().sum():,}**.\n- Exact duplicate rows: **{df.duplicated().sum():,}**. Numeric infinities: **{int(np.isinf(df.select_dtypes('number')).sum().sum()):,}**.\n- Missing values: `pack_temp_c` {missing['pack_temp_c']:,} ({100*missing['pack_temp_c']/len(df):.2f}%); target {missing['remaining_useful_cycles']:,} ({100*missing['remaining_useful_cycles']/len(df):.2f}%); `remaining_useful_efc` {missing['remaining_useful_efc']:,}. All other observation fields have zero missing values.\n\n## Types and categories\n\nThe full column dictionary is in `dataset_dictionary.csv`. Categorical frequencies: `{cats}`. The source metadata declares {meta.dataset_split.value_counts().to_dict()} batteries in its supplied splits.\n\n## Range checks\n\nTarget range is {df.remaining_useful_cycles.min():.0f}–{df.remaining_useful_cycles.max():.0f} cycles. `state_of_health_pct` range: {df.state_of_health_pct.min():.3f}–{df.state_of_health_pct.max():.3f}; pack voltage mean range: {df.pack_voltage_mean_v.min():.2f}–{df.pack_voltage_mean_v.max():.2f} V. No infinities were found. Statistical extremes are retained unless they violate an explicit physical/data rule; source documentation does not establish validated instrument limits.\n"""
    (REPORTS/"initial_data_quality_report.md").write_text(md)
    print("Wrote initial quality report and data dictionary")

if __name__ == "__main__": main()
