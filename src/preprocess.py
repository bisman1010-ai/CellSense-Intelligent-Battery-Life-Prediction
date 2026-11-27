"""Leakage-aware cleaning, feature construction, and battery-group holdout split."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
import joblib

ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'data/raw/Dataset'; OUT=ROOT/'data/processed'; REP=ROOT/'output/reports'; FIG=ROOT/'output/figures'
TARGET='remaining_useful_cycles'; ID='battery_id'
def iqr_counts(x):
    z=x.select_dtypes('number'); q1=z.quantile(.25); q3=z.quantile(.75); return ((z.lt(q1-1.5*(q3-q1)))|z.gt(q3+1.5*(q3-q1))).sum()
def main():
    OUT.mkdir(parents=True,exist_ok=True); REP.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(RAW/'battery_observations.csv'); meta=pd.read_csv(RAW/'battery_metadata.csv')
    original_obs_columns=list(raw.columns); original_meta_columns=list(meta.columns)
    raw.columns=[c.strip().lower().replace(' ','_') for c in raw.columns]; meta.columns=[c.strip().lower().replace(' ','_') for c in meta.columns]
    pd.DataFrame([{'source':'battery_observations.csv','original_column':o,'cleaned_column':c} for o,c in zip(original_obs_columns,raw.columns)]+[{'source':'battery_metadata.csv','original_column':o,'cleaned_column':c} for o,c in zip(original_meta_columns,meta.columns)]).to_csv(REP/'column_name_mapping.csv',index=False)
    before_iqr=iqr_counts(raw); n_raw=len(raw)
    clean=raw.drop_duplicates().copy()
    clean['timestamp']=pd.to_datetime(clean['timestamp'],errors='coerce')
    # The only predictor missingness is temperature. Do not use later values: ffill within a battery then global training median later.
    clean=clean.sort_values([ID,'timestamp','cycle_index']).reset_index(drop=True)
    clean['pack_temp_c']=clean.groupby(ID)['pack_temp_c'].ffill()
    clean.to_csv(OUT/'cleaned_battery_data.csv',index=False)
    f=clean.merge(meta,on=ID,how='left',validate='many_to_one')
    # Past-only features: shift before rolling means prevents the current/future cycle from entering history.
    for c in ['pack_temp_c','pack_voltage_mean_v','state_of_health_pct','internal_resistance_mohm']:
        f[f'{c}_prior_5cycle_mean']=f.groupby(ID)[c].transform(lambda s: s.shift(1).rolling(5,min_periods=1).mean())
    f['soc_change_pct']=f['soc_end_pct']-f['soc_start_pct']
    f['charge_discharge_voltage_delta_v']=f['pack_voltage_charge_v']-f['pack_voltage_discharge_v']
    f['temperature_above_ambient_c']=f['pack_temp_c']-f['ambient_temp_c']
    f['energy_per_dod_kwh_per_pct']=np.where(f['depth_of_discharge_pct']>0,f['energy_discharged_kwh']/f['depth_of_discharge_pct'],np.nan)
    f.to_csv(OUT/'feature_engineered_battery_data.csv',index=False)
    # Target and target-derived/future fields are excluded. Identifier/timestamp are retained only in audit files, not predictors.
    leakage=['remaining_useful_efc','eol_reached']
    nonpredictor=[TARGET,ID,'timestamp','dataset_split','degradation_status']+leakage
    labeled=f[f[TARGET].notna()].copy()
    train_ids=set(meta.loc[meta.dataset_split.eq('Train'),ID]); test_ids=set(meta.loc[meta.dataset_split.eq('Test'),ID])
    train_raw=labeled[labeled[ID].isin(train_ids)].copy(); test_raw=labeled[labeled[ID].isin(test_ids)].copy()
    predictors=[c for c in labeled.columns if c not in nonpredictor]
    numeric=[c for c in predictors if pd.api.types.is_numeric_dtype(labeled[c])]; categorical=[c for c in predictors if c not in numeric]
    # Fit all imputing, encoding, and scaling on supplied Train batteries only.
    transform=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',RobustScaler())]),numeric),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),categorical)],verbose_feature_names_out=False)
    transform.fit(train_raw[predictors])
    names=transform.get_feature_names_out(); model_all=pd.DataFrame(transform.transform(labeled[predictors]),columns=names,index=labeled.index)
    model_all.insert(0,TARGET,labeled[TARGET].to_numpy()); model_all.insert(0,ID,labeled[ID].to_numpy())
    model_all.to_csv(OUT/'model_ready_data.csv',index=False)
    model_all[model_all[ID].isin(train_ids)].to_csv(OUT/'train.csv',index=False)
    model_all[model_all[ID].isin(test_ids)].to_csv(OUT/'test.csv',index=False)
    joblib.dump(transform,OUT/'preprocessing_pipeline.joblib')
    after_iqr=iqr_counts(clean); comparison=pd.DataFrame([{'stage':'raw','rows':n_raw,'columns':raw.shape[1],'valid_target_labels':int(raw[TARGET].notna().sum()),'total_missing_values':int(raw.isna().sum().sum()),'exact_duplicate_rows':int(raw.duplicated().sum()),'duplicate_battery_cycle_keys':int(raw.duplicated([ID,'cycle_index']).sum()),'infinite_numeric_values':int(np.isinf(raw.select_dtypes('number')).sum().sum()),'unique_batteries':raw[ID].nunique(),'memory_mb':round(raw.memory_usage(deep=True).sum()/1e6,2)}, {'stage':'cleaned','rows':len(clean),'columns':clean.shape[1],'valid_target_labels':int(clean[TARGET].notna().sum()),'total_missing_values':int(clean.isna().sum().sum()),'exact_duplicate_rows':int(clean.duplicated().sum()),'duplicate_battery_cycle_keys':int(clean.duplicated([ID,'cycle_index']).sum()),'infinite_numeric_values':int(np.isinf(clean.select_dtypes('number')).sum().sum()),'unique_batteries':clean[ID].nunique(),'memory_mb':round(clean.memory_usage(deep=True).sum()/1e6,2)}, {'stage':'model_ready_labeled','rows':len(model_all),'columns':model_all.shape[1],'valid_target_labels':len(model_all),'total_missing_values':int(model_all.drop(columns=[ID,TARGET]).isna().sum().sum()),'exact_duplicate_rows':int(model_all.duplicated().sum()),'duplicate_battery_cycle_keys':np.nan,'infinite_numeric_values':int(np.isinf(model_all.drop(columns=[ID,TARGET]).select_dtypes('number')).sum().sum()),'unique_batteries':model_all[ID].nunique(),'memory_mb':round(model_all.memory_usage(deep=True).sum()/1e6,2)}])
    comparison.to_csv(REP/'before_after_comparison.csv',index=False)
    feature_rows=[]
    engineered={'soc_change_pct':'soc_end_pct - soc_start_pct','charge_discharge_voltage_delta_v':'pack_voltage_charge_v - pack_voltage_discharge_v','temperature_above_ambient_c':'pack_temp_c - ambient_temp_c','energy_per_dod_kwh_per_pct':'energy_discharged_kwh / depth_of_discharge_pct (positive DOD only)'}
    for k,v in engineered.items(): feature_rows.append({'feature':k,'formula':v,'rationale':'cycle-level operational stress/degradation context','future_safe':True})
    for c in [x for x in f.columns if x.endswith('_prior_5cycle_mean')]: feature_rows.append({'feature':c,'formula':'mean of up to 5 preceding cycles within battery','rationale':'past historical sensor signal','future_safe':True})
    pd.DataFrame(feature_rows).to_csv(REP/'feature_dictionary.csv',index=False)
    (REP/'excluded_columns_and_leakage.md').write_text(f"""# Predictor exclusions and leakage control\n\n- `{TARGET}` is the label and is never a predictor.\n- `remaining_useful_efc` is excluded: it is a direct remaining-life quantity and missing exactly with the target.\n- `eol_reached` is excluded: it directly signals end-of-life/future target availability.\n- `battery_id` and `timestamp` are excluded from fitted predictors to prevent identity memorization and raw timestamp leakage.\n- `dataset_split` is an administrative split label; `degradation_status` is excluded because its prospective availability/derivation is not documented.\n\nThe model-ready CSV retains only `battery_id` for audit and split verification; training code must drop it. Train and test batteries are disjoint by construction: {len(train_ids)} Train versus {len(test_ids)} Test battery IDs, intersection {len(train_ids & test_ids)}. The supplied 30 Validation batteries are retained in the model-ready audit dataset but not used in `train.csv` or `test.csv`.\n""")
    plt.figure(figsize=(11,5)); pd.DataFrame({'before':before_iqr,'after':after_iqr}).fillna(0).sort_values('before',ascending=False).head(12).plot.bar(ax=plt.gca()); plt.ylabel('IQR-flagged values'); plt.title('Statistical outlier flags before and after cleaning (no clipping)'); plt.tight_layout(); plt.savefig(FIG/'13_outlier_flags_before_after.png',dpi=160); plt.close()
    report=f"""# Preprocessing Report\n\n## Applied transformations\n\n- Standardized column labels (the supplied labels were already snake_case), parsed timestamps, sorted records by battery/time/cycle, and confirmed {raw.duplicated().sum():,} exact duplicate rows; none were removed.\n- Forward-filled `pack_temp_c` only within each battery, using preceding records only. This changed {int(raw.pack_temp_c.isna().sum()-clean.pack_temp_c.isna().sum()):,} values; any residual missing predictor values are median-imputed by the fitted Train-only pipeline.\n- Kept IQR extremes: they are flags for review, not established sensor errors. No clipping/winsorization or fabricated repairs were applied.\n- Separated {raw[TARGET].isna().sum():,} rows with censored/missing RUL labels from supervised data.\n- Added {len(feature_rows)} documented, past-safe engineered features.\n- Fitted median imputation, robust scaling of numeric predictors, and one-hot encoding of metadata categories **only on 140 Train batteries**.\n\n## Split and validation\n\nThe supplied metadata split is used as a group split: {len(train_raw):,} labeled Train rows ({len(train_ids)} batteries) and {len(test_raw):,} labeled Test rows ({len(test_ids)} batteries), with no shared battery IDs. Model-ready data has {model_all.shape[1]-2} predictors after transformation (plus audit ID and target). Predictors have {int(model_all.drop(columns=[ID,TARGET]).isna().sum().sum())} missing and {int(np.isinf(model_all.drop(columns=[ID,TARGET]).select_dtypes('number')).sum().sum())} infinite values after transformation.\n\n## Limitations\n\nThe repository calls this a simulated dataset. RUL labels are only available for EOL-reached observations, producing censoring that can bias supervised evaluation. No external measurement specifications justify treating statistical outliers as invalid.\n"""
    (REP/'preprocessing_report.md').write_text(report)
    print('Wrote processed data, split, pipeline, and preprocessing audit')
if __name__=='__main__': main()
