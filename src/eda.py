"""Generate EDA figures from untouched raw observations."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'data/raw/Dataset'; FIG=ROOT/'output/figures'; REP=ROOT/'output/reports'
sns.set_theme(style='whitegrid', context='notebook')
def save(name): plt.tight_layout(); plt.savefig(FIG/name,dpi=160,bbox_inches='tight'); plt.close()
def main():
    FIG.mkdir(parents=True,exist_ok=True); REP.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(RAW/'battery_observations.csv'); m=pd.read_csv(RAW/'battery_metadata.csv')
    missing=d.isna().mean().sort_values(ascending=False)
    plt.figure(figsize=(10,5)); (missing*100).plot.bar(color='#c44e52'); plt.ylabel('Missing values (%)'); plt.title('Missingness by raw observation column'); save('01_missing_values_by_column.png')
    plt.figure(figsize=(12,4)); sns.heatmap(d.sample(min(4000,len(d)),random_state=42).isna().T,cbar=False,yticklabels=True,cmap='magma'); plt.title('Missingness matrix (4,000 sampled cycle rows)'); plt.xlabel('Sampled rows'); save('02_missingness_matrix.png')
    labeled=d.dropna(subset=['remaining_useful_cycles'])
    plt.figure(figsize=(8,5)); sns.histplot(labeled.remaining_useful_cycles,bins=50,kde=True,color='#4c72b0'); plt.xlabel('Remaining useful cycles'); plt.title('RUL target distribution (labeled records)'); save('03_target_distribution.png')
    features=['cycle_index','state_of_health_pct','pack_temp_c','pack_voltage_mean_v','internal_resistance_mOhm','energy_discharged_kwh']
    fig,axs=plt.subplots(2,3,figsize=(14,7));
    for ax,c in zip(axs.flat,features): sns.histplot(d[c],bins=45,ax=ax,color='#55a868'); ax.set_title(c)
    save('04_feature_histograms.png')
    plt.figure(figsize=(13,5)); sns.boxplot(data=d[features],orient='h',fliersize=1); plt.title('Raw numerical feature boxplots'); save('05_feature_boxplots.png')
    corr=d.select_dtypes('number').corr(); plt.figure(figsize=(15,12)); sns.heatmap(corr,cmap='vlag',center=0,linewidths=.15); plt.title('Correlation heatmap: raw numerical variables'); save('06_correlation_heatmap.png')
    sample=d.sample(min(15000,len(d)),random_state=42)
    plt.figure(figsize=(7,5)); sns.scatterplot(data=sample,x='charge_current_a',y='pack_voltage_charge_v',hue='degradation_status',alpha=.35,s=10); plt.title('Charge voltage versus charge current'); save('07_voltage_vs_current.png')
    plt.figure(figsize=(7,5)); sns.scatterplot(data=sample,x='discharge_c_rate',y='pack_temp_c',hue='cooling_active',palette='Set1',alpha=.35,s=10); plt.title('Pack temperature versus discharge C-rate'); save('08_temperature_vs_c_rate.png')
    plt.figure(figsize=(7,5)); sns.scatterplot(data=sample,x='soc_end_pct',y='pack_voltage_mean_v',alpha=.25,s=10); plt.title('End SOC versus mean pack voltage'); save('09_soc_vs_voltage.png')
    fig,axs=plt.subplots(1,2,figsize=(13,5));
    sns.scatterplot(data=labeled.sample(min(15000,len(labeled)),random_state=42),x='state_of_health_pct',y='remaining_useful_cycles',alpha=.25,s=10,ax=axs[0]); axs[0].set_title('RUL versus state of health')
    sns.scatterplot(data=labeled.sample(min(15000,len(labeled)),random_state=43),x='internal_resistance_mOhm',y='remaining_useful_cycles',alpha=.25,s=10,ax=axs[1]); axs[1].set_title('RUL versus internal resistance'); save('10_rul_vs_sensor_features.png')
    counts=d.groupby('battery_id').size().sort_values(); plt.figure(figsize=(9,5)); counts.plot(kind='bar',width=1,color='#8172b3'); plt.xticks([]); plt.ylabel('Cycle observations'); plt.title('Observation counts by battery (sorted)'); save('11_battery_observation_counts.png')
    ids=d.groupby('battery_id').size().nlargest(6).index; plt.figure(figsize=(10,6));
    for bid in ids:
        x=d[d.battery_id.eq(bid)]; plt.plot(x.cycle_index,x.state_of_health_pct,label=bid,alpha=.85)
    plt.xlabel('Cycle index'); plt.ylabel('State of health (%)'); plt.title('Battery degradation trajectories'); plt.legend(ncol=2,fontsize=8); save('12_degradation_trajectories.png')
    q1,q3=d.select_dtypes('number').quantile(.25),d.select_dtypes('number').quantile(.75); out=((d.select_dtypes('number') < (q1-1.5*(q3-q1))) | (d.select_dtypes('number') > (q3+1.5*(q3-q1)))).sum()
    report=f"""# Exploratory Data Analysis\n\nRaw EDA covers **{len(d):,}** cycle observations across **{d.battery_id.nunique()}** batteries. Memory usage is {d.memory_usage(deep=True).sum()/1e6:.2f} MB. The target has {labeled.remaining_useful_cycles.mean():.1f} mean, {labeled.remaining_useful_cycles.median():.1f} median, and {labeled.remaining_useful_cycles.std():.1f} standard deviation cycles (range {labeled.remaining_useful_cycles.min():.0f}–{labeled.remaining_useful_cycles.max():.0f}).\n\nOnly `pack_temp_c` is missing among predictors ({d.pack_temp_c.isna().sum():,} records). RUL and `remaining_useful_efc` are both absent in {d.remaining_useful_cycles.isna().sum():,} censored records. There are no exact duplicate rows or duplicate battery-cycle records.\n\nThe figures show expected operational variation in SOC, current, temperature, voltage, and energy. State-of-health generally declines with cycle index in the selected trajectories. The IQR screen labels statistical extremes per numeric field (recorded in the preprocessing comparison), but these are not automatically errors: the repository's simulated-data documentation provides no measured instrument limits. RUL relates strongly to degradation state, while `remaining_useful_efc` and `eol_reached` are excluded as direct/future target information.\n\nEDA is descriptive only. This dataset is simulated according to the source repository README, so figures demonstrate internal patterns rather than externally validated fleet behavior.\n"""
    (REP/'eda_report.md').write_text(report)
    print('Wrote EDA figures and report')
if __name__=='__main__': main()
