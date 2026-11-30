"""CellSense — Intelligent EV Battery Life Prediction Dashboard
Interactive Streamlit application for fleet monitoring, RUL inference, and model explainability.
"""
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

st.set_page_config(
    page_title="CellSense — EV Battery RUL Predictor",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent
PROC = ROOT / 'data/processed'
MODELS_DIR = ROOT / 'output/models'
REPORTS_DIR = ROOT / 'output/reports'
FIG_DIR = ROOT / 'output/figures'

PRESETS = {
    "Balanced Baseline": {
        "soh": 88.5, "cycle": 350, "res": 32.0, "cap": 75.0,
        "temp": 32.0, "amb": 25.0, "high_temp": 45, "dod": 75.0,
        "chem": "NMC", "strat": "Balanced", "c_rate": 1.2, "d_rate": 1.5
    },
    "Healthy Commuter": {
        "soh": 95.0, "cycle": 160, "res": 21.0, "cap": 75.0,
        "temp": 24.0, "amb": 21.0, "high_temp": 10, "dod": 55.0,
        "chem": "LFP", "strat": "Conservative", "c_rate": 0.7, "d_rate": 0.9
    },
    "Summer Fast-Charge": {
        "soh": 83.0, "cycle": 520, "res": 40.5, "cap": 100.0,
        "temp": 41.0, "amb": 34.0, "high_temp": 160, "dod": 85.0,
        "chem": "NMC", "strat": "Fast-Charge Heavy", "c_rate": 2.2, "d_rate": 1.9
    },
    "Critical Aging Pack": {
        "soh": 71.5, "cycle": 940, "res": 59.0, "cap": 60.0,
        "temp": 47.0, "amb": 36.0, "high_temp": 340, "dod": 92.0,
        "chem": "NCA", "strat": "Aggressive", "c_rate": 2.5, "d_rate": 2.8
    },
}


@st.cache_data
def load_data():
    test_df = pd.read_csv(PROC / 'test.csv')
    preds_df = pd.read_csv(PROC / 'test_model_predictions.csv')
    benchmark_df = pd.read_csv(REPORTS_DIR / 'model_benchmark_report.csv')
    merged_df = pd.concat(
        [test_df, preds_df[['pred_Ridge Regression', 'pred_Random Forest', 'pred_HistGradientBoosting', 'pred_LightGBM']]],
        axis=1
    )

    chem_cols = [c for c in test_df.columns if c.startswith('chemistry_')]
    usage_cols = [c for c in test_df.columns if c.startswith('usage_strategy_')]
    manuf_cols = [c for c in test_df.columns if c.startswith('manufacturer_')]
    climate_cols = [c for c in test_df.columns if c.startswith('climate_zone_')]

    merged_df['chemistry'] = 'NMC'
    for c in chem_cols:
        merged_df.loc[merged_df[c] == 1, 'chemistry'] = c.replace('chemistry_', '')

    merged_df['usage_strategy'] = 'Balanced'
    for c in usage_cols:
        merged_df.loc[merged_df[c] == 1, 'usage_strategy'] = c.replace('usage_strategy_', '')

    merged_df['manufacturer'] = 'AlphaEnergy'
    for c in manuf_cols:
        merged_df.loc[merged_df[c] == 1, 'manufacturer'] = c.replace('manufacturer_', '')

    merged_df['climate_zone'] = 'Temperate'
    for c in climate_cols:
        merged_df.loc[merged_df[c] == 1, 'climate_zone'] = c.replace('climate_zone_', '')

    return merged_df, benchmark_df


@st.cache_resource
def load_models():
    model_files = {
        "LightGBM": MODELS_DIR / 'lightgbm_model.joblib',
        "HistGradientBoosting": MODELS_DIR / 'histgradientboosting_model.joblib',
        "Random Forest": MODELS_DIR / 'random_forest_model.joblib',
        "Ridge Regression": MODELS_DIR / 'ridge_regression_model.joblib',
    }
    models = {}
    for name, path in model_files.items():
        if path.exists():
            try:
                models[name] = joblib.load(path)
            except Exception:
                # Skip secondary models if pickled under a different sklearn version
                pass
    pipeline = joblib.load(PROC / 'preprocessing_pipeline.joblib')
    return models, pipeline


def apply_preset(preset_name: str):
    p = PRESETS[preset_name]
    st.session_state["sim_soh"] = p["soh"]
    st.session_state["sim_cycle"] = p["cycle"]
    st.session_state["sim_res"] = p["res"]
    st.session_state["sim_capacity"] = p["cap"]
    st.session_state["sim_temp"] = p["temp"]
    st.session_state["sim_amb"] = p["amb"]
    st.session_state["sim_high_temp"] = p["high_temp"]
    st.session_state["sim_dod"] = p["dod"]
    st.session_state["sim_chem"] = p["chem"]
    st.session_state["sim_strat"] = p["strat"]
    st.session_state["sim_c_rate"] = p["c_rate"]
    st.session_state["sim_discharge_rate"] = p["d_rate"]
    st.session_state["active_preset"] = preset_name


def init_simulator_state():
    if "sim_soh" not in st.session_state:
        apply_preset("Balanced Baseline")


def get_scaler_params(pipeline):
    """Return {feature: (center, scale)} from the fitted RobustScaler in the preprocessing pipeline.

    The models were trained on RobustScaler-transformed features (see src/preprocess.py), so raw
    slider values (e.g. SOH = 88.5 %) must be scaled the same way before calling model.predict().
    """
    num_cols = list(pipeline.transformers_[0][2])
    scaler = pipeline.named_transformers_['num'].named_steps['scale']
    return {c: (float(ctr), float(scl) if scl != 0 else 1.0) for c, ctr, scl in zip(num_cols, scaler.center_, scaler.scale_)}


def build_feature_row(sample_row, feature_cols, soh, cycle, res, temp, amb, high_temp, dod, chem, strat, c_rate, d_rate,
                      pipeline=None, cap=75.0):
    # Start from a real (already scaled) test row so features without a slider keep realistic values.
    input_dict = {col: sample_row[col] for col in feature_cols}

    # Raw (physical-unit) values driven by the simulator inputs, plus the features derived from them
    # in src/preprocess.py so that correlated columns stay consistent with each other.
    voltage = 411.0
    energy_kwh = dod / 100.0 * cap * soh / 100.0
    raw = {
        'cycle_index': cycle,
        'battery_age_days': cycle * 1.67,
        'equivalent_full_cycles': cycle * dod / 100.0,
        'state_of_health_pct': soh,
        'state_of_health_pct_prior_5cycle_mean': soh + 0.1,
        'internal_resistance_mohm': res,
        'internal_resistance_mohm_prior_5cycle_mean': res - 0.2,
        'pack_temp_c': temp,
        'pack_temp_c_prior_5cycle_mean': temp,
        'ambient_temp_c': amb,
        'temperature_above_ambient_c': temp - amb,
        'depth_of_discharge_pct': dod,
        'soc_change_pct': -dod,
        'cumulative_high_temp_hours': high_temp,
        'charge_c_rate': c_rate,
        'discharge_c_rate': d_rate,
        'charge_current_a': c_rate * cap * 1000.0 / voltage,
        'discharge_current_a': d_rate * cap * 1000.0 / voltage,
        'nominal_capacity_kwh': cap,
        'energy_discharged_kwh': energy_kwh,
        'energy_per_dod_kwh_per_pct': energy_kwh / dod if dod > 0 else 0.0,
    }

    params = get_scaler_params(pipeline) if pipeline is not None else {}
    for col, val in raw.items():
        if col in input_dict:
            if col in params:
                center, scale = params[col]
                input_dict[col] = (val - center) / scale
            else:
                input_dict[col] = val

    for c in ['chemistry_LFP', 'chemistry_NCA', 'chemistry_NMC']:
        input_dict[c] = 1.0 if c == f'chemistry_{chem}' else 0.0
    for s in ['usage_strategy_Aggressive', 'usage_strategy_Balanced', 'usage_strategy_Conservative', 'usage_strategy_Fast-Charge Heavy']:
        input_dict[s] = 1.0 if s == f'usage_strategy_{strat}' else 0.0

    return pd.DataFrame([input_dict])[feature_cols]


def main():
    init_simulator_state()

    st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(180deg, #F1F5F9 0%, #E2E8F0 100%);
            color: #0F172A;
        }
        [data-testid="stHeader"] {
            background-color: #F1F5F9;
        }
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            color: #F8FAFC;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1.5px solid #CBD5E1;
            border-top: 4px solid #2563EB;
            padding: 14px 16px;
            border-radius: 10px;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
            transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 18px rgba(37, 99, 235, 0.14);
            border-color: #2563EB;
        }
        div[data-testid="stMetricLabel"] {
            color: #475569 !important;
            font-weight: 600 !important;
        }
        div[data-testid="stMetricValue"] {
            color: #1E3A8A !important;
            font-weight: 800 !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            border-bottom: 2px solid #CBD5E1;
            padding-bottom: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #E2E8F0;
            border: 1px solid #CBD5E1;
            border-radius: 8px 8px 0 0;
            padding: 10px 18px;
            color: #1E293B;
            font-weight: 600;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background-color: #1D4ED8;
            color: #FFFFFF;
            cursor: pointer;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1E3A8A !important;
            color: #FFFFFF !important;
            border: 1.5px solid #1E3A8A !important;
            font-weight: 700 !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 8px !important;
        }
        div[data-baseweb="select"] > div:hover {
            border-color: #2563EB !important;
        }
        .stButton > button {
            background-color: #FFFFFF;
            color: #1E3A8A;
            border: 1.5px solid #CBD5E1;
            border-radius: 8px;
            font-weight: 700;
            transition: all 0.15s ease;
        }
        .stButton > button:hover {
            background-color: #2563EB;
            color: #FFFFFF;
            border-color: #2563EB;
            transform: translateY(-1px);
            box-shadow: 0 4px 10px rgba(37, 99, 235, 0.22);
        }
        [data-testid="stExpander"] {
            background-color: #FFFFFF;
            border: 1.5px solid #CBD5E1;
            border-radius: 10px;
        }
    </style>
    <div style="background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%); padding: 24px 28px; border-radius: 14px; border: 1px solid #0F172A; margin-bottom: 22px; box-shadow: 0 6px 18px rgba(15, 23, 42, 0.22); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
        <div style="display: flex; align-items: center; gap: 16px;">
            <div style="width: 48px; height: 48px; border-radius: 12px; background: rgba(255, 255, 255, 0.14); border: 1px solid rgba(255, 255, 255, 0.28); display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="2" y="7" width="16" height="10" rx="2" ry="2"></rect>
                    <line x1="22" y1="11" x2="22" y2="13"></line>
                    <path d="M11 10l-2 3h3l-2 3" stroke="#93C5FD" stroke-width="2"></path>
                </svg>
            </div>
            <div>
                <div style="font-size: 11px; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase; color: #93C5FD; margin-bottom: 3px;">
                    EV Fleet Telemetry &amp; Prognostics Platform
                </div>
                <h1 style="margin: 0; font-size: 26px; font-weight: 800; color: #FFFFFF; letter-spacing: -0.4px; line-height: 1.2;">
                    CellSense — Intelligent Battery Life Prediction
                </h1>
                <p style="margin: 4px 0 0 0; font-size: 14px; color: #DBEAFE;">
                    Cycle-level Remaining Useful Life (RUL) forecasting, degradation diagnostics, and what-if simulation.
                </p>
            </div>
        </div>
        <div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center;">
            <span style="background-color: rgba(147, 197, 253, 0.18); color: #BFDBFE; border: 1px solid rgba(147, 197, 253, 0.45); padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 700;">
                ● LightGBM Champion
            </span>
            <span style="background-color: rgba(255, 255, 255, 0.12); color: #FFFFFF; border: 1px solid rgba(255, 255, 255, 0.25); padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;">
                Leakage-Safe Holdout
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    df, benchmark_df = load_data()
    models, pipeline = load_models()
    champion_model = models["LightGBM"]

    # Top KPI Metrics Banner
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric("Test Fleet Packs", f"{df['battery_id'].nunique()} packs")
    kpi2.metric("Telemetry Cycles", f"{len(df):,} cycles")
    kpi3.metric("Champion Test R²", "0.9657")
    kpi4.metric("Test Fleet MAE", "39.58 cycles")
    kpi5.metric("Near-EOL Median Error", "15.28 cycles")

    tabs = st.tabs([
        "⚡ What-If RUL Simulator",
        "📊 Fleet Pack Trajectories",
        "🏆 Model Benchmarks & Explainability",
        "📑 Technical Internship Overview"
    ])

    # TAB 1: WHAT-IF SIMULATOR (HOME / LANDING PAGE)
    with tabs[0]:
        st.markdown("#### ⚡ Interactive RUL Simulator & Live Diagnostic Cockpit")
        st.caption("Choose a quick fleet scenario preset or tune individual telemetry sliders — predictions and charts update in real time.")

        # Quick Scenario Presets
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        with p_col1:
            if st.button("🟢 Healthy Commuter", use_container_width=True):
                apply_preset("Healthy Commuter")
                st.rerun()
        with p_col2:
            if st.button("⚖️ Balanced Baseline", use_container_width=True):
                apply_preset("Balanced Baseline")
                st.rerun()
        with p_col3:
            if st.button("🟡 Summer Fast-Charge", use_container_width=True):
                apply_preset("Summer Fast-Charge")
                st.rerun()
        with p_col4:
            if st.button("🔴 Critical Aging Pack", use_container_width=True):
                apply_preset("Critical Aging Pack")
                st.rerun()

        st.markdown("")
        left_ctrl, right_cockpit = st.columns([1.15, 1.0], gap="large")

        with left_ctrl:
            with st.expander("🔋 Battery Physical State", expanded=True):
                c1, c2 = st.columns(2)
                with c1:
                    sim_soh = st.slider("State of Health (%)", min_value=60.0, max_value=100.0, step=0.5, key="sim_soh")
                    sim_res = st.slider("Internal Resistance (mΩ)", min_value=10.0, max_value=80.0, step=0.5, key="sim_res")
                with c2:
                    sim_cycle = st.slider("Current Cycle Count", min_value=1, max_value=1500, step=10, key="sim_cycle")
                    sim_capacity = st.selectbox("Nominal Pack Capacity (kWh)", [60.0, 75.0, 100.0], key="sim_capacity")

            with st.expander("🌡️ Thermal & Cycling Stress", expanded=True):
                c3, c4 = st.columns(2)
                with c3:
                    sim_temp = st.slider("Pack Temperature (°C)", min_value=-10.0, max_value=55.0, step=0.5, key="sim_temp")
                    sim_high_temp = st.slider("High Temp Exposure (hrs)", min_value=0, max_value=500, step=5, key="sim_high_temp")
                with c4:
                    sim_amb = st.slider("Ambient Temperature (°C)", min_value=-15.0, max_value=50.0, step=0.5, key="sim_amb")
                    sim_dod = st.slider("Depth of Discharge (%)", min_value=10.0, max_value=100.0, step=1.0, key="sim_dod")

            with st.expander("🚗 Operational Strategy & Chemistry", expanded=True):
                c5, c6 = st.columns(2)
                with c5:
                    sim_chem = st.selectbox("Cell Chemistry", ["LFP", "NCA", "NMC"], key="sim_chem")
                    sim_c_rate = st.slider("Charge C-Rate", min_value=0.2, max_value=3.0, step=0.1, key="sim_c_rate")
                with c6:
                    sim_strat = st.selectbox("Usage Profile", ["Aggressive", "Balanced", "Conservative", "Fast-Charge Heavy"], key="sim_strat")
                    sim_discharge_rate = st.slider("Discharge C-Rate", min_value=0.2, max_value=3.5, step=0.1, key="sim_discharge_rate")

        # Run inference across all 4 models
        sample_row = df.iloc[0].copy()
        feature_cols = [
            c for c in df.columns if c not in [
                'battery_id', 'remaining_useful_cycles', 'residual', 'abs_error',
                'lifecycle_phase', 'chemistry', 'usage_strategy', 'manufacturer',
                'climate_zone', 'pred_Ridge Regression', 'pred_Random Forest',
                'pred_HistGradientBoosting', 'pred_LightGBM'
            ]
        ]

        pred_input = build_feature_row(
            sample_row, feature_cols, sim_soh, sim_cycle, sim_res,
            sim_temp, sim_amb, sim_high_temp, sim_dod, sim_chem, sim_strat,
            sim_c_rate, sim_discharge_rate, pipeline=pipeline, cap=sim_capacity
        )

        model_preds = {
            name: float(np.clip(m.predict(pred_input)[0], 0, None))
            for name, m in models.items()
        }
        predicted_rul = model_preds["LightGBM"]

        with right_cockpit:
            if predicted_rul < 150:
                status_bg, status_border, status_text, status_label = "#FFEBEE", "#C62828", "#8E0000", "🚨 CRITICAL END-OF-LIFE"
                status_desc = "Schedule immediate pack replacement or second-life repurposing."
            elif predicted_rul < 400:
                status_bg, status_border, status_text, status_label = "#FFF8E1", "#D97706", "#92400E", "⚠️ MAINTENANCE ADVISORY"
                status_desc = "Pack entering accelerated degradation zone — monitor thermal load."
            else:
                status_bg, status_border, status_text, status_label = "#E8F5E9", "#2E7D32", "#1B5E20", "✅ OPTIMAL PACK HEALTH"
                status_desc = "Operating within healthy lifecycle parameters."

            lower_b = max(0, predicted_rul - 58.6)
            upper_b = predicted_rul + 58.6
            est_total_life = sim_cycle + predicted_rul
            life_used_pct = (sim_cycle / est_total_life * 100.0) if est_total_life > 0 else 0.0

            st.markdown(f"""
            <div style="background-color: {status_bg}; border: 1.5px solid {status_border}; border-left: 6px solid {status_border}; border-radius: 12px; padding: 18px 20px; color: {status_text}; margin-bottom: 14px; box-shadow: 0 3px 10px rgba(0,0,0,0.04);">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 12px; font-weight: 800; letter-spacing: 0.6px;">{status_label}</span>
                    <span style="font-size: 12px; font-weight: 700; opacity: 0.85;">Active: {st.session_state.get('active_preset', 'Custom')}</span>
                </div>
                <div style="font-size: 36px; font-weight: 800; margin: 6px 0 2px 0;">{predicted_rul:.0f} cycles remaining</div>
                <div style="font-size: 13.5px; opacity: 0.95; margin-bottom: 10px;">{status_desc}</div>
                <div style="display: flex; gap: 16px; font-size: 12.5px; font-weight: 600; border-top: 1px solid rgba(0,0,0,0.1); padding-top: 8px;">
                    <span>90% CI: [{lower_b:.0f} – {upper_b:.0f} cyc]</span>
                    <span>•</span>
                    <span>ΔT: {sim_temp - sim_amb:+.1f}°C</span>
                    <span>•</span>
                    <span>Life Used: {life_used_pct:.0f}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Health & Thermal Gauges
            g1, g2 = st.columns(2)
            with g1:
                st.caption(f"State of Health: **{sim_soh:.1f}%**")
                st.progress(min(1.0, max(0.0, sim_soh / 100.0)))
            with g2:
                thermal_load = min(1.0, max(0.0, (sim_temp + 10.0) / 65.0))
                st.caption(f"Thermal Load: **{sim_temp:.1f}°C**")
                st.progress(thermal_load)

            # Live Multi-Model Consensus Bar Chart
            fig_m, ax_m = plt.subplots(figsize=(6.2, 2.6), facecolor='#FFFFFF')
            ax_m.set_facecolor('#FFFFFF')
            m_names = list(model_preds.keys())
            m_vals = list(model_preds.values())
            colors = ['#2563EB' if n == 'LightGBM' else '#94A3B8' for n in m_names]
            bars = ax_m.barh(m_names[::-1], m_vals[::-1], color=colors[::-1], height=0.55, edgecolor='#64748B', linewidth=0.6)
            for bar, val in zip(bars, m_vals[::-1]):
                ax_m.text(val + max(m_vals) * 0.02 + 5, bar.get_y() + bar.get_height() / 2, f"{val:.0f}", va='center', fontsize=9.5, fontweight='bold', color='#0F172A')
            ax_m.set_xlim(0, max(m_vals) * 1.18 + 40)
            ax_m.set_title("Live Multi-Model Consensus (Predicted RUL Cycles)", fontsize=10.5, fontweight='bold', color='#0F172A', loc='left')
            ax_m.spines['top'].set_visible(False)
            ax_m.spines['right'].set_visible(False)
            ax_m.spines['left'].set_color('#CBD5E1')
            ax_m.spines['bottom'].set_color('#CBD5E1')
            ax_m.tick_params(colors='#334155', labelsize=9)
            ax_m.grid(axis='x', alpha=0.25, color='#94A3B8')
            plt.tight_layout()
            st.pyplot(fig_m)
            plt.close(fig_m)

            # Live SOH Sensitivity Curve from current point
            soh_sweep = np.linspace(65.0, 100.0, 15)
            sweep_preds = []
            for s_val in soh_sweep:
                row_s = build_feature_row(
                    sample_row, feature_cols, s_val, sim_cycle, sim_res,
                    sim_temp, sim_amb, sim_high_temp, sim_dod, sim_chem, sim_strat,
                    sim_c_rate, sim_discharge_rate, pipeline=pipeline, cap=sim_capacity
                )
                sweep_preds.append(float(np.clip(champion_model.predict(row_s)[0], 0, None)))

            fig_s, ax_s = plt.subplots(figsize=(6.2, 2.5), facecolor='#FFFFFF')
            ax_s.set_facecolor('#FFFFFF')
            ax_s.plot(soh_sweep, sweep_preds, color='#2563EB', lw=2.2, label='RUL vs. SOH Curve')
            ax_s.scatter([sim_soh], [predicted_rul], color='#F59E0B', s=75, zorder=5, edgecolor='#0F172A', linewidth=1.2, label='Current Operating Point')
            ax_s.set_title("Sensitivity: Predicted RUL Across State of Health (%)", fontsize=10.5, fontweight='bold', color='#0F172A', loc='left')
            ax_s.set_xlabel("State of Health (%)", fontsize=9, fontweight='bold', color='#334155')
            ax_s.set_ylabel("RUL (cycles)", fontsize=9, fontweight='bold', color='#334155')
            ax_s.spines['top'].set_visible(False)
            ax_s.spines['right'].set_visible(False)
            ax_s.spines['left'].set_color('#CBD5E1')
            ax_s.spines['bottom'].set_color('#CBD5E1')
            ax_s.tick_params(colors='#334155', labelsize=8.5)
            ax_s.grid(True, alpha=0.25, color='#94A3B8')
            ax_s.legend(loc='upper left', fontsize=8.5, frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1')
            plt.tight_layout()
            st.pyplot(fig_s)
            plt.close(fig_s)

    # TAB 2: FLEET TRAJECTORIES
    with tabs[1]:
        st.subheader("Battery Fleet Telemetry & Degradation Tracking")
        st.write("Filter unseen test battery packs, compare model forecasts, and zoom into specific cycle windows.")

        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            chem_filter = st.multiselect("Filter Chemistry", sorted(df['chemistry'].unique()), default=sorted(df['chemistry'].unique()))
        with f_col2:
            strat_filter = st.multiselect("Filter Usage Strategy", sorted(df['usage_strategy'].unique()), default=sorted(df['usage_strategy'].unique()))
        with f_col3:
            model_overlays = st.multiselect(
                "Overlay Model Forecasts",
                ["LightGBM", "HistGradientBoosting", "Random Forest", "Ridge Regression"],
                default=["LightGBM", "HistGradientBoosting"]
            )

        filtered_df = df[df['chemistry'].isin(chem_filter) & df['usage_strategy'].isin(strat_filter)]
        b_ids = sorted(filtered_df['battery_id'].unique())

        if not b_ids:
            st.warning("No test battery packs match the selected filters.")
        else:
            selected_b = st.selectbox("Select Test Battery Pack ID:", b_ids)
            b_data = filtered_df[filtered_df['battery_id'] == selected_b].sort_values('cycle_index')
            meta_row = b_data.iloc[0]

            if len(b_data) > 1:
                obs_range = st.slider(
                    "Observation Window Zoom (Cycle Step)",
                    min_value=1,
                    max_value=len(b_data),
                    value=(1, len(b_data))
                )
                b_view = b_data.iloc[obs_range[0] - 1 : obs_range[1]]
            else:
                b_view = b_data

            col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
            col_m1.info(f"**Chemistry:** {meta_row['chemistry']}")
            col_m2.info(f"**Manufacturer:** {meta_row['manufacturer']}")
            col_m3.info(f"**Usage:** {meta_row['usage_strategy']}")
            col_m4.info(f"**Climate:** {meta_row['climate_zone']}")
            col_m5.info(f"**Total Cycles:** {len(b_data)}")

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), facecolor='#FFFFFF')
            ax1.set_facecolor('#FFFFFF')
            ax2.set_facecolor('#FFFFFF')

            ax1.plot(b_view['cycle_index'], b_view['remaining_useful_cycles'], 'k-', lw=2.4, label='Actual RUL')
            overlay_styles = {
                "LightGBM": ("#1F6E6C", "--"),
                "HistGradientBoosting": ("#D97706", "-."),
                "Random Forest": ("#7C3AED", ":"),
                "Ridge Regression": ("#6B7280", "--"),
            }
            for m_name in model_overlays:
                col_color, col_ls = overlay_styles[m_name]
                ax1.plot(b_view['cycle_index'], b_view[f'pred_{m_name}'], color=col_color, linestyle=col_ls, lw=1.9, label=f'{m_name} Forecast')

            ax1.set_title(f'RUL Prediction Trajectory — Pack {selected_b}', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Cycle Index', fontweight='bold')
            ax1.set_ylabel('Remaining Cycles', fontweight='bold')
            ax1.legend(loc='upper right', frameon=True)
            ax1.grid(True, alpha=0.3)

            ax2.plot(b_view['cycle_index'], b_view['state_of_health_pct'], color='#2ca02c', lw=2.0, label='State of Health (%)')
            ax2.set_xlabel('Cycle Index', fontweight='bold')
            ax2.set_ylabel('SOH (%)', color='#2ca02c', fontweight='bold')
            ax2.tick_params(axis='y', labelcolor='#2ca02c')
            ax2.grid(True, alpha=0.3)

            ax2_twin = ax2.twinx()
            ax2_twin.plot(b_view['cycle_index'], b_view['internal_resistance_mohm'], color='#d62728', lw=2.0, linestyle=':', label='Internal Resistance (mΩ)')
            ax2_twin.set_ylabel('Internal Resistance (mΩ)', color='#d62728', fontweight='bold')
            ax2_twin.tick_params(axis='y', labelcolor='#d62728')

            ax2.set_title('SOH Decline & Ohmic Resistance Escalation', fontsize=12, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # TAB 3: BENCHMARKS & EXPLAINABILITY
    with tabs[2]:
        st.subheader("Model Benchmarks & Feature Importance")
        st.dataframe(benchmark_df.style.highlight_min(subset=['test_mae', 'test_rmse'], color='#d4edda').highlight_max(subset=['test_r2'], color='#d4edda'), use_container_width=True)

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            if (FIG_DIR / '14_model_benchmark_comparison.png').exists():
                st.image(str(FIG_DIR / '14_model_benchmark_comparison.png'), caption="Model Comparison across 4 Architectures")
            if (FIG_DIR / '17_error_by_lifecycle_phase.png').exists():
                st.image(str(FIG_DIR / '17_error_by_lifecycle_phase.png'), caption="Accuracy across Lifecycle Stages")
        with col_f2:
            if (FIG_DIR / '20_top_feature_importances.png').exists():
                st.image(str(FIG_DIR / '20_top_feature_importances.png'), caption="Top 20 Drivers of Battery Degradation")
            if (FIG_DIR / '18_error_by_chemistry_and_usage.png').exists():
                st.image(str(FIG_DIR / '18_error_by_chemistry_and_usage.png'), caption="Performance by Chemistry and Usage Strategy")

    # TAB 4: INTERNSHIP REPORT OVERVIEW
    with tabs[3]:
        st.subheader("📑 Project Overview & Engineering Methodology")
        st.markdown("""
        ### Project Summary: CellSense
        - **Objective:** Predict Remaining Useful Life (RUL) of Electric Vehicle battery packs using cycle-level sensor telemetry to support predictive maintenance and warranty planning.
        - **Data Integrity & Provenance:** Built on cycle-level telemetry across 200 battery packs. Group holdout splitting was strictly enforced at the battery level (118 Train vs. 26 Test) to prevent data leakage and ensure true real-world generalization.
        - **Leakage Safeguards:** Direct future labels (`remaining_useful_efc`, `eol_reached`) and battery IDs were excluded from predictors. Rolling statistics were lag-shifted by 1 cycle.
        - **Champion Model:** LightGBM regressor achieved **Test R² = 0.9657**, **Test MAE = 39.58 cycles**, with highest precision in the critical near-EOL window (**15.28 cycles median error**).
        """)


if __name__ == '__main__':
    main()
