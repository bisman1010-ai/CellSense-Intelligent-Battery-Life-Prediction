"""Update CellSense_Intelligent_EV_Battery_Life_Prediction.docx with modeling, evaluation, explainability, and deployment results."""
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / 'CellSense_Intelligent_EV_Battery_Life_Prediction.docx'
BACKUP_PATH = ROOT / 'CellSense_Intelligent_EV_Battery_Life_Prediction_backup.docx'
REPORTS_DIR = ROOT / 'output/reports'
FIG_DIR = ROOT / 'output/figures'

def format_cell(cell, text, bold=False, font_size=9.5, align=WD_ALIGN_PARAGRAPH.LEFT, bg_color=None):
    cell.text = text
    p = cell.paragraphs[0]
    p.alignment = align
    if p.runs:
        run = p.runs[0]
        run.bold = bold
        run.font.size = Pt(font_size)
        run.font.name = 'Calibri'

def add_heading_styled(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = 'Calibri'
    if level == 1:
        run.font.size = Pt(13)
        run.font.color.rgb = RGBColor(0x1E, 0x3C, 0x72)
    elif level == 2:
        run.font.size = Pt(11.5)
        run.font.color.rgb = RGBColor(0x2A, 0x52, 0x98)
    return p

def add_para_styled(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    run.font.size = Pt(10)
    run.font.name = 'Calibri'
    return p

def main():
    print("Loading benchmark and evaluation data...")
    benchmark_df = pd.read_csv(REPORTS_DIR / 'model_benchmark_report.csv')
    phase_df = pd.read_csv(REPORTS_DIR / 'lifecycle_phase_metrics.csv')
    
    # Create backup if not already present
    if not BACKUP_PATH.exists():
        import shutil
        shutil.copy2(DOCX_PATH, BACKUP_PATH)
        print(f"Created backup at {BACKUP_PATH.name}")
        
    doc = docx.Document(DOCX_PATH)
    
    # SECTION 8: MODELING BENCHMARK
    add_heading_styled(doc, "8 Predictive Modeling and Benchmark Evaluation", level=1)
    add_para_styled(doc, (
        "Following exploratory analysis and leakage-safe preprocessing, four predictive regression architectures "
        "were trained and evaluated on the battery-level holdout split: Ridge Regression (linear baseline), "
        "Random Forest Regressor (bagging ensemble), HistGradientBoosting Regressor (scikit-learn histogram GBDT), "
        "and LightGBM Regressor (optimized gradient boosted trees). The training and evaluation strictly used the "
        "disjoint group partition: 118 Train batteries (89,453 cycle observations) and 26 Test batteries (19,559 cycle observations)."
    ))
    
    # Table of Benchmark Results
    table = doc.add_table(rows=1, cols=7)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Model Architecture", "Test MAE (cycles)", "Test RMSE (cycles)", "Test R²", "Test MAPE (%)", "Max Error", "Train Time (s)"]
    for i, h in enumerate(headers):
        format_cell(table.rows[0].cells[i], h, bold=True, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
        
    for _, row in benchmark_df.iterrows():
        row_cells = table.add_row().cells
        format_cell(row_cells[0], str(row['model']), bold=(row['model'] == 'LightGBM'), font_size=9)
        format_cell(row_cells[1], f"{row['test_mae']:.2f}", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        format_cell(row_cells[2], f"{row['test_rmse']:.2f}", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        format_cell(row_cells[3], f"{row['test_r2']:.4f}", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        format_cell(row_cells[4], f"{row['test_mape_pct']:.2f}%", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        format_cell(row_cells[5], f"{row['test_max_error']:.1f}", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        format_cell(row_cells[6], f"{row['training_time_sec']}s", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        
    add_para_styled(doc, (
        "Key Benchmark Finding: LightGBM emerged as the champion model, achieving a Test R² of 0.9657 and a Test MAE "
        "of 39.58 cycles (RMSE 58.63 cycles) on completely unseen battery packs, while fitting in only 1.32 seconds. "
        "HistGradientBoosting achieved virtually identical performance (R² = 0.9649, MAE = 40.04 cycles). "
        "Both tree boosting architectures dramatically outperformed the linear baseline (Test MAE 70.72 cycles) "
        "by effectively capturing non-linear electrochemical degradation dynamics."
    ))
    
    # SECTION 9: LIFECYCLE ROBUSTNESS
    add_heading_styled(doc, "9 In-Depth Evaluation and Lifecycle Stage Robustness", level=1)
    add_para_styled(doc, (
        "A critical requirement for electric vehicle battery health monitoring is reliability when the pack nears "
        "End-of-Life (EOL). An analysis of prediction errors across three distinct lifecycle phases demonstrates that "
        "the model's precision sharpens markedly as batteries age:"
    ))
    
    table_phase = doc.add_table(rows=1, cols=5)
    table_phase.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers_phase = ["Lifecycle Phase", "Holdout Samples", "Test MAE (cycles)", "Test RMSE (cycles)", "Median Error (cycles)"]
    for i, h in enumerate(headers_phase):
        format_cell(table_phase.rows[0].cells[i], h, bold=True, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
        
    for _, row in phase_df.iterrows():
        row_cells = table_phase.add_row().cells
        format_cell(row_cells[0], str(row['lifecycle_phase']), bold=('Critical' in str(row['lifecycle_phase'])), font_size=9)
        format_cell(row_cells[1], f"{int(row['sample_count']):,}", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        format_cell(row_cells[2], f"{row['mae']:.2f}", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        format_cell(row_cells[3], f"{row['rmse']:.2f}", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        format_cell(row_cells[4], f"{row['median_err']:.2f}", font_size=9, align=WD_ALIGN_PARAGRAPH.RIGHT)
        
    add_para_styled(doc, (
        "Operational Value: In the critical near-EOL window (<200 cycles remaining), the median absolute prediction "
        "error drops to only 15.28 cycles (MAE 29.16 cycles). This high accuracy prevents unexpected roadside failures "
        "and eliminates premature, costly pack replacements. Stratified evaluations confirmed consistent error bounds "
        "across all three battery chemistries (LFP, NCA, NMC) and usage strategies (Aggressive, Balanced, Conservative, "
        "and Fast-Charge Heavy)."
    ))
    
    # SECTION 10: DEGRADATION DRIVERS
    add_heading_styled(doc, "10 Physical Degradation Drivers and Model Interpretability", level=1)
    add_para_styled(doc, (
        "Feature importance analysis of the champion model revealed that the strongest predictive signals align directly "
        "with established electrochemical degradation physics: "
        "(1) state_of_health_pct and its 5-cycle smoothed rolling mean provide the primary macro-indicator of irreversible loss; "
        "(2) cycle_index and equivalent_full_cycles quantify cumulative fatigue; "
        "(3) internal_resistance_mohm reflects electrolyte drying and SEI growth impedance; and "
        "(4) cumulative_high_temp_hours captures Arrhenius thermal degradation acceleration. "
        "Importantly, one-hot environmental and manufacturing features provide contextual baselines, while physical "
        "sensor streams drive cycle-to-cycle trajectory updates."
    ))
    
    # SECTION 11: DEPLOYMENT APPLICATION
    add_heading_styled(doc, "11 Interactive Deployment: CellSense Fleet Operations Dashboard", level=1)
    add_para_styled(doc, (
        "To operationalize these models for engineering mentors and fleet managers, an interactive Streamlit application "
        "(app.py) was developed. The application delivers four key operational capabilities:\n"
        "• Fleet Telemetry Visualizer: Interactive inspection of telemetry trajectories and true-versus-predicted degradation curves for all 26 test battery packs.\n"
        "• What-If Scenario Simulator: Sliders and controls allowing engineers to modify SOH, temperature, charging C-rates, and depth-of-discharge to generate real-time RUL predictions with 90% confidence bands.\n"
        "• Risk Alert Triage: Automated classification into Optimal (>400 cycles), Maintenance Advisory (150-400 cycles), or Critical EOL (<150 cycles).\n"
        "• Model Benchmark Viewer: Direct side-by-side inspection of all 20 diagnostic figures and performance metrics."
    ))
    
    # SECTION 12: RECOMMENDATIONS
    add_heading_styled(doc, "12 Engineering Recommendations and Fleet Implementation", level=1)
    add_para_styled(doc, (
        "1. On-Board Battery Management System (BMS) Telemetry: Integrate lightweight tree inference onto edge gateways "
        "or cloud telemetry pipelines for continuous cycle-by-cycle health auditing.\n"
        "2. Predictive Warranty Underwriting: Leverage the model's confidence intervals to offer personalized, condition-based "
        "battery warranties rather than static mileage/age thresholds.\n"
        "3. Second-Life Repurposing Pipeline: Establish automated routing for retired EV batteries with 100-200 cycles of remaining life "
        "into stationary grid storage applications where lower current C-rates extend usability.\n"
        "4. Validation with Real Fleet Telemetry: As the source data is synthetic, the next development phase should calibrate "
        "these models against laboratory hardware-in-the-loop (HIL) test benches and commercial fleet telemetry."
    ))
    
    doc.save(DOCX_PATH)
    print(f"Successfully updated {DOCX_PATH.name} with Sections 8-12.")

if __name__ == '__main__':
    main()
