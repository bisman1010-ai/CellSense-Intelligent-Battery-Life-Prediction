"""Run download, raw inspection, EDA, preprocessing, model training, evaluation, and report compilation in sequence."""
from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parent

SCRIPTS = [
    'download_data.py',
    'inspect_data.py',
    'eda.py',
    'preprocess.py',
    'train_models.py',
    'evaluate.py',
    'update_mentor_report.py'
]

def main():
    print("=" * 60)
    print("  CellSense: Intelligent EV Battery Life Prediction Pipeline")
    print("=" * 60)
    for script in SCRIPTS:
        print(f"\n>>> Running src/{script} ...")
        subprocess.run([sys.executable, str(ROOT / 'src' / script)], check=True)
    print("\n" + "=" * 60)
    print("  Full End-to-End Pipeline Completed Successfully!")
    print("  • Trained Models: output/models/")
    print("  • Evaluation Figures: output/figures/ (20 figures total)")
    print("  • Benchmark & Reports: output/reports/")
    print("  • Updated Mentor Document: CellSense_Intelligent_EV_Battery_Life_Prediction.docx")
    print("  • Interactive Dashboard: streamlit run app.py")
    print("=" * 60)

if __name__ == '__main__':
    main()
