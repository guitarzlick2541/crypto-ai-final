"""
scripts/analysis.py
====================
สคริปต์สร้างกราฟวิเคราะห์สำหรับรายงานวิจัย

กราฟที่สร้าง:
1. Actual vs Predicted price (แต่ละโมเดล/เหรียญ/timeframe)
2. Combined Actual vs LSTM vs GRU (แต่ละเหรียญ/timeframe)
3. Model Comparison Bar Chart (MAE, RMSE, MAPE)
4. Training Loss Curve (ถ้ามีไฟล์ history)

ผลลัพธ์จะบันทึกลงโฟลเดอร์ experiments/figures/

วิธีใช้:
    python scripts/analysis.py
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # ใช้ backend ที่ไม่ต้องการ GUI
import matplotlib.pyplot as plt

# Add project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

EXPERIMENTS_DIR = os.path.join(BASE_DIR, "experiments")
PREDICTIONS_DIR = os.path.join(EXPERIMENTS_DIR, "predictions")
HISTORY_DIR = os.path.join(EXPERIMENTS_DIR, "training_history")
FIGURES_DIR = os.path.join(EXPERIMENTS_DIR, "figures")

# สร้างโฟลเดอร์ figures
os.makedirs(FIGURES_DIR, exist_ok=True)

# ตั้งค่า matplotlib สำหรับภาพที่สวยงาม
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'figure.dpi': 150,
    'font.size': 11,
    'axes.grid': True,
    'grid.alpha': 0.3,
})


def plot_actual_vs_predicted():
    """
    สร้างกราฟเปรียบเทียบ Actual vs Predicted สำหรับทุกโมเดล
    """
    print("\n📊 [1/4] Generating Actual vs Predicted charts...")
    
    if not os.path.exists(PREDICTIONS_DIR):
        print("   ⚠️ No predictions directory found. Run evaluation first.")
        return
    
    prediction_files = [f for f in os.listdir(PREDICTIONS_DIR) if f.endswith("_predictions.csv")]
    
    if not prediction_files:
        print("   ⚠️ No prediction CSV files found.")
        return
    
    for filename in prediction_files:
        filepath = os.path.join(PREDICTIONS_DIR, filename)
        df = pd.read_csv(filepath)
        
        # ดึงข้อมูลจากชื่อไฟล์ (e.g., btc_lstm_1h_predictions.csv)
        parts = filename.replace("_predictions.csv", "").split("_")
        if len(parts) >= 3:
            coin, model_type, tf = parts[0].upper(), parts[1].upper(), parts[2]
        else:
            continue
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot
        ax.plot(df['actual'].values, label='Actual Price', color='#2196F3', linewidth=1.5, alpha=0.9)
        ax.plot(df['predicted'].values, label=f'{model_type} Predicted', color='#FF5722', linewidth=1.2, alpha=0.8, linestyle='--')
        
        ax.set_title(f'{model_type} Model — {coin}/USDT ({tf}) — Actual vs Predicted', fontweight='bold', fontsize=13)
        ax.set_xlabel('Time Steps (Test Set)')
        ax.set_ylabel('Price (USD)')
        ax.legend(loc='upper left', fontsize=10)
        ax.fill_between(range(len(df)), df['actual'], df['predicted'], alpha=0.1, color='gray')
        
        plt.tight_layout()
        
        output_path = os.path.join(FIGURES_DIR, f"{coin.lower()}_{model_type.lower()}_{tf}_actual_vs_predicted.png")
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {output_path}")


def plot_combined_predictions():
    """
    สร้างกราฟรวม Actual Price, LSTM Predicted, GRU Predicted ในกราฟเดียว
    สำหรับแต่ละเหรียญ/timeframe
    """
    print("\n📊 [2/4] Generating Combined Prediction charts (Actual vs LSTM vs GRU)...")
    
    if not os.path.exists(PREDICTIONS_DIR):
        print("   ⚠️ No predictions directory found. Run evaluation first.")
        return
    
    prediction_files = [f for f in os.listdir(PREDICTIONS_DIR) if f.endswith("_predictions.csv")]
    
    if not prediction_files:
        print("   ⚠️ No prediction CSV files found.")
        return
    
    # จัดกลุ่มไฟล์ตาม coin + timeframe
    groups = {}
    for filename in prediction_files:
        parts = filename.replace("_predictions.csv", "").split("_")
        if len(parts) >= 3:
            coin, model_type, tf = parts[0], parts[1], parts[2]
            key = (coin, tf)
            if key not in groups:
                groups[key] = {}
            groups[key][model_type.lower()] = filename
    
    for (coin, tf), model_files in groups.items():
        # ต้องมีทั้ง LSTM และ GRU
        if 'lstm' not in model_files or 'gru' not in model_files:
            print(f"   ⚠️ Skipping {coin.upper()}/{tf}: need both LSTM and GRU predictions.")
            continue
        
        # โหลดข้อมูล
        lstm_df = pd.read_csv(os.path.join(PREDICTIONS_DIR, model_files['lstm']))
        gru_df = pd.read_csv(os.path.join(PREDICTIONS_DIR, model_files['gru']))
        
        fig, ax = plt.subplots(figsize=(16, 7))
        
        # ใช้ timestamp เป็น x-axis ถ้ามี
        if 'timestamp' in lstm_df.columns:
            x_labels = pd.to_datetime(lstm_df['timestamp'])
            x_axis = range(len(x_labels))
        else:
            x_axis = range(len(lstm_df))
        
        # Plot Actual Price
        ax.plot(x_axis, lstm_df['actual'].values, 
                label='Actual Price', color='#2196F3', linewidth=2.0, alpha=0.95)
        
        # Plot LSTM Predicted
        ax.plot(x_axis, lstm_df['predicted'].values, 
                label='LSTM Predicted', color='#FF5722', linewidth=1.5, alpha=0.85, linestyle='--')
        
        # Plot GRU Predicted
        ax.plot(x_axis, gru_df['predicted'].values, 
                label='GRU Predicted', color='#4CAF50', linewidth=1.5, alpha=0.85, linestyle='-.')
        
        ax.set_title(f'{coin.upper()}/USDT ({tf}) — Actual vs LSTM vs GRU Predictions', 
                     fontweight='bold', fontsize=14)
        ax.set_xlabel('Time Steps (Test Set)', fontsize=11)
        ax.set_ylabel('Price (USD)', fontsize=11)
        ax.legend(loc='upper left', fontsize=11, framealpha=0.9)
        
        # เพิ่ม fill ระหว่าง LSTM กับ GRU เพื่อแสดงความแตกต่าง
        ax.fill_between(x_axis, lstm_df['predicted'].values, gru_df['predicted'].values, 
                        alpha=0.08, color='orange', label='_nolegend_')
        
        plt.tight_layout()
        
        output_path = os.path.join(FIGURES_DIR, f"{coin.lower()}_{tf}_combined_predictions.png")
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {output_path}")


def plot_model_comparison():
    """
    สร้าง Bar Chart เปรียบเทียบ MAE/RMSE/MAPE ของทุกโมเดล (รวม Baseline)
    """
    print("\n📊 [3/4] Generating Model Comparison chart...")
    
    report_path = os.path.join(EXPERIMENTS_DIR, "evaluation_report.csv")
    
    if not os.path.exists(report_path):
        print("   ⚠️ evaluation_report.csv not found. Run evaluation first.")
        return
    
    df = pd.read_csv(report_path)
    
    # สร้างชื่อ label สำหรับแต่ละ row
    df['label'] = df['model'] + '\n' + df['coin'] + ' ' + df['timeframe']
    
    # สร้างกราฟ 3 metrics
    metrics = ['mae', 'rmse', 'mape']
    metric_labels = ['MAE (Mean Absolute Error)', 'RMSE (Root Mean Squared Error)', 'MAPE (%)']
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    
    colors_map = {
        'LSTM': '#2196F3',
        'GRU': '#4CAF50',
        'Naive': '#FF9800',
        'SMA-10': '#9C27B0'
    }
    
    for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[idx]
        if metric not in df.columns:
            continue
        
        bars = ax.bar(
            range(len(df)), 
            df[metric].values,
            color=[colors_map.get(m, '#999') for m in df['model']],
            alpha=0.85,
            edgecolor='white',
            linewidth=0.5
        )
        
        ax.set_title(label, fontweight='bold', fontsize=12)
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df['label'].values, fontsize=7, rotation=45, ha='right')
        ax.set_ylabel(metric.upper())
        
        # เพิ่มค่าบน bar
        for bar, val in zip(bars, df[metric].values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01 * max(df[metric]),
                    f'{val:.2f}', ha='center', va='bottom', fontsize=7)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=m) for m, c in colors_map.items() if m in df['model'].values]
    fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=10, bbox_to_anchor=(0.5, 1.02))
    
    plt.suptitle('Model Performance Comparison (Including Baselines)', fontweight='bold', fontsize=14, y=1.05)
    plt.tight_layout()
    
    output_path = os.path.join(FIGURES_DIR, "model_comparison.png")
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Saved: {output_path}")


def plot_training_loss():
    """
    สร้างกราฟ Training Loss Curve จาก training history CSV
    """
    print("\n📊 [4/4] Generating Training Loss curves...")
    
    if not os.path.exists(HISTORY_DIR):
        print("   ⚠️ No training_history directory found.")
        print("   💡 Tip: Re-train models to generate history files.")
        return
    
    history_files = [f for f in os.listdir(HISTORY_DIR) if f.endswith("_history.csv")]
    
    if not history_files:
        print("   ⚠️ No training history CSV files found.")
        return
    
    for filename in history_files:
        filepath = os.path.join(HISTORY_DIR, filename)
        df = pd.read_csv(filepath)
        
        # ดึงข้อมูลจากชื่อไฟล์ (e.g., lstm_btc_1h_history.csv)
        parts = filename.replace("_history.csv", "").split("_")
        if len(parts) >= 3:
            model_type, coin, tf = parts[0].upper(), parts[1].upper(), parts[2]
        else:
            continue
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        if 'loss' in df.columns:
            ax.plot(df['loss'], label='Training Loss', color='#2196F3', linewidth=1.5)
        if 'val_loss' in df.columns:
            ax.plot(df['val_loss'], label='Validation Loss', color='#FF5722', linewidth=1.5, linestyle='--')
        
        ax.set_title(f'{model_type} Model — {coin} ({tf}) — Training Loss Curve', fontweight='bold', fontsize=13)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (MSE)')
        ax.legend(fontsize=10)
        
        plt.tight_layout()
        
        output_path = os.path.join(FIGURES_DIR, f"{model_type.lower()}_{coin.lower()}_{tf}_loss_curve.png")
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {output_path}")


if __name__ == "__main__":
    print("=" * 60)
    print(" RESEARCH ANALYSIS — Generating Figures")
    print("=" * 60)
    
    plot_actual_vs_predicted()
    plot_combined_predictions()
    plot_model_comparison()
    plot_training_loss()
    
    print("\n" + "=" * 60)
    print(f" ✅ All figures saved to: {FIGURES_DIR}")
    print("=" * 60)
