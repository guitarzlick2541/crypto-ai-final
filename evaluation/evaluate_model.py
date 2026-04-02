"""
evaluation/evaluate_model.py
============================
สคริปต์ประเมินผลสำหรับงานวิจัย Crypto AI (ระดับปริญญาตรี)

สคริปต์นี้จัดการการประเมินผลโมเดล AI อย่างเป็นระบบ
ดำเนินการดังนี้:
1. โหลดโมเดลที่ฝึกแล้ว (LSTM, GRU) และ Scalers
2. โหลดข้อมูลดิบและเตรียม Test Set
3. สร้างการทำนายบนข้อมูลที่ไม่เคยเห็น (Test Set)
4. บันทึกผลการทดลองทางตรรกะ (ค่าจริง vs ค่าทำนาย) ไปยัง `experiments/`
5. คำนวณตัวชี้วัดทางสถิติ (MAE, RMSE, MAPE) และบันทึกลงไฟล์ `evaluation_report.csv`

ผู้เขียน: AI Engineer & Researcher
"""

import os
import sys
import pandas as pd
import joblib
import numpy as np
import math
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error

# เพิ่ม project root เข้าไปใน path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import config
from evaluation.trading_metrics import calculate_directional_accuracy, calculate_trading_metrics, print_trading_report  # FIXED: Added trading metrics
from train.preprocessing import DataProcessor

# ---------------------------------------------------------
# ค่าคงที่และการตั้งค่า (CONSTANTS & CONFIG)
# ---------------------------------------------------------
EXPERIMENT_DIR = config.RESULT_DIR
RESULT_DIR = config.RESULT_DIR
REPORT_FILE = os.path.join(EXPERIMENT_DIR, "evaluation_report.csv")

from evaluation.metrics import calculate_mape  # ใช้จาก metrics.py เป็นแหล่งเดียว

def ensure_directories():
    """ตรวจสอบว่ามีโฟลเดอร์ที่จำเป็นอยู่หรือไม่"""
    for directory in [EXPERIMENT_DIR, RESULT_DIR]:
        if not os.path.exists(directory):
            print(f" Creating directory: {directory}")
            os.makedirs(directory, exist_ok=True)

def evaluate_models():
    """
    กระบวนการประเมินผลหลัก (Main Evaluation Workflow)
    วนลูปผ่านทุกเหรียญ (Coins), ช่วงเวลา (Timeframes), และโมเดล (Models)
    """
    ensure_directories()
    
    # ลิสต์สำหรับเก็บผลสรุปตัวชี้วัด
    summary_results = []
    
    models_to_eval = [
        {"type": "LSTM", "prefix": "lstm"},
        {"type": "GRU", "prefix": "gru"}
    ]

    print("=" * 60)
    print(" STARTING RESEARCH EVALUATION")
    print("=" * 60)

    for coin in config.COINS:
        for tf in config.TIMEFRAMES:
            print(f"\nProcessing Dataset: {coin.upper()} ({tf})")
            
            # 1. โหลดข้อมูล (Load Data)
            processor = DataProcessor()
            try:
                # โหลด dataframe ดิบเพื่อดึง timestamps
                df_raw = processor.load_data(coin, tf)
                timestamps = df_raw['timestamp'].values
                
                # เตรียมข้อมูล (Scaling) โดยแบ่ง Train/Test ก่อน Fit (FIXED: Prevent Leakage)
                # ใช้ get_train_test_data แทน prepare_data
                train_scaled, test_scaled, scaler = processor.get_train_test_data(df_raw)
                
                # สร้าง Sliding Window สำหรับ Test Set
                # หมายเหตุ: เราสนใจเฉพาะ Test Set ในการ evaluate
                X_test, y_test = processor.create_sliding_window(test_scaled)
                
                # คำนวณ Timestamps สำหรับ Test Set
                # train_scaled size = train_size
                # test_scaled size = len(df) - train_size
                # Sliding window เริ่มที่ index = window_size ใน test_scaled
                # ดังนั้น global index = train_size + window_size
                train_size = len(train_scaled)
                window_size = config.WINDOW_SIZE
                
                test_start_index = train_size + window_size
                test_timestamps = timestamps[test_start_index:]
                
                # ตรวจสอบขนาด (Alignment Check)
                if len(test_timestamps) != len(y_test):
                    diff = len(test_timestamps) - len(y_test)
                    # print(f"   ⚠️ Adjusting timestamps: {len(test_timestamps)} -> {len(y_test)}")
                    test_timestamps = test_timestamps[:len(y_test)]

            except Exception as e:
                print(f"   ❌ Error loading/processing data: {e}")
                import traceback
                traceback.print_exc()
                continue
            
            # ---------------------------------------------------------
            # 2. ประเมิน Baseline Models (Naive Forecast + SMA)
            # ---------------------------------------------------------
            # Inverse transform y_test กลับเป็นราคาจริงสำหรับ baseline
            scaler_path_base = os.path.join(config.MODEL_DIR, f"scaler_{coin.lower()}_{tf}.save")
            if os.path.exists(scaler_path_base):
                scaler_base = joblib.load(scaler_path_base)
                y_test_actual_base = scaler_base.inverse_transform(y_test.reshape(-1, 1)).flatten()
            else:
                print(f"   ⚠️ Scaler not found, skipping baselines")
                y_test_actual_base = None
            
            if y_test_actual_base is not None and len(y_test_actual_base) > 1:
                # --- Naive Forecast: ใช้ราคาก่อนหน้าเป็นค่าทำนาย ---
                naive_preds = np.roll(y_test_actual_base, 1)  # shift ไปข้างหน้า 1
                naive_preds[0] = y_test_actual_base[0]  # ค่าแรกไม่มีค่าก่อนหน้า
                
                naive_mae = mean_absolute_error(y_test_actual_base[1:], naive_preds[1:])
                naive_rmse = np.sqrt(mean_squared_error(y_test_actual_base[1:], naive_preds[1:]))
                naive_mape = calculate_mape(y_test_actual_base[1:], naive_preds[1:])
                naive_dir_acc = calculate_directional_accuracy(y_test_actual_base, naive_preds)
                
                print(f"    📌 Baseline Naive: MAE={naive_mae:.4f}, RMSE={naive_rmse:.4f}, DirAcc={naive_dir_acc:.2f}%")
                summary_results.append({
                    "model": "Naive",
                    "timeframe": tf,
                    "coin": coin.upper(),
                    "mae": round(naive_mae, 4),
                    "rmse": round(naive_rmse, 4),
                    "mape": round(naive_mape, 4),
                    "dir_acc": round(naive_dir_acc, 2),
                    "sharpe": 0, "max_dd": 0, "win_rate": 0, "total_return": 0
                })
                
                # --- SMA-10: Simple Moving Average (10 periods) ---
                sma_window = 10
                sma_preds = np.array([
                    np.mean(y_test_actual_base[max(0, i-sma_window):i]) if i >= sma_window
                    else np.mean(y_test_actual_base[:i+1])
                    for i in range(len(y_test_actual_base))
                ])
                
                sma_mae = mean_absolute_error(y_test_actual_base[sma_window:], sma_preds[sma_window:])
                sma_rmse = np.sqrt(mean_squared_error(y_test_actual_base[sma_window:], sma_preds[sma_window:]))
                sma_mape = calculate_mape(y_test_actual_base[sma_window:], sma_preds[sma_window:])
                sma_dir_acc = calculate_directional_accuracy(y_test_actual_base, sma_preds)
                
                print(f"    📌 Baseline SMA-10: MAE={sma_mae:.4f}, RMSE={sma_rmse:.4f}, DirAcc={sma_dir_acc:.2f}%")
                summary_results.append({
                    "model": "SMA-10",
                    "timeframe": tf,
                    "coin": coin.upper(),
                    "mae": round(sma_mae, 4),
                    "rmse": round(sma_rmse, 4),
                    "mape": round(sma_mape, 4),
                    "dir_acc": round(sma_dir_acc, 2),
                    "sharpe": 0, "max_dd": 0, "win_rate": 0, "total_return": 0
                })
            
            # 2. ประเมินผลแต่ละโมเดล (Evaluate each model)
            for m in models_to_eval:
                model_type = m["type"]
                prefix = m["prefix"]
                
                model_filename = f"{prefix}_{coin.lower()}_{tf}.h5"
                scaler_filename = f"scaler_{coin.lower()}_{tf}.save"
                
                model_path = os.path.join(config.MODEL_DIR, model_filename)
                scaler_path = os.path.join(config.MODEL_DIR, scaler_filename)
                
                if not os.path.exists(model_path):
                    print(f"   ⚠️  Model not found: {model_filename}")
                    continue
                    
                try:
                    # โหลดโมเดล และ Scaler (Load model & Scaler)
                    model = load_model(model_path, compile=False)
                    scaler = joblib.load(scaler_path)
                    
                    # ทำนาย (Predict)
                    print(f"    Evaluating {model_type}...")
                    preds_scaled = model.predict(X_test, verbose=0)
                    
                    # แปลงค่ากลับ (Inverse Transform)
                    preds_actual = scaler.inverse_transform(preds_scaled)
                    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
                    
                    # Flatten เพื่อลง DataFrame
                    preds_series = preds_actual.flatten()
                    actual_series = y_test_actual.flatten()
                    
                    # 3. บันทึกผลการทดลอง (ไฟล์ Predictions)
                    predictions_dir = os.path.join(EXPERIMENT_DIR, "predictions")
                    os.makedirs(predictions_dir, exist_ok=True)
                    
                    experiment_filename = f"{coin.lower()}_{model_type.lower()}_{tf}_predictions.csv"
                    experiment_path = os.path.join(predictions_dir, experiment_filename)
                    
                    df_experiment = pd.DataFrame({
                        "timestamp": test_timestamps,
                        "actual": actual_series,
                        "predicted": preds_series
                    })
                    
                    df_experiment.to_csv(experiment_path, index=False)
                    print(f"       Saved usage log: {experiment_path}")
                    
                    # 4. คำนวณตัวชี้วัด (Calculate Metrics)
                    mae = mean_absolute_error(actual_series, preds_series)
                    rmse = np.sqrt(mean_squared_error(actual_series, preds_series))
                    mape = calculate_mape(actual_series, preds_series)
                    
                    # FIXED: เพิ่ม Trading Metrics พร้อม timeframe ที่ถูกต้อง
                    dir_acc = calculate_directional_accuracy(actual_series, preds_series)
                    trading_metrics = calculate_trading_metrics(actual_series, preds_series, timeframe=tf)
                    
                    # เพิ่มลงในผลสรุป (Add to summary)
                    summary_results.append({
                        "model": model_type,
                        "timeframe": tf,
                        "coin": coin.upper(),
                        "mae": round(mae, 4),
                        "rmse": round(rmse, 4),
                        "mape": round(mape, 4),
                        "dir_acc": round(dir_acc, 2),  # FIXED: Added directional accuracy
                        "sharpe": round(trading_metrics['sharpe_ratio'], 2),  # FIXED: Added Sharpe
                        "max_dd": round(trading_metrics['max_drawdown_pct'], 2),  # FIXED: Added Max DD
                        "win_rate": round(trading_metrics['win_rate_pct'], 2),  # FIXED: Added Win Rate
                        "total_return": round(trading_metrics['total_return_pct'], 2)  # FIXED: Added Return
                    })
                    
                except Exception as e:
                    print(f"      ❌ Evaluation failed: {e}")
                    import traceback
                    traceback.print_exc()

    # 5. บันทึกรายงานสรุป (Save Summary Report)
    if summary_results:
        df_summary = pd.DataFrame(summary_results)
        
        # บันทึกรายงานหลัก
        df_summary.to_csv(REPORT_FILE, index=False)
        
        print("\n" + "=" * 60)
        print(" EVALUATION SUMMARY (Saved to evaluation_report.csv)")
        print("=" * 60)
        print(df_summary)
        
        # หาโมเดลที่ดีที่สุด (Determine best model)
        best_model_idx = df_summary['mape'].idxmin()
        best_model = df_summary.loc[best_model_idx]
        print("\n BEST PERFORMING MODEL:")
        print(f"   {best_model['model']} on {best_model['coin']} ({best_model['timeframe']})")
        print(f"   MAPE: {best_model['mape']}%")
        
        # สร้าง README สำหรับ experiments
        readme_path = os.path.join(EXPERIMENT_DIR, "README.md")
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write("# ผลการทดลอง (Experimental Results)\n\n")
            f.write("โฟลเดอร์นี้เก็บข้อมูลผลลัพธ์การทำนายดิบ (Raw Prediction) ของแต่ละโมเดล\n\n")
            f.write("## รูปแบบไฟล์ (File Format)\n")
            f.write("- **ชื่อไฟล์**: `{coin}_{model}_{timeframe}_predictions.csv`\n")
            f.write("- **คอลัมน์**:\n")
            f.write("  - `timestamp`: วันและเวลาของข้อมูล\n")
            f.write("  - `actual`: ราคาปิดจริง\n")
            f.write("  - `predicted`: ราคาที่ทำนายโดยโมเดล AI\n")
            
    else:
        print("\n❌ No models were evaluated successfully.")

if __name__ == "__main__":
    evaluate_models()
