# ระบบเว็บไซต์วิเคราะห์แนวโน้มราคาคริปโตเคอร์เรนซีด้วยปัญญาประดิษฐ์
**Cryptocurrency Price Trend Analysis System using Artificial Intelligence**

## 1. บทนำและภาพรวม (Project Overview)
โปรเจคนี้เป็นการพัฒนาระบบวิเคราะห์และพยากรณ์ราคาคริปโตเคอร์เรนซี (Cryptocurrency) ในระยะสั้น โดยมุ่งเน้นการเปรียบเทียบประสิทธิภาพของแบบจำลอง Deep Learning ประเภท **Recurrent Neural Networks (RNNs)** สองสถาปัตยกรรม ได้แก่ **Long Short-Term Memory (LSTM)** และ **Gated Recurrent Unit (GRU)**

ระบบถูกออกแบบมาให้ทำงานแบบ End-to-End ตั้งแต่การดึงข้อมูลราคาย้อนหลัง (Historical Data), การประมวลผลข้อมูล (Preprocessing), การฝึกสอนโมเดล (Training), จนถึงการนำไปใช้งานจริงผ่านเว็บแอปพลิเคชัน (Web Interface) ที่แสดงผลการพยากรณ์แบบ Real-time

---

## 2. วัตถุประสงค์ของโครงการ (Objectives)
1. เพื่อศึกษาและเปรียบเทียบประสิทธิภาพระหว่างโมเดล LSTM และ GRU ในการพยากรณ์ราคา Cryptocurrency (BTC, ETH)
2. เพื่อพัฒนาระบบต้นแบบ (Prototype) ที่สามารถแสดงผลแนวโน้มราคาและคำแนะนำการลงทุนเบื้องต้นได้
3. เพื่อประยุกต์ใช้ความรู้ด้าน Deep Learning และ Software Engineering ในการแก้ปัญหาจริงทางเศรษฐศาสตร์ดิจิทัล

---

## 3. ขอบเขตของระบบ (Scope)
*   **ข้อมูลนำเข้า:** ข้อมูลราคาปิด (Close Price) ย้อนหลังจากกระดานเทรด Binance
*   **เหรียญที่รองรับ:** Bitcoin (BTC) และ Ethereum (ETH)
*   **ช่วงเวลา (Timeframe):** 1 ชั่วโมง (1h) และ 4 ชั่วโมง (4h)
*   **แบบจำลอง:** LSTM และ GRU
*   **ผลลัพธ์:** ราคาที่คาดการณ์ในแท่งเทียนถัดไป (Next Candle Prediction) และแนวโน้ม (Bullish/Bearish)

---

## 4. โครงสร้างโปรเจค (Project Structure)
ระบบถูกจัดเก็บและแยกส่วนการทำงานตามหลักการ Software Engineering ดังนี้:

```
crypto-ai-research/
├── data/                   # จัดการข้อมูลนำเข้า
│   ├── raw/                # เก็บไฟล์ CSV ข้อมูลราคาย้อนหลัง
│   └── download_data.py    # สคริปต์สำหรับดึงข้อมูลจาก Binance API
├── train/                  # โมดูลสำหรับการฝึกสอนโมเดล (Machine Learning Pipeline)
│   ├── config.py           # การตั้งค่า Hyperparameters (Epochs, Batch size)
│   ├── preprocessing.py    # การทำความสะอาดข้อมูลและ Normalization (MinMax Scaling)
│   ├── train_model.py      # โค้ดหลักในการสร้างและเทรนโมเดล LSTM/GRU (พร้อม Random Seed)
│   └── run_training.py     # สคริปต์ควบคุมการรัน Experiment ทั้งหมด
├── inference/              # โมดูลสำหรับการนำโมเดลไปใช้งาน (Inference Engine)
│   ├── load_model.py       # จัดการการโหลดไฟล์ .h5 และ Scaler
│   └── predictor_fixed.py  # ระบบพยากรณ์ Real-time (พร้อม Retry Logic และ Validation)
├── evaluation/             # การประเมินผล
│   ├── evaluate_model.py   # สคริปต์คำนวณค่า Error + Baseline Models
│   ├── metrics.py          # ฟังก์ชัน MAE, RMSE, MAPE
│   └── trading_metrics.py  # Directional Accuracy, Sharpe Ratio, Win Rate
├── web/                    # ส่วนต่อประสานผู้ใช้ (User Interface)
│   ├── app.py              # Flask Server และ API Endpoints
│   ├── templates/          # HTML Files (Dashboard, Health Check)
│   └── static/             # CSS และ JavaScript (Chart.js)
├── models/                 # ที่เก็บไฟล์ Model (.h5) และ Scaler (.save)
├── experiments/            # บันทึกผลการทดลอง (Logs, CSV Reports, Figures)
├── tests/                  # Unit Tests
│   └── test_fixed_predictor.py
└── scripts/                # สคริปต์ทดสอบและวิเคราะห์
    ├── test_inference.py   # เทสต์ระบบ Inference
    ├── debug_chart.py      # เทสต์การดึงข้อมูลกราฟ
    └── analysis.py         # สร้างกราฟวิเคราะห์สำหรับรายงาน
```

---

## 5. หลักการทำงานของระบบ (System Workflow)

### Phase 1: Data Preparation
*   ดึงข้อมูล OHLCV (Open, High, Low, Close, Volume) ผ่าน Binance API
*   ทำ **Data Normalization** โดยใช้ `MinMaxScaler` เพื่อปรับค่าให้อยู่ในช่วง 0-1
*   ทำ **Sliding Window Technique** เพื่อแปลงข้อมูล Time-series เป็นรูปแบบ Supervised Learning (X=60 แท่งก่อนหน้า, y=ราคาถัดไป)
*   แบ่งข้อมูลเป็น Training Set (80%) และ Test Set (20%) โดยไม่มีการสลับลำดับเวลา (No Shuffle)

### Phase 2: Model Training
*   **LSTM Model:** ประกอบด้วย LSTM Layers 2 ชั้น (Units=50) และ Dropout Layers (0.2) เพื่อป้องกัน Overfitting
*   **GRU Model:** โครงสร้างคล้ายกันแต่เปลี่ยน Layer หลักเป็น GRU
*   ใช้ **Adam Optimizer** และ **Mean Squared Error (MSE)** เป็น Loss Function

### Phase 3: Inference & Serving
*   ระบบ Frontend Request ข้อมูลไปยัง Flask API
*   Backend ดึงข้อมูลราคา Real-time ล่าสุด 60 แท่งเทียน
*   ทำการ Scale ข้อมูลเข้าสู่ Range 0-1 โดยใช้ Scaler ตัวเดียวกับที่ใช้ตอนเทรน (**Prevent Data Leakage**)
*   โมเดลประมวลผลและทำนายราคา
*   Inverse Transform ค่ากลับมาเป็นราคาจริง ($USD) และส่งกลับไปยัง Frontend

---

## 6. เทคโนโลยีและเครื่องมือ (Tech Stack)
*   **Programming Language:** Python 3.9+
*   **Deep Learning Framework:** TensorFlow / Keras
*   **Data Processing:** Pandas, NumPy, Scikit-learn
*   **Web Framework:** Flask
*   **Frontend Library:** HTML5, CSS3, JavaScript, Chart.js
*   **External API:** Binance Public Data API

---

## 7. วิธีการใช้งานระบบ (How to Run)

### 7.1 การติดตั้ง (Installation)
1. Clone โปรเจคและติดตั้ง Library ที่จำเป็น
   ```bash
   pip install -r requirements.txt
   ```

### 7.2 การเตรียมข้อมูลและฝึกสอนโมเดล (Data & Training)
หากต้องการเทรนโมเดลใหม่ด้วยข้อมูลล่าสุด:
1. ดาวน์โหลดข้อมูล:
   ```bash
   python data/download_data.py
   ```
2. รันกระบวนการเทรน (ระบบจะเทรนทั้ง LSTM และ GRU สำหรับทุกเหรียญ):
   ```bash
   python train/run_training.py
   ```
   *ไฟล์โมเดลจะถูกบันทึกที่โฟลเดอร์ `models/`*

### 7.3 การรันเว็บแอปพลิเคชัน (Deployment)
1. รัน Flask Server:
   ```bash
   python web/app.py
   ```
2. เปิด Browser และเข้าใช้งานที่:
   `http://localhost:5000`

---

## 8. การประเมินผล (Evaluation Metrics)
ระบบใช้ตัวชี้วัดทางสถิติเพื่อวัดประสิทธิภาพความแม่นยำ:

1.  **MAE (Mean Absolute Error):** ค่าเฉลี่ยความคลาดเคลื่อนสัมบูรณ์ (ยิ่งน้อยยิ่งดี)
2.  **RMSE (Root Mean Squared Error):** รากที่สองของค่าเฉลี่ยความคลาดเคลื่อนกำลังสอง (เน้นการลงโทษ error ที่มีค่ามาก)
3.  **MAPE (Mean Absolute Percentage Error):** ค่าเฉลี่ยความผิดพลาดคิดเป็นร้อยละ
4.  **Directional Accuracy:** ความแม่นยำในการทำนายทิศทางราคา (ขึ้น/ลง)

นอกจากนี้ ระบบยังมีการเปรียบเทียบกับ **Baseline Models** (ได้แก่ Naive Forecast และ Simple Moving Average) เพื่อพิสูจน์ว่าโมเดล Deep Learning มีประสิทธิภาพดีกว่าวิธีการพื้นฐาน

การประเมินผลด้วยชุดข้อมูลทดสอบ (Test Set) สามารถทำได้โดยรัน:
```bash
python evaluation/evaluate_model.py
```

---

## 9. ผลการทดลอง (Experimental Results)

### 9.1 ผลการทำนายราคา Bitcoin (BTC)

| Model | Timeframe | MAE ($) | RMSE ($) | MAPE (%) | Directional Accuracy (%) |
|-------|-----------|---------|----------|----------|-------------------------|
| **Naive** | **1h** | **296.74** | **413.81** | **0.45** | — |
| SMA-10 | 1h | 705.38 | 878.96 | 1.07 | — |
| **GRU** | **1h** | **488.80** | **660.06** | **0.74** | **51.08** |
| LSTM | 1h | 826.17 | 1,070.74 | 1.26 | 51.08 |
| Naive | 4h | 620.08 | 816.99 | 0.92 | — |
| SMA-10 | 4h | 1,077.31 | 1,309.95 | 1.60 | — |
| GRU | 4h | 942.12 | 1,212.03 | 1.40 | 47.48 |
| LSTM | 4h | 1,539.09 | 1,848.24 | 2.29 | 50.36 |

### 9.2 ผลการทำนายราคา Ethereum (ETH)

| Model | Timeframe | MAE ($) | RMSE ($) | MAPE (%) | Directional Accuracy (%) |
|-------|-----------|---------|----------|----------|-------------------------|
| **Naive** | **1h** | **11.01** | **15.54** | **0.56** | — |
| SMA-10 | 1h | 29.09 | 36.83 | 1.49 | — |
| **GRU** | **1h** | **21.25** | **28.97** | **1.09** | **47.48** |
| LSTM | 1h | 34.03 | 44.06 | 1.74 | 46.04 |
| Naive | 4h | 22.03 | 28.58 | 1.12 | — |
| SMA-10 | 4h | 45.16 | 55.97 | 2.30 | — |
| GRU | 4h | 39.50 | 49.46 | 2.00 | 45.32 |
| LSTM | 4h | 63.43 | 75.11 | 3.23 | 47.48 |

### 9.3 ข้อค้นพบและสรุปผล (Key Findings)

1.  **Naive Forecast ยังคงทำ MAE ได้ต่ำที่สุด:** เนื่องจากตลาด Crypto มีลักษณะ Random Walk ในระยะสั้น ทำให้การใช้ราคาก่อนหน้า (Naive) มี error ต่ำ ซึ่งเป็นปรากฏการณ์ปกติในงานวิจัย Time-series
2.  **GRU ทำงานได้ดีกว่า LSTM ในทุกกรณี:** GRU มีค่า MAE, RMSE, MAPE ต่ำกว่า LSTM ทั้ง BTC และ ETH ทุก Timeframe โดย GRU BTC 1h มี MAPE เพียง 0.74% (เทียบกับ LSTM 1.26%)
3.  **GRU เอาชนะ SMA-10 ได้:** ในทุกกรณี GRU มี error ต่ำกว่า SMA-10 แสดงว่า Deep Learning สามารถเรียนรู้ patterns ที่ซับซ้อนกว่าค่าเฉลี่ยเคลื่อนที่
4.  **Timeframe 1h ดีกว่า 4h:** ทั้งสองโมเดลทำงานได้ดีกว่าเมื่อใช้ Timeframe 1 ชั่วโมง เนื่องจากมีข้อมูลจำนวนมากกว่าและความผันผวนต่ำกว่า
5.  **Directional Accuracy ใกล้เคียง 50%:** แสดงว่าการทำนายทิศทางราคายังเป็นความท้าทาย ซึ่งเป็นลักษณะทั่วไปของตลาด Crypto ที่มี Random Walk characteristics สูง

### 9.4 การสร้างกราฟวิเคราะห์ (Analysis Visualization)
สามารถสร้างกราฟสำหรับรายงานวิจัยได้โดยรัน:
```bash
python scripts/analysis.py
```
*ผลลัพธ์: กราฟ Actual vs Predicted, Model Comparison, และ Training Loss Curve จะถูกบันทึกไว้ที่โฟลเดอร์ `experiments/figures/`*

---

## 10. ระบบทดสอบ (Testing Verification)
เพื่อให้มั่นใจว่าระบบทำงานได้ถูกต้องและปราศจากข้อผิดพลาดร้ายแรง (Critical Bugs) โครงการนี้ได้จัดทำโมดูลทดสอบไว้ดังนี้:

### 10.1 การทดสอบระบบ Inference (Inference System Test)
ใช้สำหรับตรวจสอบความถูกต้องของการโหลดโมเดล Logic การพยากรณ์ และการเชื่อมต่อ Scaler:
```bash
python scripts/test_inference.py
```
*สิ่งที่ตรวจสอบ:* `Model Loading`, `Input Validation`, `Scaler Consistency`, `Prediction Output`

### 10.2 การทดสอบข้อมูลกราฟ (Chart Data Test)
ใช้สำหรับตรวจสอบการดึงข้อมูลจาก Binance API เพื่อแสดงผลกราฟ และยืนยันว่าราคาที่ได้เป็นราคาจริง (Real USD) ไม่ใช่ค่าที่ถูก Normalize:
```bash
python scripts/debug_chart.py
```
*สิ่งที่ตรวจสอบ:* `API Connectivity`, `Data Integrity`, `Price Scaling Logic`

### 10.3 การทดสอบเชิงลึก (Advanced Unit Test)
สำหรับนักพัฒนาที่ต้องการตรวจสอบทุกฟังก์ชันอย่างละเอียด (Unit Test) ครอบคลุมถึง Input Validation, Health Check และ API Endpoints:
```bash
python tests/test_fixed_predictor.py
```
*สิ่งที่ตรวจสอบ:* `Full System Health`, `Edge Cases`, `Scaler Integrity`, `API Response Status`

---

## 11. ข้อจำกัดของระบบ (Limitations)
1.  **การพึ่งพาข้อมูลในอดีต:** โมเดลเรียนรู้จากพฤติกรรมราคาในอดีต (Technical Analysis) เท่านั้น ไม่ได้นำปัจจัยข่าวสาร (Fundamental/Sentiment) มาวิเคราะห์
2.  **สภาวะตลาดผันผวนรุนแรง:** ในช่วงที่ตลาดมีความผันผวนสูงผิดปกติ (Market Crash/Pump) ความแม่นยำอาจลดลง
3.  **API Rate Limit:** การดึงข้อมูล Real-time อาจถูกจำกัดจำนวนครั้งจากทาง Binance หากมีการ Request ถี่เกินไป

---

## 12. หมายเหตุ (Note)
โครงการนี้เป็นส่วนหนึ่งของการศึกษาและวิจัยเพื่อการเรียนรู้ ไม่แนะนำให้ใช้อ้างอิงสำหรับการลงทุนจริงที่มีความเสี่ยงสูง ผู้พัฒนามิได้มีเจตนาชักชวนให้ลงทุนในสินทรัพย์ดิจิทัลแต่อย่างใด
