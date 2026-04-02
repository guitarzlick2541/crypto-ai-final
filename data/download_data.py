"""
Download Historical Crypto Data from Binance API
==================================================
ดาวน์โหลดข้อมูลราคา BTC และ ETH ย้อนหลัง 3 ปี จาก Binance API

Binance API จำกัด 1000 แท่งเทียนต่อ request ดังนั้นต้องวนลูป
โดยใช้ startTime เพื่อดึงข้อมูลทั้งหมดให้ครบ 3 ปี

Usage:
    python data/download_data.py
"""

import requests
import pandas as pd
import os
import time
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
os.makedirs(DATA_DIR, exist_ok=True)

# ANSI color codes
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RED = "\033[91m"
RESET = "\033[0m"

# Configuration
YEARS = 3  # จำนวนปีที่ต้องการดึงข้อมูลย้อนหลัง
LIMIT_PER_REQUEST = 1000  # Binance API limit
BINANCE_API_URL = "https://api.binance.com/api/v3/klines"

# Interval -> milliseconds mapping
INTERVAL_MS = {
    "1m": 60 * 1000,
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "30m": 30 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}


def download(symbol, interval, filename, years=YEARS):
    """
    ดาวน์โหลดข้อมูลย้อนหลังจาก Binance API แบบ pagination

    Args:
        symbol: คู่เทรด เช่น "BTCUSDT", "ETHUSDT"
        interval: ช่วงเวลา เช่น "1h", "4h"
        filename: ชื่อไฟล์ที่จะบันทึก
        years: จำนวนปีย้อนหลัง (default: 3)
    """
    if interval not in INTERVAL_MS:
        print(f"{RED}[ERROR]{RESET} Unsupported interval: {interval}")
        return

    # คำนวณ startTime (ย้อนหลัง N ปีจากตอนนี้)
    now = datetime.utcnow()
    start_date = now - timedelta(days=years * 365)
    start_ms = int(start_date.timestamp() * 1000)
    end_ms = int(now.timestamp() * 1000)

    # คำนวณจำนวน candles ที่คาดว่าจะได้
    interval_ms = INTERVAL_MS[interval]
    expected_candles = (end_ms - start_ms) // interval_ms
    total_requests = (expected_candles // LIMIT_PER_REQUEST) + 1

    print(f"\n{CYAN}{'='*60}{RESET}")
    print(f"{CYAN}  Downloading {symbol} ({interval}) - {years} years{RESET}")
    print(f"{CYAN}{'='*60}{RESET}")
    print(f"  Period: {start_date.strftime('%Y-%m-%d')} → {now.strftime('%Y-%m-%d')}")
    print(f"  Expected candles: ~{expected_candles:,}")
    print(f"  Estimated requests: ~{total_requests}")
    print()

    all_data = []
    current_start = start_ms
    request_count = 0

    while current_start < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "limit": LIMIT_PER_REQUEST,
        }

        try:
            r = requests.get(BINANCE_API_URL, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
        except requests.exceptions.RequestException as e:
            print(f"\n{RED}[ERROR]{RESET} Request failed: {e}")
            print(f"{YELLOW}[RETRY]{RESET} Waiting 5 seconds...")
            time.sleep(5)
            continue

        if not data:
            # ไม่มีข้อมูลเพิ่มแล้ว
            break

        all_data.extend(data)
        request_count += 1

        # แสดง progress
        batch_start = datetime.utcfromtimestamp(data[0][0] / 1000).strftime("%Y-%m-%d")
        batch_end = datetime.utcfromtimestamp(data[-1][0] / 1000).strftime("%Y-%m-%d")
        progress = min(100, (len(all_data) / expected_candles) * 100)
        bar_len = 30
        filled = int(bar_len * progress / 100)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(
            f"\r  [{bar}] {progress:5.1f}% | "
            f"Req #{request_count} | "
            f"{len(all_data):,} candles | "
            f"{batch_start} → {batch_end}",
            end="",
            flush=True,
        )

        # เลื่อน startTime ไปหลัง candle สุดท้ายที่ได้
        last_close_time = data[-1][6]  # close_time ของแท่งสุดท้าย
        current_start = last_close_time + 1

        # ถ้าได้ข้อมูลน้อยกว่า limit แสดงว่าดึงหมดแล้ว
        if len(data) < LIMIT_PER_REQUEST:
            break

        # หน่วงเวลาเล็กน้อยเพื่อไม่ให้โดน rate limit
        time.sleep(0.2)

    print()  # ขึ้นบรรทัดใหม่หลัง progress bar

    if not all_data:
        print(f"{RED}[ERROR]{RESET} No data received for {symbol} ({interval})")
        return

    # สร้าง DataFrame
    df = pd.DataFrame(
        all_data,
        columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "qav", "num_trades", "taker_base", "taker_quote", "ignore",
        ],
    )

    # ลบข้อมูลซ้ำ (อาจเกิดจาก overlap ของ request)
    df.drop_duplicates(subset=["timestamp"], keep="first", inplace=True)

    # แปลง timestamp เป็น datetime
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

    # แปลงคอลัมน์ตัวเลข
    price_cols = ["open", "high", "low", "close", "volume"]
    df[price_cols] = df[price_cols].astype(float)

    # เลือกเฉพาะคอลัมน์ที่จำเป็น
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]

    # เรียงตาม timestamp
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # บันทึกไฟล์
    filepath = os.path.join(DATA_DIR, filename)
    df.to_csv(filepath, index=False)

    # สรุปผล
    date_start = df["timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M")
    date_end = df["timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M")
    file_size = os.path.getsize(filepath) / (1024 * 1024)  # MB

    print(f"\n  {GREEN}[SUCCESS]{RESET} Saved: {filename}")
    print(f"  Total candles: {len(df):,}")
    print(f"  Date range: {date_start} → {date_end}")
    print(f"  File size: {file_size:.2f} MB")
    print()


if __name__ == "__main__":
    print(f"\n{CYAN}{'='*60}{RESET}")
    print(f"{CYAN}  Binance Historical Data Downloader{RESET}")
    print(f"{CYAN}  Fetching {YEARS} years of data for BTC & ETH{RESET}")
    print(f"{CYAN}{'='*60}{RESET}")

    start_time = time.time()

    # ดาวน์โหลดข้อมูล BTC & ETH ทั้ง 1h และ 4h
    download("BTCUSDT", "1h", "btc_1h.csv")
    download("BTCUSDT", "4h", "btc_4h.csv")
    download("ETHUSDT", "1h", "eth_1h.csv")
    download("ETHUSDT", "4h", "eth_4h.csv")

    elapsed = time.time() - start_time
    print(f"\n{GREEN}{'='*60}{RESET}")
    print(f"{GREEN}  All downloads completed in {elapsed:.1f} seconds{RESET}")
    print(f"{GREEN}{'='*60}{RESET}\n")
