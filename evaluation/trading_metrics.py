"""
Trading Metrics Module
======================
Metrics สำหรับประเมินผลการเทรดจริง (ไม่ใช่แค่ price prediction)

รวมถึง:
- Directional Accuracy (ทิศทางถูกต้อง)
- Sharpe Ratio (risk-adjusted return)
- Max Drawdown (ความเสี่ยง)
- Win Rate (อัตราการชนะ)
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def calculate_directional_accuracy(y_true, y_pred):
    """
    คำนวณ % การทำนายทิศทางถูกต้อง (ขึ้น/ลง)
    
    Args:
        y_true: ราคาจริง (array)
        y_pred: ราคาที่ทำนาย (array)
        
    Returns:
        float: % ความถูกต้อง (0-100)
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # คำนวณทิศทาง (1 = ขึ้น, -1 = ลง, 0 = เท่าเดิม)
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    
    # นับเฉพาะที่ไม่เป็น 0 (ไม่นับเท่าเดิม)
    valid_mask = (true_direction != 0) | (pred_direction != 0)
    
    if np.sum(valid_mask) == 0:
        return 0.0
    
    correct = np.sum(true_direction[valid_mask] == pred_direction[valid_mask])
    total = np.sum(valid_mask)
    
    return (correct / total) * 100


def calculate_trading_metrics(y_true, y_pred, initial_capital=10000, fee_rate=0.001, timeframe="1h"):
    """
    จำลองการเทรดและคำนวณ metrics
    
    Strategy: ซื้อถ้าทำนายว่าขึ้น > 0.5%, ขายถ้าทำนายว่าลง
    
    Args:
        y_true: ราคาจริง (array)
        y_pred: ราคาที่ทำนาย (array)
        initial_capital: เงินต้น (default: 10000)
        fee_rate: ค่าธรรมเนียมต่อครั้ง (default: 0.1%)
        timeframe: ช่วงเวลาของข้อมูล ('1h', '4h', '1d')
        
    Returns:
        dict: trading metrics
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    capital = initial_capital
    position = 0  # จำนวนเหรียญที่ถือ
    trades = []
    equity_curve = [initial_capital]
    
    for i in range(1, len(y_pred)):
        predicted_change = (y_pred[i] - y_true[i-1]) / y_true[i-1]
        
        # Signal: ซื้อถ้าทำนายขึ้น > 0.5%
        if predicted_change > 0.005 and position == 0:
            position = capital / y_true[i-1] * (1 - fee_rate)  # หักค่าธรรมเนียม
            capital = 0
            entry_price = y_true[i-1]
            trades.append({'type': 'buy', 'price': entry_price, 'time': i})
            
        # Exit: ขายถ้าทำนายลง หรือ TP 3%
        elif position > 0:
            current_return = (y_true[i-1] - entry_price) / entry_price
            
            if predicted_change < -0.005 or current_return > 0.03:
                capital = position * y_true[i-1] * (1 - fee_rate)  # หักค่าธรรมเนียม
                position = 0
                trades.append({'type': 'sell', 'price': y_true[i-1], 'time': i, 'return': current_return})
        
        # คำนวณ equity ปัจจุบัน
        current_value = capital + (position * y_true[i-1] if position > 0 else 0)
        equity_curve.append(current_value)
    
    # คำนวณ metrics
    equity_curve = np.array(equity_curve)
    returns = np.diff(equity_curve) / equity_curve[:-1]
    
    # Sharpe Ratio (annualized ตาม timeframe จริง)
    # คำนวณจำนวน periods ต่อปี ตาม timeframe
    periods_per_year = {"1h": 365 * 24, "4h": 365 * 6, "1d": 365}
    annualize_factor = np.sqrt(periods_per_year.get(timeframe, 365 * 24))
    
    if len(returns) > 1 and np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * annualize_factor
    else:
        sharpe = 0

    
    # Max Drawdown
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_max) / running_max
    max_drawdown = np.min(drawdown) * 100  # เป็น %
    
    # Win Rate
    trade_returns = [t.get('return', 0) for t in trades if t['type'] == 'sell']
    if trade_returns:
        win_rate = np.sum(np.array(trade_returns) > 0) / len(trade_returns) * 100
        profit_factor = (
            np.sum([r for r in trade_returns if r > 0]) / 
            abs(np.sum([r for r in trade_returns if r < 0]))
            if np.sum([r for r in trade_returns if r < 0]) != 0 else float('inf')
        )
    else:
        win_rate = 0
        profit_factor = 0
    
    return {
        'total_return_pct': (equity_curve[-1] - initial_capital) / initial_capital * 100,
        'sharpe_ratio': sharpe,
        'max_drawdown_pct': max_drawdown,
        'win_rate_pct': win_rate,
        'profit_factor': profit_factor,
        'num_trades': len(trade_returns),
        'final_capital': equity_curve[-1]
    }


def print_trading_report(y_true, y_pred, coin="BTC", timeframe="1h"):
    """
    พิมพ์รายงานการเทรดแบบสวยงาม
    """
    print(f"\n{'='*60}")
    print(f" Trading Report: {coin.upper()} ({timeframe})")
    print(f"{'='*60}")
    
    # Basic metrics
    from evaluation.metrics import calculate_mae, calculate_rmse
    mae = calculate_mae(y_true, y_pred)
    rmse = calculate_rmse(y_true, y_pred)
    dir_acc = calculate_directional_accuracy(y_true, y_pred)
    
    print(f"\n📊 Prediction Metrics:")
    print(f"   MAE:  ${mae:.2f}")
    print(f"   RMSE: ${rmse:.2f}")
    print(f"   Directional Accuracy: {dir_acc:.2f}%")
    
    # Trading metrics
    trading = calculate_trading_metrics(y_true, y_pred)
    
    print(f"\n💰 Trading Metrics:")
    print(f"   Total Return: {trading['total_return_pct']:+.2f}%")
    print(f"   Sharpe Ratio: {trading['sharpe_ratio']:.2f}")
    print(f"   Max Drawdown: {trading['max_drawdown_pct']:.2f}%")
    print(f"   Win Rate: {trading['win_rate_pct']:.2f}%")
    print(f"   Profit Factor: {trading['profit_factor']:.2f}")
    print(f"   Number of Trades: {trading['num_trades']}")
    print(f"   Final Capital: ${trading['final_capital']:,.2f}")
    
    print(f"\n{'='*60}\n")
    
    return trading
