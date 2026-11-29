import importlib.util
import sys
from pathlib import Path
import tempfile

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "quant_guard.py"
spec = importlib.util.spec_from_file_location("quant_guard", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def test_leaky_ashare_strategy():
    code = """
import akshare as ak
import pandas as pd
from sklearn.preprocessing import StandardScaler

symbols = ['600519.SH', '300750.SZ', '000858.SZ']
df = pd.DataFrame({'close': [10, 11, 12]})
df['close'] = df['close'].bfill()
df['ma'] = df['close'].rolling(5, center=True).mean()
df['sig'] = (df['close'].shift(-1) > df['close']).astype(int)
df['z'] = (df['close'] - df['close'].mean()) / df['close'].std()
scaler = StandardScaler()
X = scaler.fit_transform(df[['z']])
df['ret'] = df['close'].pct_change()
df['strategy_ret'] = df['sig'] * df['ret']
for p1 in [5, 10]:
    for p2 in [20, 60]:
        pass
"""
    score, findings = mod.audit_python_source("leaky.py", code)
    codes = {f.code for f in findings}
    assert score < 30
    for expected in (
        "LOOKAHEAD_BFILL",
        "LOOKAHEAD_CENTERED_ROLLING",
        "LOOKAHEAD_NEGATIVE_SHIFT",
        "LOOKAHEAD_FULL_SCALER",
        "LOOKAHEAD_SAME_BAR_CLOSE_EXEC",
        "FRICTION_ZERO_COST",
        "ASHARE_MISSING_LIMIT_FILTER",
        "SURVIVORSHIP_HARDCODED_UNIVERSE",
        "OVERFIT_NO_OOS_SPLIT",
    ):
        assert expected in codes, f"missing {expected} in {codes}"


def test_clean_strategy_passes():
    code = """
import pandas as pd
# Clean walk-forward US ETF momentum with commission and slippage
def run_backtest(df):
    df['close'] = df['close'].ffill()
    df['ma'] = df['close'].rolling(20, center=False).mean()
    df['signal'] = (df['close'] > df['ma']).astype(int)
    df['ret'] = df['close'].pct_change()
    commission = 0.0005
    slippage = 0.0005
    df['strategy_ret'] = df['signal'].shift(1) * df['ret'] - df['signal'].diff().abs() * (commission + slippage)
    return df
"""
    score, findings = mod.audit_python_source("clean.py", code)
    assert score == 100 and findings == [], (score, findings)


def test_crypto_perp_v02_rules():
    code = """
import pandas as pd
# Binance USDT perpetual backtest
top_wallets = wallets_df.nlargest(10, 'monthly_pnl')
df['signal'] = -1
commission = 0.0004
buy_and_hold = df['close'].pct_change().cumsum()
df['strategy_ret'] = df['signal'].shift(1) * df['close'].pct_change() - commission
"""
    score, findings = mod.audit_python_source("perp.py", code)
    codes = {f.code for f in findings}
    for expected in (
        "LOOKAHEAD_UNIVERSE_SELECTION",
        "CRYPTO_PERP_MISSING_FUNDING",
        "BASELINE_MISSING_CONSTANT_SHORT",
    ):
        assert expected in codes, f"missing {expected} in {codes}"


if __name__ == "__main__":
    test_leaky_ashare_strategy()
    test_clean_strategy_passes()
    test_crypto_perp_v02_rules()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "s.py"
        p.write_text("df['s'] = df['c'].shift(-1)\n", encoding="utf-8")
        assert mod.main([str(p), "--format", "json"]) == 2
    print("QUANT_GUARD_ALL_TESTS_PASS=1")
