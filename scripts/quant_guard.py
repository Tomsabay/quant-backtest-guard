#!/usr/bin/env python3
"""Zero-dependency static auditor for A-share & US-stock quantitative backtest scripts."""
from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class Finding:
    code: str
    severity: str  # ERROR, WARN, INFO
    file: str
    line: int
    message: str
    fix_hint: str


def _is_neg_number(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
            return node.operand.value > 0
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value < 0
    return False


def audit_python_source(filename: str, text: str) -> Tuple[int, List[Finding]]:
    findings: List[Finding] = []
    lines = text.splitlines()

    try:
        tree = ast.parse(text, filename=filename)
    except SyntaxError as exc:
        findings.append(
            Finding(
                "SYNTAX_ERROR",
                "ERROR",
                filename,
                exc.lineno or 1,
                f"Python 语法错误，无法完成 AST 分析：{exc.msg}",
                "先修复语法错误后重新体检。",
            )
        )
        return 0, findings

    nested_for_depth = 0

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            nonlocal findings
            func_name = ""
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id

            # 1. Negative shift / pct_change / diff
            if func_name in ("shift", "pct_change", "diff"):
                neg_arg = bool(node.args and _is_neg_number(node.args[0]))
                for kw in node.keywords:
                    if kw.arg in ("periods", "n") and _is_neg_number(kw.value):
                        neg_arg = True
                if neg_arg:
                    line_src = lines[node.lineno - 1] if 0 < node.lineno <= len(lines) else ""
                    if not re.search(r"label|target|y_true|future_ret|forward_ret", line_src, re.I):
                        findings.append(
                            Finding(
                                "LOOKAHEAD_NEGATIVE_SHIFT",
                                "ERROR",
                                filename,
                                node.lineno,
                                f"检测到 `{func_name}(-k)` 负偏移调用，疑似在特征/交易信号中偷看未来 K 线！",
                                "若为信号生成请改用正偏移 `.shift(1)`；若确为监督学习标签列，请显式命名为 `target`/`forward_ret` 并严格切分时间索引。",
                            )
                        )

            # 2. bfill / backfill
            if func_name in ("bfill", "backfill"):
                findings.append(
                    Finding(
                        "LOOKAHEAD_BFILL",
                        "ERROR",
                        filename,
                        node.lineno,
                        f"检测到 `.{func_name}()` 用未来有效值向前填充历史缺失值（典型未来函数）。",
                        "改用前向填充 `.ffill()` 或直接丢弃缺失期，严禁在时序特征中使用 bfill。",
                    )
                )
            elif func_name == "fillna":
                for kw in node.keywords:
                    if kw.arg == "method" and isinstance(kw.value, ast.Constant) and str(kw.value.value).lower() in ("bfill", "backfill"):
                        findings.append(
                            Finding(
                                "LOOKAHEAD_BFILL",
                                "ERROR",
                                filename,
                                node.lineno,
                                "检测到 `fillna(method='bfill')` 偷看未来数据填充历史空值。",
                                "改为 `.ffill()`（仅利用历史已发生数据）。",
                            )
                        )

            # 3. rolling(..., center=True)
            if func_name == "rolling":
                for kw in node.keywords:
                    if kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        findings.append(
                            Finding(
                                "LOOKAHEAD_CENTERED_ROLLING",
                                "ERROR",
                                filename,
                                node.lineno,
                                "检测到 `rolling(..., center=True)`，居中滑动窗口包含未来 K 线！",
                                "将 `center=False`（默认），保证窗口仅覆盖当前及历史 bar。",
                            )
                        )

            # 4. fit_transform on full df without train split hint
            if func_name == "fit_transform":
                if not re.search(r"\b(?:train|x_train|train_df|walk_forward|time_series_split|TimeSeriesSplit)\b", text, re.I):
                    findings.append(
                        Finding(
                            "LOOKAHEAD_FULL_SCALER",
                            "ERROR",
                            filename,
                            node.lineno,
                            "检测到全局 `.fit_transform()` 且全文未发现训练/测试时间切分，存在全样本统计量泄露。",
                            "仅在训练集上 `.fit(X_train)`，再对验证/测试集 `.transform(X_test)`，或改用 `.expanding()` / `.rolling()` 标准化。",
                        )
                    )

            # 5. Backtrader / cerebro zero commission check
            if func_name == "setcommission":
                for kw in node.keywords:
                    if kw.arg == "commission" and isinstance(kw.value, ast.Constant) and kw.value.value == 0:
                        findings.append(
                            Finding(
                                "FRICTION_ZERO_COST",
                                "WARN",
                                filename,
                                node.lineno,
                                "显式设置手续费 `commission=0`，高频或高换手策略回测收益将严重失真。",
                                "A 股建议至少设置双边佣金 0.00025 + 卖出印花税 0.0005 + 0.001 滑点；美股按券商与点差估算。",
                            )
                        )

            self.generic_visit(node)

        def visit_For(self, node: ast.For) -> None:
            nonlocal nested_for_depth
            nested_for_depth += 1
            if nested_for_depth >= 2 and not re.search(r"out_of_sample|oos|walk_forward|test_start|valid", text, re.I):
                if not any(f.code == "OVERFIT_NO_OOS_SPLIT" for f in findings):
                    findings.append(
                        Finding(
                            "OVERFIT_NO_OOS_SPLIT",
                            "WARN",
                            filename,
                            node.lineno,
                            "检测到多层嵌套循环（疑似参数网格搜索），但代码中未见样本外（OOS / Walk-Forward）验证切分。",
                            "将历史数据按时间切分为样本内优化期 + 样本外冻结验证期，避免曲线拟合过拟合。",
                        )
                    )
            self.generic_visit(node)
            nested_for_depth -= 1

    Visitor().visit(tree)

    # Regex-based domain rules
    # 6. Full-series z-score normalization without rolling/expanding
    for idx, line in enumerate(lines, start=1):
        if re.search(r"\.mean\(\s*\).*\.std\(\s*\)", line) and "rolling" not in line and "expanding" not in line and "train" not in line.lower():
            findings.append(
                Finding(
                    "LOOKAHEAD_FULL_SCALER",
                    "ERROR",
                    filename,
                    idx,
                    "检测到全序列 `mean()/std()` 标准化，未来均值与波动率已泄露进历史因子。",
                    "改用 `(x - x.rolling(N).mean()) / x.rolling(N).std()` 或严格只在训练集估计均值/标准差。",
                )
            )

    # 7. Same-bar close return multiplication without shift(1)
    for idx, line in enumerate(lines, start=1):
        if re.search(r"strategy_ret|strat_ret|pnl", line, re.I) and re.search(r"(?:signal|sig|pos|weight)[^\n]*\*[^\n]*ret", line, re.I) and "shift(1)" not in line:
            findings.append(
                Finding(
                    "LOOKAHEAD_SAME_BAR_CLOSE_EXEC",
                    "WARN",
                    filename,
                    idx,
                    "疑似当日信号直接乘以当日收益（未 `.shift(1)`），隐含“收盘前用收盘价成交”未来偏差。",
                    "确认信号在 t 日收盘产生后，应使用 `signal.shift(1) * ret` 计算 t+1 日收益。",
                )
            )

    # 8. Zero trading cost mention in vectorized backtest
    if re.search(r"pct_change|cumprod|backtest|cerebro|sharpe", text, re.I):
        if not re.search(r"commission|fee|slippage|stamp_duty|tax|cost|手续费|佣金|滑点|印花税", text, re.I):
            findings.append(
                Finding(
                    "FRICTION_ZERO_COST",
                    "WARN",
                    filename,
                    1,
                    "全文未检测到佣金、印花税或滑点扣减逻辑，回测净值高估风险极高。",
                    "按换手率 `turnover = pos.diff().abs()` 扣除双边摩擦成本（A 股建议单边 >= 0.08%~0.15%）。",
                )
            )

    # 9. A-share limit-up/down & T+1 checks
    is_ashare = bool(re.search(r"\b\d{6}\.(?:SH|SZ|BJ)\b|akshare|tushare|jqdata|qmt|ptrade|baostock|['\"](?:600|000|002|300|688)\d{3}['\"]", text, re.I))
    if is_ashare:
        if not re.search(r"limit_up|limit_down|high_limit|low_limit|涨停|跌停|paused|停牌", text, re.I):
            findings.append(
                Finding(
                    "ASHARE_MISSING_LIMIT_FILTER",
                    "WARN",
                    filename,
                    1,
                    "检测到 A 股数据源/标的，但未发现一字涨停买不进、跌停卖不出及停牌过滤逻辑。",
                    "买入前校验 `close < high_limit` 且未停牌，卖出前校验 `close > low_limit`。",
                )
            )
        if not re.search(r"t\+?1|sellable|can_sell|available_qty|昨日持仓", text, re.I):
            findings.append(
                Finding(
                    "ASHARE_MISSING_T1_GUARD",
                    "INFO",
                    filename,
                    1,
                    "A 股标的未显式标注 T+1 可卖持仓约束，若存在日内信号需防当天买当天卖的回测假象。",
                    "确保当日买入仓位仅在下一个交易日解锁可卖数量。",
                )
            )

    # 10. Hardcoded small ticker universe (survivorship risk)
    m_univ = re.search(r"(?:symbols|tickers|stocks|universe)\s*=\s*\[([^\]]+)\]", text, re.I)
    if m_univ:
        quoted = re.findall(r"['\"][A-Za-z0-9._-]+['\"]", m_univ.group(1))
        if 2 <= len(quoted) <= 15 and not re.search(r"delist|constituent|index_stocks|退市|历史成分", text, re.I):
            line_no = text[: m_univ.start()].count("\n") + 1
            findings.append(
                Finding(
                    "SURVIVORSHIP_HARDCODED_UNIVERSE",
                    "WARN",
                    filename,
                    line_no,
                    f"检测到硬编码 {len(quoted)} 只固定股票池，若按当前大市值/明星股回推多年历史，存在严重幸存者偏差。",
                    "改用各历史截面时点的指数成分股或包含已退市股票的全市场样本。",
                )
            )

    # 11. Full-window universe selection via sort_values / nlargest / rank on PnL or return columns
    for idx, line in enumerate(lines, start=1):
        if re.search(r"\.(?:nlargest|sort_values|rank)\s*\(", line) and re.search(r"pnl|return|ret|sharpe|perf|profit|cumret", line, re.I):
            if not re.search(r"rolling|expanding|train|in_sample|is_window|prev_|prior_|shift\s*\(", line, re.I):
                findings.append(
                    Finding(
                        "LOOKAHEAD_UNIVERSE_SELECTION",
                        "WARN",
                        filename,
                        idx,
                        "检测到按收益/PnL 指标调用 `nlargest/sort_values/rank` 筛选标的或钱包池，若与回测窗口重叠将引入选池未来偏差。",
                        "严格用前序样本内窗口（如上期 rolling/expanding 窗口）确定标的池，再在下一期样本外窗口执行回测。",
                    )
                )

    # 12. Crypto perpetuals backtest missing funding rate cost/carry
    if re.search(r"perp|perpetual|usdt[-_/]?(?:perp|swap)|binance_futures|bybit|hyperliquid|永续合约|合约回测", text, re.I):
        if not re.search(r"funding|funding_rate|资金费率", text, re.I):
            findings.append(
                Finding(
                    "CRYPTO_PERP_MISSING_FUNDING",
                    "WARN",
                    filename,
                    1,
                    "检测到加密永续合约回测，但全文未计入资金费率（funding rate）收支，跨周/跨月持仓收益易严重失真。",
                    "按 8h/1h 历史资金费率序列扣减或计入 `pos.shift(1) * funding_rate` 持仓资金费用。",
                )
            )

    # 13. Short-capable strategy compared only against buy-and-hold (missing always-short baseline)
    has_short_signal = bool(re.search(r"short_entries|short_exits|always_short|side\s*==\s*['\"]short['\"]|\bshort_pos\b|-\s*1\b", text, re.I))
    has_buy_hold_only = bool(re.search(r"buy_and_hold|buy_hold|bh_ret|benchmark", text, re.I))
    if has_short_signal and has_buy_hold_only and not re.search(r"always_short|constant_short|short_baseline|short_hold", text, re.I):
        findings.append(
            Finding(
                "BASELINE_MISSING_CONSTANT_SHORT",
                "INFO",
                filename,
                1,
                "检测到含做空信号的策略仅与 Buy-and-Hold 基准对比，若熊市期间策略长期空仓/满仓空，易把“一直做空”误判为选时 Alpha。",
                "同时输出 Always-Long 与 Always-Short 两个常数基准，确认策略显著跑赢对应方向常数持仓。",
            )
        )

    score = 100
    for f in findings:
        score -= 22 if f.severity == "ERROR" else (10 if f.severity == "WARN" else 3)
    return max(0, score), findings


def audit_target(target: Path) -> Dict[str, object]:
    files = sorted(target.rglob("*.py")) if target.is_dir() else [target]
    all_findings: List[Finding] = []
    scores: List[int] = []
    for fpath in files:
        sc, fds = audit_python_source(str(fpath), fpath.read_text(encoding="utf-8", errors="replace"))
        scores.append(sc)
        all_findings.extend(fds)
    avg_score = int(round(sum(scores) / len(scores))) if scores else 100
    return {
        "files_scanned": len(files),
        "score": avg_score,
        "error_count": sum(1 for f in all_findings if f.severity == "ERROR"),
        "warn_count": sum(1 for f in all_findings if f.severity == "WARN"),
        "findings": [asdict(f) for f in all_findings],
    }


def render_md(rep: Dict[str, object]) -> str:
    lines = [
        "# 量化回测防未来函数体检报告 (quant-backtest-guard)",
        f"- **扫描文件数**: `{rep['files_scanned']}`",
        f"- **可信度评分**: `{rep['score']}/100`（ERROR: `{rep['error_count']}` / WARN: `{rep['warn_count']}`）",
        "",
    ]
    findings = rep["findings"]
    if not findings:
        lines.append("✅ 未发现已知未来函数、数据泄露或明显摩擦缺失，可进入样本外纸面验证。")
    else:
        for f in findings:
            lines.append(f"### [{f['severity']}] `{f['code']}` — `{Path(f['file']).name}:{f['line']}`")
            lines.append(f"- **风险**: {f['message']}")
            lines.append(f"- **修正**: {f['fix_hint']}")
            lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Quant backtest look-ahead bias & reality guard")
    ap.add_argument("target", type=Path, help="Strategy .py file or directory")
    ap.add_argument("--format", choices=["md", "json"], default="md")
    args = ap.parse_args(argv)
    rep = audit_target(args.target)
    if args.format == "json":
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(render_md(rep))
    return 2 if int(rep["error_count"]) > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
