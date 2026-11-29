---
name: quant-backtest-guard
description: A股/美股量化回测防未来函数与过拟合静态体检 Skill（纯 Python 零依赖）。自动扫描 pandas / Backtrader / 聚宽 / QMT / PTrade / AKShare 策略代码中的 10 类致命回测失真（未来函数 shift(-n)/bfill、全样本归一化泄露、缺 T+1 与涨跌停过滤、零手续费印花税滑点、幸存者偏差与缺样本外验证），实盘前 20ms 拦截虚假高年化。
---

# A股/美股量化回测防未来函数体检（quant-backtest-guard）

AI 写出的量化策略回测年化动辄 80%、夏普 4.0，一上实盘立刻回撤？90% 来自**未来函数（Look-Ahead Bias）、全样本数据泄露、忽略 A 股 T+1 / 涨跌停与交易摩擦**。

本 Skill 使用纯 Python AST + 正则静态程序分析，零外部依赖，在回测或实盘部署前 20ms 扫清 10 类高危失真并输出可落地的修正代码。

## 核心检测清单（10 大回测防雷规则）

1. **`LOOKAHEAD_NEGATIVE_SHIFT` [ERROR]**：检测 `.shift(-k)` / `.pct_change(-k)` / `.diff(-k)` 在信号或特征列中偷看未来 K 线。
2. **`LOOKAHEAD_BFILL` [ERROR]**：检测 `.bfill()` / `.fillna(method="bfill"|"backfill")` 用未来价格回填历史缺失值。
3. **`LOOKAHEAD_FULL_SCALER` [ERROR]**：检测在全局数据集上直接调用 `.fit_transform()` / `StandardScaler().fit(df)` / `(x - x.mean()) / x.std()` 导致均值方差泄露未来分布。
4. **`LOOKAHEAD_CENTERED_ROLLING` [ERROR]**：检测 `.rolling(..., center=True)` 窗口跨越未来时间点。
5. **`LOOKAHEAD_SAME_BAR_CLOSE_EXEC` [WARN]**：检测信号由当日 `close` 生成却未 `shift(1)` 直接乘以当日收益，造成“收盘前已知收盘价并按收盘价成交”的虚假超额。
6. **`FRICTION_ZERO_COST` [WARN]**：检测回测未设置手续费/佣金/印花税/滑点（或显式设为 `0`），高频调仓回测虚高严重。
7. **`ASHARE_MISSING_LIMIT_FILTER` [WARN]**：检测到 A 股代码特征（如 `.SH`/`.SZ`/`akshare`/`jqdata`/`qmt`/`ptrade`/`600`/`000`/`300`）却未见涨跌停板或停牌过滤逻辑。
8. **`ASHARE_MISSING_T1_GUARD` [INFO]**：检测到 A 股日内/高频信号但未发现 `T+1` 可卖仓位约束提示。
9. **`SURVIVORSHIP_HARDCODED_UNIVERSE` [WARN]**：检测到硬编码少量当前明星股列表作为回测股票池，未引入历史成分股或退市股防幸存者偏差。
10. **`OVERFIT_NO_OOS_SPLIT` [WARN]**：检测到参数网格循环优化（`for ... in` 嵌套或 `itertools.product`）但缺少样本外（Out-of-Sample / Walk-Forward）切分。

## 快速使用

```bash
# 扫描单个策略文件（Markdown 报告）
python3 scripts/quant_guard.py strategy.py --format md

# 扫描整个策略目录（JSON 输出，可接入 CI 门禁）
python3 scripts/quant_guard.py ./strategies/ --format json
```

退出码说明：`0` 表示无 ERROR 级致命泄露，`2` 表示命中至少 1 项 ERROR 级未来函数/泄露风险（可直接阻断实盘发布流水线）。

## 更多工具与深度架构诊断
- 多 Agent 零幻觉架构与工程诊断：`https://stylefuse.top/agent-audit/`
- 开源防幻觉护栏工具包：`https://github.com/Tomsabay/dialectic-agent-kit`
