# 基于真实零售交易数据的需求预测与差异化库存计划优化

retail-demand-planning — 需求计划方法论项目（作品集第三件，与 smart-scm-opt 仿真+大模型、fresh-scm-or 生鲜 OR 调拨互补）。

数据：UCI Online Retail II（英国零售商 2009–2011 真实交易，CC BY 4.0）。**销量是可观测需求代理**（无法识别缺货损失）；库存金额为**售价口径代理**；交期 LT=4 周/RP=1 周为假设参数，结论以敏感性区间呈现。

## 关键结果（真实运行，测试期 2011-09-05 至 2011-12-04 的 13 周窗口（同窗口复核））

- 数据审计：跨表重复实测 **22,523** 条已按重复次数匹配去重；取消单正负配对 **4,639** 对（幽灵大单剔除）；主实验 SKU **2,585** 个（休眠 486 个单独标记不进分母）。
- 预测（测试期 9 个完整 H=5 起点）：统一 LightGBM WAPE **0.705**，分级预测 WAPE **0.706**，季节朴素 1.261（FVA 基准）。分级选型（选模 CV）：{'Erratic': 'lgbm_global', 'Intermittent': 'ma4', 'Lumpy': 'lgbm_global', 'Smooth': 'ma4'}。
- 四组对照（预算在验证期单自由度 Δα 对齐后冻结）：

| 策略 | Fill(件) | Fill(额) | CSL(有需求周) | 平均库存金额 | 预算vsA | 缺货件数 |
|---|---|---|---|---|---|---|
| A_unified_uniform | 0.968 | 0.962 | 0.980 | 2,648,726 | +0.0% | 34,733 |
| B_tiered_uniform | 0.965 | 0.958 | 0.978 | 2,683,870 | +1.3% | 38,552 |
| C_unified_tieredABCXYZ | 0.958 | 0.955 | 0.967 | 2,590,571 | -2.2% | 45,749 |
| D_tiered_tieredABCXYZ | 0.956 | 0.953 | 0.966 | 2,643,590 | -0.2% | 47,585 |
| C_unified_tieredABC | 0.959 | 0.956 | 0.968 | 2,579,350 | -2.6% | 44,867 |
| D_tiered_tieredABC | 0.956 | 0.953 | 0.968 | 2,680,653 | +1.2% | 47,470 |

- D−A Fill 差 bootstrap 95% CI：[-0.016, -0.008]（SKU 分层配对重抽样）。

## 结论解读（如实，数字动态读取 metrics.json）

- Q1 分级预测 WAPE 0.706 vs 统一 0.705，选型 {'Erratic': 'lgbm_global', 'Intermittent': 'ma4', 'Lumpy': 'lgbm_global', 'Smooth': 'ma4'}；统一 Bias -14.8%。
- Q2 D Fill 0.956 vs A 0.968，预算差 -0.2%；A类 Fill 0.987，C类 0.853（件数口径）。
- Q3 α权衡安全库存金额与Fill见下表/图，99%为探索档：{'0.9': (82, 0.937), '0.95': (143, 0.968), '0.975': (220, 0.98), '0.99': (410, 0.992)}（万元, Fill）。

## 方法纪律（V4）

选模 CV（原点52-60，目标w53..w65，第2年冬春季）→ 误差校准 CV（不重叠 origins）→ 验证期预算匹配 → 测试期只评一次，四阶段分离；统一/分级预测共用候选池；取消单按决策时点处理、禁止跨周回写历史；下单周/到货周/保护期 H=L+RP 明确定义防一周偏差；随机交期离散分布、H_max=8；13 周测试只作单窗口结论并附稳定性/敏感性分析。

## 不宣称

99% 服务水平实证有效性（仅探索曲线）、ABC/XYZ 显著优于仅 ABC（除非检验支持）、分级策略普遍更优、旺季校准到名义 CSL、销量=真实需求、库存金额=成本占用。

## 图表

![九宫格](assets/nine_grid.png)
![预测对比](assets/forecast_fva.png)
![权衡曲线](assets/tradeoff.png)
![四组对照](assets/strategies.png)

## 复现

```bash
pip install -r requirements.txt
python3 run_pipeline.py   # 下载数据、审计、选模、校准、仿真、指标
python3 -m src.docs_gen   # 图表与文档
streamlit run app.py      # 工作台
pytest tests/ -q
```

交付：`outputs/replenishment.xlsx` 补货计划、`outputs/anomalies.csv` 异常清单、`outputs/retail.db` + `sql/queries.sql`、`dashboard.html`、`docs/白皮书.md`、`docs/数据审计报告.md`。
