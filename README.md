# 基于真实零售交易数据的需求预测与差异化库存计划优化

retail-demand-planning — 需求计划方法论项目（作品集第三件，与 smart-scm-opt 仿真+大模型、fresh-scm-or 生鲜 OR 调拨互补）。

数据：UCI Online Retail II（英国零售商 2009–2011 真实交易，CC BY 4.0）。**销量是可观测需求代理**（无法识别缺货损失）；库存金额为**售价口径代理**；交期 LT=4 周/RP=1 周为假设参数，结论以敏感性区间呈现。

## 关键结果（真实运行，测试期 13 周 Q4 窗口）

- 数据审计：跨表重复实测 **22,523** 条已按重复次数匹配去重；取消单正负配对 **4,639** 对（幽灵大单剔除）；主实验 SKU **2,585** 个（休眠 486 个单独标记不进分母）。
- 预测（测试期 9 个完整 H=5 起点）：统一 LightGBM WAPE **0.679**，分级预测 WAPE **0.723**，季节朴素 1.261（FVA 基准）。分级选型（选模 CV）：{'Erratic': 'lgbm_global', 'Intermittent': 'lgbm_global', 'Lumpy': 'lgbm_global', 'Smooth': 'seasonal_naive'}。
- 四组对照（预算在验证期单自由度 Δα 对齐后冻结）：

| 策略 | Fill(件) | Fill(额) | CSL(有需求周) | 平均库存金额 | 预算vsA | 缺货件数 |
|---|---|---|---|---|---|---|
| A_unified_uniform | 0.869 | 0.870 | 0.915 | 1,093,820 | +0.0% | 142,689 |
| B_tiered_uniform | 0.871 | 0.873 | 0.916 | 1,122,670 | +2.6% | 140,015 |
| C_unified_tieredABCXYZ | 0.850 | 0.861 | 0.873 | 1,090,177 | -0.3% | 162,869 |
| D_tiered_tieredABCXYZ | 0.853 | 0.863 | 0.874 | 1,123,094 | +2.7% | 160,311 |
| C_unified_tieredABC | 0.853 | 0.864 | 0.877 | 1,088,922 | -0.4% | 159,974 |
| D_tiered_tieredABC | 0.856 | 0.867 | 0.878 | 1,124,126 | +2.8% | 156,743 |

- D−A Fill 差 bootstrap 95% CI：[-0.022, -0.009]（SKU 分层配对重抽样）。

## 结论解读（如实）

- Q1 分级预测**没有**提高准确率：Smooth 类在选模 CV 选中季节朴素，但测试期旺季 WAPE 0.779 远差于 LightGBM 0.508，选模期与测试期机制错位；其余三类选型本身就是 LightGBM，与统一预测相同。
- Q2 差异化服务水平在相近预算下**没有**提高总满足率：D 预算 +2.7% 下 Fill 仍低 1.6pp（bootstrap CI 全负）；价值在结构而非总量——A 类 Fill 0.929→0.941，代价是 C 类 0.673→0.541。
- Q3 代价量化：α 0.90→0.95→0.975 安全库存金额 79万→123万→171万（售价代理），Fill 0.804→0.869→0.906；99% 探索档 249万/Fill 0.943，不作实证宣称。
- 名义 α=95% 与实际 CSL 0.915/Fill 0.869 的偏差来自预测系统性低估（Bias −44.5%）、旺季冲击与 Lost Sales 理论偏差，如实报告不掩盖。

## 方法纪律（V4）

选模 CV（覆盖 2010Q4）→ 误差校准 CV（不重叠 origins）→ 验证期预算匹配 → 测试期只评一次，四阶段分离；统一/分级预测共用候选池；取消单按决策时点处理、禁止跨周回写历史；下单周/到货周/保护期 H=L+RP 明确定义防一周偏差；随机交期离散分布、H_max=7；13 周测试只作单窗口结论并附稳定性/敏感性分析。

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
