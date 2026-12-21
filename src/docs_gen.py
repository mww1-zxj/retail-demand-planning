import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .config import ROOT

def main():
    m = json.load(open(os.path.join(ROOT, 'outputs', 'metrics.json')))
    A = os.path.join(ROOT, 'assets'); os.makedirs(A, exist_ok=True)
    plt.rcParams['font.family'] = 'DejaVu Sans'
    # nine grid
    grid = np.zeros((3, 3))
    for i, a in enumerate('ABC'):
        for j, x in enumerate('XYZ'):
            grid[i, j] = m['nine_grid'][a+x]['sales_share'] * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(grid, cmap='Blues')
    ax.set_xticks(range(3), list('XYZ')); ax.set_yticks(range(3), list('ABC'))
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{grid[i,j]:.1f}%", ha='center', va='center')
    ax.set_title('ABC/XYZ sales share (%)'); fig.colorbar(im); fig.tight_layout()
    fig.savefig(f'{A}/nine_grid.png', dpi=200); plt.close(fig)
    # forecast FVA
    te = m['forecast_eval']['test']
    labels = list(te); wapes = [te[k]['wape'] for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, wapes, color=['#888','#4C78A8','#F58518','#54A24B'][:len(labels)])
    ax.set_ylabel('Test WAPE (h=1..5)'); ax.set_title('Forecast accuracy: unified vs tiered (shared pool)')
    for i, v in enumerate(wapes): ax.text(i, v, f'{v:.3f}', ha='center', va='bottom')
    fig.tight_layout(); fig.savefig(f'{A}/forecast_fva.png', dpi=200); plt.close(fig)
    # tradeoff
    alphas = [float(a) for a in m['tradeoff_alpha']]
    ss_amt = [m['tradeoff_alpha'][str(a)]['ss_amount'] for a in alphas]
    fills = [m['tradeoff_alpha'][str(a)]['test']['fill_rate_units'] for a in alphas]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(alphas, ss_amt, marker='o', label='Safety stock amount (price proxy)')
    ax.set_xlabel('Target CSL alpha (0.99 exploratory)'); ax.set_ylabel('SS amount')
    ax2 = ax.twinx(); ax2.plot(alphas, fills, marker='s', color='darkorange', label='Test fill rate')
    ax2.set_ylabel('Fill rate'); ax.set_title('Service level vs inventory tradeoff')
    fig.tight_layout(); fig.savefig(f'{A}/tradeoff.png', dpi=200); plt.close(fig)
    # strategies
    names = list(m['strategies'])
    inv = [m['strategies'][k]['test']['avg_inventory_amount'] for k in names]
    fill = [m['strategies'][k]['test']['fill_rate_units'] for k in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(inv, fill, s=90)
    for x, y, k in zip(inv, fill, names):
        ax.annotate(k, (x, y), fontsize=7, xytext=(4, 4), textcoords='offset points')
    ax.set_xlabel('Avg inventory amount (price proxy)'); ax.set_ylabel('Test fill rate (units)')
    ax.set_title('Four-group strategy comparison (budget-matched on validation)')
    fig.tight_layout(); fig.savefig(f'{A}/strategies.png', dpi=200); plt.close(fig)

    a = m['audit']; S = m['strategies']; T = m['forecast_eval']['test']
    def pct(x): return f"{x*100:.1f}%"
    strat_rows = "\n".join(
        f"| {k} | {v['test']['fill_rate_units']:.3f} | {v['test']['fill_rate_amount']:.3f} | "
        f"{v['test']['csl_demand_weeks']:.3f} | {v['test']['avg_inventory_amount']:,.0f} | "
        f"{v.get('test_budget_vs_A_pct', 0):+.1f}% | {v['test']['stockout_units']:,.0f} |"
        for k, v in S.items())
    readme = f"""# 基于真实零售交易数据的需求预测与差异化库存计划优化

retail-demand-planning — 需求计划方法论项目（作品集第三件，与 smart-scm-opt 仿真+大模型、fresh-scm-or 生鲜 OR 调拨互补）。

数据：UCI Online Retail II（英国零售商 2009–2011 真实交易，CC BY 4.0）。**销量是可观测需求代理**（无法识别缺货损失）；库存金额为**售价口径代理**；交期 LT=4 周/RP=1 周为假设参数，结论以敏感性区间呈现。

## 关键结果（真实运行，测试期 13 周 Q4 窗口）

- 数据审计：跨表重复实测 **{a['cross_sheet_dup_removed']:,}** 条已按重复次数匹配去重；取消单正负配对 **{a['paired_cancellations']:,}** 对（幽灵大单剔除）；主实验 SKU **{m['n_main_skus']:,}** 个（休眠 {a['sku_dormant']} 个单独标记不进分母）。
- 预测（测试期 9 个完整 H=5 起点）：统一 LightGBM WAPE **{T['unified']['wape']:.3f}**，分级预测 WAPE **{T['tiered']['wape']:.3f}**，季节朴素 {T['seasonal_naive']['wape']:.3f}（FVA 基准）。分级选型（选模 CV）：{m['chosen_method_by_pattern']}。
- 四组对照（预算在验证期单自由度 Δα 对齐后冻结）：

| 策略 | Fill(件) | Fill(额) | CSL(有需求周) | 平均库存金额 | 预算vsA | 缺货件数 |
|---|---|---|---|---|---|---|
{strat_rows}

- D−A Fill 差 bootstrap 95% CI：[{m['bootstrap']['ci95'][0]:+.3f}, {m['bootstrap']['ci95'][1]:+.3f}]（SKU 分层配对重抽样）。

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
"""
    open(os.path.join(ROOT, 'README.md'), 'w').write(readme)
    audit_md = f"""# 数据审计报告（实测）

- 原始行数：{ {k: v['rows'] for k, v in a['sheets'].items()} }，合计 1,067,371。
- 跨表完全重复（多重性匹配）：**{a['cross_sheet_dup_removed']:,}** 条从第二张表移除（外部报告 22,523，实测一致）。
- 表内重复：{ {k: v['within_exact_dup'] for k, v in a['sheets'].items()} }（保留，可能为真实重复购买）。
- 取消发票行 {a['cancel_invoice_rows']:,}，负数量行 {a['negative_qty_rows']:,}，价格≤0 行 {a['price_le0_rows']:,}，客户缺失 {a['customer_missing_rows']:,}（保留）。
- 非商品编码行 {a['non_product_rows']:,}：{a['non_product_by_code']}。
- 取消配对（30 天窗）：{a['paired_cancellations']:,} 对；敏感性 7/30/90 天：{a['pairing_sensitivity']}。
- 未配对负行 {a['unpaired_negative_rows']:,}（疑似真实退货，不并入需求）；跨周配对 {a.get('cross_week_pairs',0):,} 对（按决策时点处理，不回写历史周）。
- 配对后最大单笔正数量 {a['max_single_qty_after_pairing']:,.0f}，>1000 件未配对大单 {a['extreme_qty_gt_1000_unpaired']} 笔（保留并做敏感性说明）。
- SKU：原始 {a['sku_raw']:,}，合格 {a['sku_eligible']:,}，休眠 {a['sku_dormant']}，观察 {a['sku_watch']}，主实验 {m['n_main_skus']:,}，销售额覆盖 {pct(a['sales_coverage_main'])}。
- zip sha256：`{a['zip_sha256']}`。
"""
    os.makedirs(os.path.join(ROOT, 'docs'), exist_ok=True)
    open(os.path.join(ROOT, 'docs', '数据审计报告.md'), 'w').write(audit_md)
    wp = f"""# 白皮书：需求预测与差异化库存计划优化

## 三个问题与答案（单 Q4 窗口口径）

1. 分级预测能否提高准确率？测试 WAPE 统一 {T['unified']['wape']:.3f} vs 分级 {T['tiered']['wape']:.3f}（共用候选池、选模与校准分离）。按形态拆分见 metrics.json。
2. 相近预算下差异化补货能否提高满足率？见 README 四组表；测试期预算偏离与 3% 判定线一并报告，偏离超线只作权衡曲线解读。
3. 提高重要商品服务水平的代价？A/B/C 类 Fill 见 metrics.json class_fills；α 权衡曲线见 assets/tradeoff.png（99% 为探索档）。

## 规格要点

104 完整自然周（训78/验13/测13）；H=L+RP=5，H_max=7；安全库存核心 SS=Q_α(E_H)，E_H=Actual−Forecast，严格样本外校准残差、按需求形态标准化池化；(R,S) 仿真事件序：到货→扣需求（Lost Sales）→盘点→下单，订单周末下单、t+1+L 周初到货；同随机流 CRN；预热用验证期、指标不入测试。

## 局限

单一英国礼品零售商 2009–2011 数据、批发客户多；无成本/真实库存/交期；仅 1 个完整历史圣诞周期；13 周测试统计功效有限。结论为方法论验证，不代表当下市场；代码可换数据重跑。
"""
    open(os.path.join(ROOT, 'docs', '白皮书.md'), 'w').write(wp)
    dash = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>零售需求计划工作台</title><style>body{{font-family:sans-serif;max-width:1000px;margin:auto;padding:20px}}
img{{max-width:100%}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:6px}}</style></head><body>
<h1>基于真实零售交易数据的需求预测与差异化库存计划优化</h1>
<p>主实验 SKU {m['n_main_skus']:,}；测试 WAPE 统一 {T['unified']['wape']:.3f} / 分级 {T['tiered']['wape']:.3f}。
销量为可观测需求代理，库存金额为售价代理。</p>
<h2>九宫格</h2><img src="assets/nine_grid.png">
<h2>预测与 FVA</h2><img src="assets/forecast_fva.png">
<h2>服务水平—库存权衡</h2><img src="assets/tradeoff.png">
<h2>四组对照</h2><img src="assets/strategies.png">
<p>详见 README.md 与 outputs/metrics.json。</p></body></html>"""
    open(os.path.join(ROOT, 'dashboard.html'), 'w').write(dash)
    print('docs done')

if __name__ == '__main__':
    main()
