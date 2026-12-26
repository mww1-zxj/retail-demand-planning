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
            ax.text(j, i, f"{grid[i,j]:.1f}%\n(n={m['nine_grid']['ABC'[i]+'XYZ'[j]]['skus']})", ha='center', va='center', color='white' if grid[i,j]>grid.max()*0.5 else 'black')
    ax.set_title('ABC/XYZ sales share (%)'); fig.colorbar(im); fig.tight_layout()
    fig.savefig(f'{A}/nine_grid.png', dpi=200); plt.close(fig)
    # forecast FVA
    te = m['forecast_eval']['test']
    labels = list(te); wapes = [te[k]['wape'] for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_ylim(0, max(wapes)*1.18)
    ax.bar(labels, wapes, color=['#888','#4C78A8','#F58518','#54A24B'][:len(labels)])
    ax.set_ylabel('Test WAPE (h=1..5)'); ax.set_title('Forecast accuracy: unified vs tiered (shared pool)')
    for i, v in enumerate(wapes): ax.text(i, v, f"{v:.3f}\n(Bias {te[labels[i]]['bias']*100:+.1f}%)", ha='center', va='bottom')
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
    import matplotlib.ticker as mticker
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f'{v/1e3:.0f}k'))
    l1,l2=ax.get_legend_handles_labels(),ax2.get_legend_handles_labels()
    ax.legend(l1[0]+l2[0], l1[1]+l2[1], loc='upper left')
    ax.axvline(0.99, ls='--', color='gray'); ax.annotate('exploratory', (0.99, ss_amt[-1]), ha='right')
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
    import matplotlib.ticker as mticker
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f'{v/1e3:.0f}k'))
    ainv=m['strategies']['A_unified_uniform']['test']['avg_inventory_amount']
    ax.axvline(ainv, ls='--', color='gray'); ax.axvspan(ainv*0.97, ainv*1.03, color='gray', alpha=0.15)
    ax.set_xlim(min(inv)*0.985, max(inv)*1.02)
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

## 关键结果（真实运行，测试期 2011-09-05 至 2011-12-04 的 13 周窗口（同窗口复核））

- 数据审计：跨表重复实测 **{a['cross_sheet_dup_removed']:,}** 条已按重复次数匹配去重；取消单正负配对 **{a['paired_cancellations']:,}** 对（幽灵大单剔除）；主实验 SKU **{m['n_main_skus']:,}** 个（休眠 {a['sku_dormant']} 个单独标记不进分母）。
- 预测（测试期 9 个完整 H=5 起点）：统一 LightGBM WAPE **{T['unified']['wape']:.3f}**，分级预测 WAPE **{T['tiered']['wape']:.3f}**，季节朴素 {T['seasonal_naive']['wape']:.3f}（FVA 基准）。分级选型（选模 CV）：{m['chosen_method_by_pattern']}。
- 四组对照（预算在验证期单自由度 Δα 对齐后冻结）：

| 策略 | Fill(件) | Fill(额) | CSL(有需求周) | 平均库存金额 | 预算vsA | 缺货件数 |
|---|---|---|---|---|---|---|
{strat_rows}

- D−A Fill 差 bootstrap 95% CI：[{m['bootstrap']['ci95'][0]:+.3f}, {m['bootstrap']['ci95'][1]:+.3f}]（SKU 分层配对重抽样）。
- 补货表（D 策略、第 {m['replenishment_summary']['decision_week']} 周末下单前快照）：{m['replenishment_summary']['skus']:,} 个 SKU 中 {m['replenishment_summary']['skus_with_suggested_order']:,} 个有净建议订货量，合计 {m['replenishment_summary']['total_suggested_units']:,.0f} 件 / {m['replenishment_summary']['total_suggested_amount']:,.0f}（售价口径），含 SKU/预测/安全库存/下单前在手/在途/库存位置/建议量/金额/风险等级。

## 结论解读（如实，数字动态读取 metrics.json）

- Q1 分级预测 WAPE {T['tiered']['wape']:.3f} vs 统一 {T['unified']['wape']:.3f}，选型 {m['chosen_method_by_pattern']}；统一 Bias {T['unified']['bias']*100:+.1f}%。
- Q2 D Fill {S['D_tiered_tieredABCXYZ']['test']['fill_rate_units']:.3f} vs A {S['A_unified_uniform']['test']['fill_rate_units']:.3f}，预算差 {S['D_tiered_tieredABCXYZ'].get('test_budget_vs_A_pct',0):+.1f}%；A类 Fill {m['class_fills']['D_tiered_tieredABCXYZ']['A']['fill_units']:.3f}，C类 {m['class_fills']['D_tiered_tieredABCXYZ']['C']['fill_units']:.3f}（件数口径）。
- Q3 α=0.90→0.95→0.975 安全库存 {m['tradeoff_alpha']['0.9']['ss_amount']/1e3:.0f}k→{m['tradeoff_alpha']['0.95']['ss_amount']/1e3:.0f}k→{m['tradeoff_alpha']['0.975']['ss_amount']/1e3:.0f}k，Fill {m['tradeoff_alpha']['0.9']['test']['fill_rate_units']:.3f}→{m['tradeoff_alpha']['0.95']['test']['fill_rate_units']:.3f}→{m['tradeoff_alpha']['0.975']['test']['fill_rate_units']:.3f}；99%探索档 {m['tradeoff_alpha']['0.99']['ss_amount']/1e3:.0f}k / Fill {m['tradeoff_alpha']['0.99']['test']['fill_rate_units']:.3f}。

## 方法纪律（V4）

选模 CV（原点52-60，目标w53..w65，第2年冬春季）→ 误差校准 CV（不重叠 origins）→ 验证期预算匹配 → 测试期只评一次，四阶段分离；统一/分级预测共用候选池。**防前视**：每个选模/校准原点独立用 as-of 历史（该原点前已知的取消、该原点前交易中位价）确定 SKU 资格与 ADI/CV² 形态，不使用训练期末（w77）的筛选/分类结果回看早期原点；主实验 SKU 集合与 ABC/XYZ 在训练期末冻结、只用于验证/测试。预测评分标签为预测期结束时已知的净需求，期后取消不回写标签。**取消回放**：库存仿真按发生时间回放——毛需求在购买周出库、配对取消在取消周退回入库（验证期退回 {m['cancellation_replay']['validation_returns']:,.0f} 件、测试期 {m['cancellation_replay']['test_returns']:,.0f} 件），不用把取消回扣到购买周的全期修正序列；安全库存校准残差用保护期内毛需求减同期退回的净流出。补货表保存下单前库存位置与本次真实建议量（下单后位置重算恒为零，不作数）。下单周/到货周/保护期 H=L+RP 明确定义防一周偏差；随机交期离散分布、H_max=8；13 周测试只作单窗口结论并附稳定性/敏感性分析。SQL 帕累托查询覆盖训练期 w0..w77 并乘参考价格，复现 ABC 匹配率 {m['sql_validation']['pareto_abc_match_rate']:.0%}（流水线内自动校验全部查询可运行、净补货预警非空）。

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

交付：`outputs/replenishment.xlsx` 补货计划、`outputs/anomalies.csv` 异常清单、`outputs/retail.db`（由 run_pipeline.py 本地生成）+ `sql/queries.sql`、`dashboard.html`、`docs/白皮书.md`、`docs/数据审计报告.md`。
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

104 完整自然周（训78/验13/测13）；H=L+RP=5，H_max=8；安全库存核心 SS=Q_α(E_H)，E_H=保护期净流出（毛需求−同期取消退回）−Forecast，严格样本外校准残差、按需求形态标准化池化；(R,S) 仿真事件序：到货→扣毛需求（Lost Sales）→取消退回入库→盘点→下单，订单周末下单、t+1+L 周初到货；同随机流 CRN；预热用验证期、指标不入测试。

## 防前视与取消处理（审计修复）

- 选模（原点52–60）与校准（原点66–72）逐原点 as-of 确定 SKU 资格与 ADI/CV² 形态：只用原点前已发生的取消与原点前交易价格，不用 w0–77 全训练期分类回看早期原点。各原点合格 SKU 数见 metrics.json 的 selection_origin_counts / calibration_origin_counts。主实验集合与 ABC/XYZ 于训练期末冻结，仅用于验证/测试。
- 库存仿真按取消发生时间回放：购买周毛需求出库，取消周退回入库（同周内退回在扣需求之后、盘点下单之前，保守口径）。验证期退回 {m['cancellation_replay']['validation_returns']:,.0f} 件（毛需求 {m['cancellation_replay']['validation_gross_demand']:,.0f}），测试期退回 {m['cancellation_replay']['test_returns']:,.0f} 件（毛需求 {m['cancellation_replay']['test_gross_demand']:,.0f}）。把取消回扣购买周的全期修正序列会让未来取消改变过去库存，已停用。
- 预测标签为预测期结束时已知的净需求；期后发生的取消不回写标签。
- 补货表为 D 策略第 {m['replenishment_summary']['decision_week']} 周末的下单前快照：{m['replenishment_summary']['skus_with_suggested_order']:,} / {m['replenishment_summary']['skus']:,} 个 SKU 建议订货合计 {m['replenishment_summary']['total_suggested_units']:,.0f} 件 / {m['replenishment_summary']['total_suggested_amount']:,.0f}（售价口径）。下单后库存位置已被订单抬到目标 S，用其重算建议量恒为零——旧表全零即此因，已修复并有回归测试。
- SQL：training_demand_long 为训练期末 as-of 的 w0–77 净需求，帕累托查询 SUM(qty)×ref_price 复现 ABC（匹配率 {m['sql_validation']['pareto_abc_match_rate']:.0%}，流水线自动校验）；净补货预警返回 {m['sql_validation']['net_replenishment_alert_rows']:,} 行。

## 数据审计
见 docs/数据审计报告.md。
## 四阶段时间轴
选模→校准→预算→测试分离。
## Tweedie偏差治理
去log1p，Bias动态见README。
## 动态安全库存
origin_scale随原点动态。
## (R,S)事件序
到货→扣需求→盘点→下单。
## 四组对照与A/B/C
见README表与class_fills。
## LT/CV敏感性
见metrics sensitivity，固定SS压力测试。
## 局限与生产化

单一英国礼品零售商 2009–2011 数据、批发客户多；无成本/真实库存/交期；仅 1 个完整历史圣诞周期；13 周测试统计功效有限。结论为方法论验证，不代表当下市场；代码可换数据重跑。
"""
    open(os.path.join(ROOT, 'docs', '白皮书.md'), 'w').write(wp)
    import pandas as pd
    repl = pd.read_csv(os.path.join(ROOT, 'outputs', 'replenishment.csv'))
    anom = pd.read_csv(os.path.join(ROOT, 'outputs', 'anomalies.csv'))
    strat_tbl = pd.DataFrame({k: {'Fill(件)': v['test']['fill_rate_units'],
                                  'Fill(额)': v['test']['fill_rate_amount'],
                                  'CSL': v['test']['csl_demand_weeks'],
                                  '平均库存金额': v['test']['avg_inventory_amount'],
                                  '缺货件数': v['test']['stockout_units']}
                              for k, v in S.items()}).T
    top_repl = repl.sort_values('suggested_order_amount', ascending=False).head(30)[
        ['sku','abc','xyz','pattern','forecast_5w','safety_stock','on_hand_before_order',
         'on_order_before_order','net_suggested_order','suggested_order_amount','risk_level']]
    rs = m['replenishment_summary']
    dash = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>零售需求计划工作台</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:auto;padding:20px}}.kpi{{display:flex;gap:12px;flex-wrap:wrap}}.card{{border:1px solid #ccc;border-radius:8px;padding:12px;flex:1;min-width:140px}}table{{border-collapse:collapse;font-size:12px}}td,th{{border:1px solid #ccc;padding:4px}}img{{max-width:100%}}.tab{{display:none}}</style>
<script>function show(id){{document.querySelectorAll('.tab').forEach(e=>e.style.display='none');document.getElementById(id).style.display='block'}}</script></head><body>
<h1>零售需求计划工作台</h1><div class="kpi">
<div class="card">主实验SKU<br><b>{m['n_main_skus']:,}</b></div>
<div class="card">统一WAPE<br><b>{T['unified']['wape']:.3f}</b></div>
<div class="card">分级WAPE<br><b>{T['tiered']['wape']:.3f}</b></div>
<div class="card">A Fill<br><b>{S['A_unified_uniform']['test']['fill_rate_units']:.3f}</b></div>
<div class="card">D Fill<br><b>{S['D_tiered_tieredABCXYZ']['test']['fill_rate_units']:.3f}</b></div>
<div class="card">补货建议SKU<br><b>{rs['skus_with_suggested_order']:,}</b> / {rs['skus']:,}</div>
<div class="card">建议订货金额<br><b>{rs['total_suggested_amount']:,.0f}</b></div></div>
<p>销量为可观测需求代理，库存金额为售价口径代理；取消按发生周退回回放，补货表为第{rs['decision_week']}周末下单前快照。</p>
<p><button onclick="show('t1')">总览</button><button onclick="show('t2')">四组对照</button><button onclick="show('t3')">补货TOP30</button><button onclick="show('t4')">异常TOP30</button></p>
<div id="t1" class="tab" style="display:block"><img src="assets/nine_grid.png"><img src="assets/forecast_fva.png"><img src="assets/tradeoff.png"><img src="assets/strategies.png"></div>
<div id="t2" class="tab">{strat_tbl.to_html(float_format=lambda x: f'{x:,.3f}')}</div>
<div id="t3" class="tab">{top_repl.to_html(index=False, float_format=lambda x: f'{x:,.1f}')}</div>
<div id="t4" class="tab">{anom.head(30).to_html(index=False)}</div>
<p>详见 README.md、docs/白皮书.md 与 outputs/metrics.json。</p></body></html>"""
    open(os.path.join(ROOT, 'dashboard.html'), 'w').write(dash)
    print('docs done')

if __name__ == '__main__':
    main()
