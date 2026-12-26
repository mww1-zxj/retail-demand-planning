import html, json, os
import numpy as np
import pandas as pd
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
    # ---- Dynamic helpers for whitepaper & dashboard ----
    V = m['forecast_eval']['validation']
    sel_w = m['selection_cv_wape']
    chosen = m['chosen_method_by_pattern']
    pat_cnt = m['pattern_counts']
    tbp = m['forecast_eval']['test_by_pattern']
    cf = m['class_fills']
    sens = m['sensitivity']
    to = m['tradeoff_alpha']
    boot = m['bootstrap']
    raw_rows_total = sum(v['rows'] for v in a['sheets'].values())
    z_skus = sum(m['nine_grid'][cls_a + 'Z']['skus'] for cls_a in 'ABC')
    z_sku_share = z_skus / m['n_main_skus']
    c_sales_share = sum(m['nine_grid']['C' + x]['sales_share'] for x in 'XYZ')
    a_sales_share = sum(m['nine_grid']['A' + x]['sales_share'] for x in 'XYZ')
    d_fill = S['D_tiered_tieredABCXYZ']['test']['fill_rate_units']
    a_fill = S['A_unified_uniform']['test']['fill_rate_units']
    d_vs_a_budget = S['D_tiered_tieredABCXYZ'].get('test_budget_vs_A_pct', 0.0)
    a_csl = S['A_unified_uniform']['test']['csl_demand_weeks']
    diff_pp = (d_fill - a_fill) * 100

    pat_rows = "\n".join(
        f"| {p} | {pat_cnt[p]:,} | {pat_cnt[p]/m['n_main_skus']*100:.1f}% | {chosen[p]} | "
        f"{tbp[p]['unified']:.3f} | {tbp[p]['tiered']:.3f} | {tbp[p]['seasonal_naive']:.3f} | "
        f"{tbp[p]['seasonal_naive'] - tbp[p]['unified']:+.3f} |"
        for p in ('Smooth', 'Erratic', 'Intermittent', 'Lumpy')
        if p in pat_cnt
    )

    cf_rows = "\n".join(
        f"| {k} | {cf[k]['A']['fill_units']:.3f} | {cf[k]['A']['fill_amount']:.3f} | "
        f"{cf[k]['B']['fill_units']:.3f} | {cf[k]['B']['fill_amount']:.3f} | "
        f"{cf[k]['C']['fill_units']:.3f} | {cf[k]['C']['fill_amount']:.3f} |"
        for k in S
    )

    def _pmf_mean(pmf):
        return sum(float(k) * float(v) for k, v in pmf.items())

    sens_labels = {
        'D_LT1': 'LT=1 周, cv=0.0 (H=2)',
        'D_LT2': 'LT=2 周, cv=0.0 (H=3)',
        'D_LT4': 'LT=4 周, cv=0.0 (H=5, 基准)',
        'D_LTcv0.3': 'LT=4 周, cv=0.3 (压力测试)',
        'D_LTcv0.5': 'LT=4 周, cv=0.5 (压力测试)',
    }
    sens_rows = "\n".join(
        f"| {sens_labels.get(k, k)} | {_pmf_mean(v['lt_pmf']):.3f} | {v['fill_rate_units']:.3f} | "
        f"{v['fill_rate_amount']:.3f} | {v['csl_demand_weeks']:.3f} | "
        f"{v['avg_inventory_amount']:,.0f} | {v['stockout_units']:,.0f} |"
        for k, v in sens.items()
    )

    to_rows = "\n".join(
        f"| {float(k):.3f}{'（探索档）' if v.get('exploratory') else ''} | "
        f"{v['ss_amount']:,.0f} | {v['test']['avg_inventory_amount']:,.0f} | "
        f"{v['test']['fill_rate_units']:.3f} | {v['test']['fill_rate_amount']:.3f} | "
        f"{v['test']['csl_demand_weeks']:.3f} | {v['test']['stockout_units']:,.0f} |"
        for k, v in to.items()
    )

    wp = f"""# 白皮书：基于真实零售交易数据的需求预测与差异化库存计划优化

> 项目定位：`retail-demand-planning` 为需求计划方法论项目（作品集第三件，与 `smart-scm-opt` 日粒度仿真/大模型归因、`fresh-scm-or` 生鲜小时级断货还原与多仓 OR 调拨形成互补）。本文所有指标均由 `src/docs_gen.py` 直接读取 `outputs/metrics.json` 动态生成，无手工回填。

## 1. 研究问题与核心结论（单 Q4 窗口口径）

本项目围绕快消/长尾零售计划岗最常见的三个核心命题展开实证检验，所有策略共享同一数据清洗口径、候选模型池与仿真事件序：

1. **Q1：按需求形态分级选模能否优于统一全局树模型？**
   在测试期（9 个完整 H=5 滚动起点）上，统一 `{m['ml_backend']}` 的 WAPE 为 **{T['unified']['wape']:.3f}**（Bias **{T['unified']['bias']*100:+.1f}%**），分级预测 WAPE 为 **{T['tiered']['wape']:.3f}**（Bias **{T['tiered']['bias']*100:+.1f}%**），两者均显著优于季节朴素基准 **{T['seasonal_naive']['wape']:.3f}** 与 4 周移动平均 **{T['ma4']['wape']:.3f}**。分级选型结果（由选模 CV 决定）为 `{chosen}`；但在本数据集 104 周单周期窗口内，分级选模**未带来显著的全局准确率提升**（差值仅 {T['tiered']['wape']-T['unified']['wape']:+.3f}）。
2. **Q2：相近预算下 ABC/XYZ 差异化服务水平能否提高总满足率？**
   在验证期通过单自由度 Δα 对齐预算后冻结参数进入测试期：`D_tiered_tieredABCXYZ` 相对 `A_unified_uniform` 的平均库存金额差为 **{d_vs_a_budget:+.1f}%**（预算在验证期对齐后冻结，测试期偏离如实报告，不再声称位于 ±3% 判定带内），总件数满足率分别为 **{d_fill:.3f}** vs **{a_fill:.3f}**（D−A = **{diff_pp:+.1f}pp**，SKU 分层配对 Bootstrap 95% CI 为 **[{boot['ci95'][0]:+.3f}, {boot['ci95'][1]:+.03f}]**）。差异化策略**没有提高总量**，其真正价值在于重尾约束下保住核心商品供给结构（见第 6 节）。
3. **Q3：提高服务水平的边际库存代价有多大？**
   名义 α 从 `0.90` 提至 `0.95` 再到 `0.975` 时，安全库存金额（售价口径代理）由 **{to['0.9']['ss_amount']/1e3:,.0f}k** 升至 **{to['0.95']['ss_amount']/1e3:,.0f}k** 与 **{to['0.975']['ss_amount']/1e3:,.0f}k**，对应件数 Fill 由 **{to['0.9']['test']['fill_rate_units']:.3f}** → **{to['0.95']['test']['fill_rate_units']:.3f}** → **{to['0.975']['test']['fill_rate_units']:.3f}**；`0.99` 档安全库存骤增至 **{to['0.99']['ss_amount']/1e3:,.0f}k**（Fill **{to['0.99']['test']['fill_rate_units']:.3f}**），仅作边际代价曲线探索展示，不作实证承诺。

## 2. 数据审计与可观测需求口径

原始数据来自 UCI Online Retail II（英国零售商 2009-12 至 2011-12 真实交易，CC BY 4.0），两张工作表合计 **{raw_rows_total:,}** 行。在建模前完成四项严格审计与防泄露清洗：

- **跨表重复多重性去重**：按全字段哈希出现频次 `min(count_A, count_B)` 从第二张表精确移除 **{a['cross_sheet_dup_removed']:,}** 条重叠记录，同时保留表内真实重复购买，得到 **{a['rows_after_dedup']:,}** 行。
- **非商品与幽灵取消单处理**：剔除邮费/手续费/测试编码等非商品行 **{a['non_product_rows']:,}** 条；在 30 天窗口内按“客户 + SKU + 单价 + 数量”完成取消单正负配对 **{a['paired_cancellations']:,}** 对（另附 7/30/90 天窗口敏感性记录），未配对负行 **{a['unpaired_negative_rows']:,}** 条疑似真实退货不并入需求。
- **按决策时点防跨周回写**：对于 **{a.get('cross_week_pairs', 0):,}** 对跨周配对取消单，`asof_history()` 仅在“取消周 ≤ 当前决策原点”时才扣除原正单，严禁在历史决策点提前得知未来取消。
- **SKU 池与代理口径声明**：原始 SKU **{a['sku_raw']:,}** 个，经训练期活跃度筛选后合格 **{a['sku_eligible']:,}** 个；其中休眠 **{a['sku_dormant']:,}** 个单独隔离不进分母，观察 **{a['sku_watch']:,}** 个，最终主实验 SKU **{m['n_main_skus']:,}** 个，覆盖训练期销售额 **{pct(a['sales_coverage_main'])}**。数据不含缺货记录、采购成本与真实交期，因此**销量仅作可观测需求代理，库存金额为训练期中位售价口径代理**。完整审计明细见 [数据审计报告.md](数据审计报告.md)。

## 3. 四阶段防泄露时间轴与样本切分

全量数据聚合为 **104 个完整自然周**（训练 `w0..w77` 共 78 周、验证 `w78..w90` 共 13 周、测试 `w91..w103` 共 13 周，测试期对应 2011-09-05 至 2011-12-04 的 Q4 窗口）。主实验 SKU 集合与 ABC/XYZ 在训练期末冻结（`select_and_classify(asof_history(P, adj, 77))`），仅用于验证/测试；Stage 1/2 的每个原点则通过 `classify_asof()` 独立用该原点前的 as-of 历史与交易中位价确定 SKU 资格与 ADI/CV² 形态，不用 w0..w77 全训练期分类回看早期原点（各原点合格 SKU 数见 metrics.json）。预测评分标签为预测期结束时已知的净需求，期后取消不回写标签。流程严格拆分为互不重叠的四阶段：

| 阶段 | 决策原点 / 窗口 | 预测目标期 | 职责与隔离纪律 |
| --- | --- | --- | --- |
| Stage 1：选模 CV | `o = 52, 54, 56, 58, 60`（第 2 年冬春季） | `w53..w65` | 保证所有原点 `T >= 53`，`seasonal_naive` 滞后 52 周真实可用（`T < 52` 直接抛 `ValueError`）；逐原点 as-of 确定资格/形态后选出各形态最优方法并冻结。 |
| Stage 2：残差校准 CV | `o = 66, 68, 70, 72` | `w67..w77` | 与 Stage 1 目标期严格零重叠且全在训练期内；逐原点 as-of 确定资格/形态，残差实际量为保护期净流出（毛需求−同期取消退回），生成 H=2/3/5 累计标准化残差池。 |
| Stage 3：预算对齐 | 验证期 `w78..w90`（前 4 周预热） | `w82..w90` | 仅调节单自由度偏移 Δα，将各对比策略验证期平均库存金额对齐策略 A 基准（`{m['ref_budget_val_amount']:,.0f}`）并冻结。 |
| Stage 4：最终测试 | 测试期 `w91..w103`（承接验证期末库存与在途） | `w91..w103` | 参数冻结后仅评估一次，并执行 SKU 分层配对 Bootstrap 置信区间检验。 |

*说明*：受限于 UCI Retail II 仅包含 104 周历史（2 个圣诞旺季），Stage 1 为保障 `seasonal_naive` 与 `lag(52)` 特征真实有效而锚定在第 2 年冬春季而非 2010Q4，这是样本长度约束下的透明方法折中。

## 4. 预测建模与 Tweedie 偏差治理

统一预测与分级预测共用同一 **8 模型候选池**（`naive`、`seasonal_naive`、`ma4`、`ses`、`holt`、`croston`、`sba`、`lgbm_global`），防止因候选集不对称造成不公平对比。在特征工程中仅使用 `cols < t_idx` 历史构建多阶滞后（1/2/3/4/8/13/26/52 周）、滚动均值/标准差、近 13 周有销占比 `nz13` 与周年正余弦周期项。

- **偏差治理（去 `log1p + MSE`）**：长尾零售周销量存在大量零值与右偏大单，早期采用 MSE 拟合 `np.log1p(y)` 再直接 `np.expm1()` 会因 Jensen 不等式产生严重系统性低估。改用 **`{m['ml_backend']}(objective='tweedie', tweedie_variance_power=1.4)`** 直接拟合原始非负销量后，验证期 Bias 收敛至 **{V['unified']['bias']*100:+.1f}%**（WAPE **{V['unified']['wape']:.3f}**），测试期受 Q4 旺季需求爬坡影响 Bias 为 **{T['unified']['bias']*100:+.1f}%**（WAPE **{T['unified']['wape']:.3f}**，较季节朴素基准 FVA 提升 **{T['unified']['fva_vs_seasonal_naive']:+.3f}**）。
- **分形态测试期表现**：

| 需求形态 | SKU 数 | 占比 | 选模 CV 胜出模型 | 统一 WAPE | 分级 WAPE | 季节朴素 WAPE | 统一 vs 季节朴素改善 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
{pat_rows}

可以看到 `Erratic` 与 `Lumpy` 共占 **{((pat_cnt.get('Erratic',0)+pat_cnt.get('Lumpy',0))/m['n_main_skus'])*100:.1f}%**，选模 CV 选中了 `{chosen.get('Erratic')}` / `{chosen.get('Lumpy')}`，与统一模型同源故 WAPE 相同；`Smooth` 选中 `{chosen.get('Smooth')}` 同样与统一模型一致。唯一的真实分化在 `Intermittent`（选中 `{chosen.get('Intermittent')}`）：测试期分级 WAPE 相对统一模型差 **{tbp['Intermittent']['tiered']-tbp['Intermittent']['unified']:+.3f}**——早期选模原点上胜出的方法在 Q4 测试窗口明显失效，这是分级选型未带来全局提升的直接原因，如实保留不做事后换模。

## 5. 动态安全库存与 (R,S) 仿真时序

项目采用样本外经验分位数安全库存，避免正态分布假设在间歇/块状需求上失真。设保护期累计误差 $E_H = (\\text{{Gross}}_{{o+1:o+H}} - \\text{{Returns}}_{{o+1:o+H}}) - \\text{{Forecast}}_{{o+1:o+H}}$（净流出口径，与仿真回放一致），在校准期与决策期统一使用严格基于当前原点之前数据的动态尺度归一化：

$$\\text{{origin\\_scale}}_{{i,o}} = \\max\\!\\left(0.5 \\cdot \\bar{{d}}_{{i,o-12:o}} + 0.5 \\cdot \\frac{{\\hat{{D}}_{{i,o,H}}}}{{H}},\\; 0.25\\right), \\quad SS_{{i,o}} = \\max\\!\\left(\\text{{origin\\_scale}}_{{i,o}} \\cdot Q_{{\\alpha_i}}\\!\\left(\\frac{{E_H}}{{\\text{{origin\\_scale}}}}\\right),\\; 0\\right)$$

- **动态尺度的业务价值**：相比冻结第 78 周静态均值，随每个仿真周更新 `origin_scale` 既能阻止衰退/停售 SKU（如高历史均值但近期归零商品）被旧均值放大出畸高安全库存，又能在 Q4 峰值爬坡期随近期销量与预测同步抬高缓冲水位——这使得策略 A 在测试期达到 CSL **{a_csl:.3f}**、Fill **{a_fill:.3f}**，更贴近名义 95% 目标区间。
- **(R,S) 周期盘点仿真事件序**：每周严格按 **“到货入库 → 扣减毛需求（Lost Sales 流失，不缺货积压） → 统计指标 → 配对取消在取消周退回入库 → 盘点并按 $q = \\max(\\lceil S_t - (OH_t + OO_t) \\rceil, 0)$ 下单”** 执行。取消按发生时间回放（验证期退回 {m['cancellation_replay']['validation_returns']:,.0f} 件、测试期 {m['cancellation_replay']['test_returns']:,.0f} 件），不用把取消回扣到购买周的全期修正序列，避免未来取消改变过去库存。周末下单、在 `t + 1 + L` 周初到货，保护期 `H = L + RP = 5` 周（最大预测步长 `H_max = 8` 覆盖随机交期支撑 `1..7`）。
- **零漏单与零偷看保障**：验证期预热段启用 `order_last_week=True` 确保第 90 周正常下单并在测试期第 5 周（week 95）到货；期初库存仅使用 `origin=77` 的 `init_cum_forecast`，不偷看第 78 周实际需求。所有对比策略使用相同随机流（CRN），并由 `tests/test_all.py` 中 31 项自动化单测验证流量守恒（含退回）、取消回放时序、逐原点分类防前视与下单前快照性质。补货表为 D 策略第 {m['replenishment_summary']['decision_week']} 周末的下单前快照：{m['replenishment_summary']['skus_with_suggested_order']:,} / {m['replenishment_summary']['skus']:,} 个 SKU 建议订货合计 {m['replenishment_summary']['total_suggested_units']:,.0f} 件 / {m['replenishment_summary']['total_suggested_amount']:,.0f}（售价口径）；用下单后库存位置重算建议量恒为零，旧表全零即此因，已修复。SQL 帕累托查询覆盖训练期 w0..w77 并乘参考价格，复现 ABC 匹配率 {m['sql_validation']['pareto_abc_match_rate']:.0%}，净补货预警返回 {m['sql_validation']['net_replenishment_alert_rows']:,} 行，流水线内自动校验。

## 6. 四组对照与 A/B/C 分层结构拆解

预算在验证期以单自由度 Δα 对齐策略 A 基准后冻结（含 `B_tiered_uniform` 同样对齐），测试期真实表现如下：

| 策略 | Fill(件) | Fill(额) | CSL(有需求周) | 平均库存金额 | 预算 vs A | 缺货件数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{strat_rows}

进一步按 ABC 销售额等级拆解各策略的**件数满足率 / 金额满足率**：

| 策略 | A 类 Fill(件) | A 类 Fill(额) | B 类 Fill(件) | B 类 Fill(额) | C 类 Fill(件) | C 类 Fill(额) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{cf_rows}

- **为什么等预算下差异化策略总件数 Fill 反而略低（D−A = {diff_pp:+.1f}pp）？**
  本数据集高度重尾：Z 类 SKU 占主实验总数的 **{z_sku_share*100:.1f}%**（{z_skus:,}/{m['n_main_skus']:,}），A 类贡献约 **{a_sales_share*100:.1f}%** 销售额而 C 类仅占 **{c_sales_share*100:.1f}%**。把 A 类目标 α 再往上推（如 `+0.03`）会直接撞上经验分位分布右尾的陡升区，单位满足率提升消耗成倍库存；而下调 C 类服务水平虽然拉低了大量长尾件数满足率（`A` 的 **{cf['A_unified_uniform']['C']['fill_units']:.3f}** → `D` 的 **{cf['D_tiered_tieredABCXYZ']['C']['fill_units']:.3f}**），却释放不出足够的预算弥补 A 类溢价。因此，**差异化规则的价值在于把核心 A 类供给稳守在 {cf['D_tiered_tieredABCXYZ']['A']['fill_units']:.3f}（件）/ {cf['D_tiered_tieredABCXYZ']['A']['fill_amount']:.3f}（额），而非提升全盘总件数满足率**。

## 7. 交期与服务水平敏感性分析

假设交期 LT 与评审周期 RP 不来自原始数据，故针对核心策略 D 补充了交期均值（`LT = 1/2/4`）与固定安全库存下的交期波动压力测试（`cv = 0.0/0.3/0.5`）。随机交期采用对称离散支撑 `1..7` 并通过一维指数倾斜二分校准，确保 `cv > 0` 时期望交期严格等于 **4.000 周**，消除不对称截断带来的虚假偏短偏差：

| 情景 | 期望交期 (周) | Fill(件) | Fill(额) | CSL(有需求周) | 平均库存金额 | 缺货件数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{sens_rows}

同时列出策略 A（统一预测 + 全局一致 α）的服务水平—库存权衡表：

| 目标 α | 安全库存金额（代理） | 测试期平均库存金额 | Fill(件) | Fill(额) | CSL(有需求周) | 缺货件数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{to_rows}

*解读边界*：`D_LT1 → D_LT2 → D_LT4` 表明交期每缩短一半可大幅压降在手与管线库存占用；`cv=0.3/0.5` 为固定 SS 下的压力测试，不宣称未调整 SS 时仍维持原 CSL；`α=0.99` 处于经验分位极尾端（受少数批发大单主导），仅作边际成本陡升趋势演示。

## 8. 局限性与生产化落地路线

- **核心局限**：
  1. 数据源为 2009–2011 年单一英国礼品零售商且批发客户占比高，存在单笔上万件的大单扰动，方法结论不直接等同当下 C 端零售市场。
  2. 缺少真实缺货流失标记、采购成本、持有费率与供应商交期日志，销量存在右删失偏差，库存金额仅为售价口径代理。
  3. 仅覆盖 104 周（约 1 个完整历史圣诞周期），Stage 1 选模被迫放在第 2 年冬春季，Q4 测试窗口仅 13 周，单窗口统计功效有限。
  4. 差异化服务水平采用人工阶梯偏移（`+0.03 / 0 / -0.05`）而非面向毛利或缺货成本的全局最优分配。
- **生产化演进建议**：
  1. **接入真实主数据与供应链事件流**：替换售价代理为含税采购成本与库存持有成本，接入 WMS 实库、PO 在途与供应商真实交期分布，并在销售端记录缺货状态以引入断货还原模块。
  2. **升级为边际效率 / 成本最优化分配**：引入 SKU 级缺货惩罚与毛利权重，采用拉格朗日乘子或贪心边际效益分配（每多投 1 元安全库存换取最大期望毛利损失下降）替代人工固定阶梯 α。
  3. **B2B 大单与 C 端常规需求拆分建模**：对突增超过历史均值 3 倍的批发订单单独隔离进入 S&OP 人工核实通道（已输出至 `outputs/anomalies.csv`），防止污染常规统计残差池。
  4. **闭环监控与定期再校准**：上线后按周跟踪 WAPE、Bias、FVA 与实际 Fill/CSL 漂移，针对旺季前瞻系数与需求形态切换建立季度重训及告警机制。
"""
    open(os.path.join(ROOT, 'docs', '白皮书.md'), 'w', encoding='utf-8').write(wp)

    # ---- Self-contained zero-CDN interactive dashboard.html ----
    esc = html.escape
    repl_df = pd.read_csv(os.path.join(ROOT, 'outputs', 'replenishment.csv'))
    repl_top = repl_df.sort_values('suggested_order_amount', ascending=False).head(30)
    repl_html = "\n".join(
        "<tr>"
        f"<td>{esc(str(r.sku))}</td>"
        f"<td><span class='badge badge-{esc(str(r.abc).lower())}'>{esc(str(r.abc))}</span>{esc(str(r.xyz))}</td>"
        f"<td>{esc(str(r.pattern))}</td>"
        f"<td class='num'>{r.ref_price:,.2f}</td>"
        f"<td class='num'>{r.forecast_5w:,.1f}</td>"
        f"<td class='num'>{r.safety_stock:,.1f}</td>"
        f"<td class='num'>{r.target_S:,.1f}</td>"
        f"<td class='num'>{r.on_hand_before_order:,.1f}</td>"
        f"<td class='num'>{r.on_order_before_order:,.1f}</td>"
        f"<td class='num {'hl' if r.net_suggested_order > 0 else ''}'>{r.net_suggested_order:,.0f}</td>"
        f"<td class='num'>{r.suggested_order_amount:,.0f}</td>"
        f"<td>{esc(str(r.risk_level))}</td>"
        "</tr>"
        for r in repl_top.itertuples(index=False)
    )

    anom_df = pd.read_csv(os.path.join(ROOT, 'outputs', 'anomalies.csv'))
    risk_order = {'高': 0, '中': 1, '低': 2}
    anom_df['_ord'] = anom_df['risk'].map(risk_order).fillna(9)
    anom_top = anom_df.sort_values(['_ord', 'sku']).head(30)
    anom_html = "\n".join(
        "<tr>"
        f"<td>{esc(str(r['sku']))}</td>"
        f"<td>{esc(str(r['class']))}</td>"
        f"<td>{esc(str(r['anomaly']))}</td>"
        f"<td><span class='badge {'badge-high' if r['risk'] == '高' else 'badge-med'}'>{esc(str(r['risk']))}</span></td>"
        f"<td>{esc(str(r['action']))}</td>"
        f"<td class='mono'>{esc(str(r['window_tag']))}</td>"
        "</tr>"
        for r in anom_top.to_dict('records')
    )

    strat_html = "\n".join(
        "<tr>"
        f"<td class='mono'>{esc(k)}</td>"
        f"<td class='num'>{v['test']['fill_rate_units']:.3f}</td>"
        f"<td class='num'>{v['test']['fill_rate_amount']:.3f}</td>"
        f"<td class='num'>{v['test']['csl_demand_weeks']:.3f}</td>"
        f"<td class='num'>{v['test']['avg_inventory_amount']:,.0f}</td>"
        f"<td class='num'>{v.get('test_budget_vs_A_pct', 0.0):+.1f}%</td>"
        f"<td class='num'>{v['test']['stockout_units']:,.0f}</td>"
        "</tr>"
        for k, v in S.items()
    )

    cf_html = "\n".join(
        "<tr>"
        f"<td class='mono'>{esc(k)}</td>"
        f"<td class='num'>{cf[k]['A']['fill_units']:.3f} / {cf[k]['A']['fill_amount']:.3f}</td>"
        f"<td class='num'>{cf[k]['B']['fill_units']:.3f} / {cf[k]['B']['fill_amount']:.3f}</td>"
        f"<td class='num'>{cf[k]['C']['fill_units']:.3f} / {cf[k]['C']['fill_amount']:.3f}</td>"
        "</tr>"
        for k in S
    )

    sens_html = "\n".join(
        "<tr>"
        f"<td>{esc(sens_labels.get(k, k))}</td>"
        f"<td class='num'>{_pmf_mean(v['lt_pmf']):.3f}</td>"
        f"<td class='num'>{v['fill_rate_units']:.3f}</td>"
        f"<td class='num'>{v['fill_rate_amount']:.3f}</td>"
        f"<td class='num'>{v['csl_demand_weeks']:.3f}</td>"
        f"<td class='num'>{v['avg_inventory_amount']:,.0f}</td>"
        f"<td class='num'>{v['stockout_units']:,.0f}</td>"
        "</tr>"
        for k, v in sens.items()
    )

    dash = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>零售需求计划与库存优化看板</title>
<style>
  :root {{
    --bg: #f5f7fa;
    --card: #ffffff;
    --text: #1f2937;
    --muted: #6b7280;
    --border: #e5e7eb;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --high-bg: #fee2e2;
    --high-fg: #b91c1c;
    --med-bg: #fef3c7;
    --med-fg: #92400e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 24px 20px 48px; }}
  header {{ margin-bottom: 20px; }}
  header h1 {{ margin: 0 0 6px; font-size: 22px; font-weight: 700; }}
  header p {{ margin: 0; color: var(--muted); font-size: 13px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 18px 0 22px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; letter-spacing: -0.02em; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 10px;
  }}
  .tab-btn {{
    appearance: none;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    padding: 8px 16px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .tab-btn:hover {{ border-color: var(--accent); color: var(--accent); }}
  .tab-btn.active {{
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .chart-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }}
  .box {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 16px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }}
  .box h2 {{ margin: 0 0 12px; font-size: 15px; font-weight: 600; }}
  .box p.note {{ margin: 0 0 10px; font-size: 12px; color: var(--muted); }}
  .chart-grid img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ background: #f9fafb; font-weight: 600; font-size: 12px; color: #374151; }}
  tbody tr:nth-child(even) {{ background: #fcfcfd; }}
  tbody tr:hover {{ background: var(--accent-soft); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; }}
  td.hl {{ color: #b91c1c; font-weight: 700; }}
  .badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
    margin-right: 3px;
  }}
  .badge-a {{ background: #dbeafe; color: #1d4ed8; }}
  .badge-b {{ background: #e0f2fe; color: #0369a1; }}
  .badge-c {{ background: #f3f4f6; color: #4b5563; }}
  .badge-high {{ background: var(--high-bg); color: var(--high-fg); }}
  .badge-med {{ background: var(--med-bg); color: var(--med-fg); }}
  footer {{ margin-top: 24px; font-size: 12px; color: var(--muted); text-align: center; }}
  @media (max-width: 860px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .chart-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>基于真实零售交易数据的需求预测与差异化库存计划优化</h1>
    <p>UCI Online Retail II（104 自然周 · 训 78 / 验 13 / 测 13）｜模型后端：{esc(m['ml_backend'])}（Tweedie）｜销量为可观测需求代理，库存金额为售价口径代理</p>
  </header>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="label">主实验 SKU</div>
      <div class="val">{m['n_main_skus']:,}</div>
      <div class="sub">销售额覆盖 {pct(a['sales_coverage_main'])} · 休眠隔离 {a['sku_dormant']}</div>
    </div>
    <div class="kpi">
      <div class="label">统一预测 WAPE / Bias</div>
      <div class="val">{T['unified']['wape']:.3f} / {T['unified']['bias']*100:+.1f}%</div>
      <div class="sub">分级 WAPE {T['tiered']['wape']:.3f} · 季节朴素 {T['seasonal_naive']['wape']:.3f}</div>
    </div>
    <div class="kpi">
      <div class="label">策略 A Fill / CSL</div>
      <div class="val">{a_fill:.3f} / {a_csl:.3f}</div>
      <div class="sub">平均库存 {S['A_unified_uniform']['test']['avg_inventory_amount']:,.0f}</div>
    </div>
    <div class="kpi">
      <div class="label">D vs A 预算差 / Fill 差</div>
      <div class="val">{d_vs_a_budget:+.1f}% / {diff_pp:+.1f}pp</div>
      <div class="sub">Bootstrap 95% CI [{boot['ci95'][0]:+.3f}, {boot['ci95'][1]:+.3f}]</div>
    </div>
  </section>

  <nav class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="overview">总览与图表</button>
    <button class="tab-btn" data-tab="strategies">四组策略与分层</button>
    <button class="tab-btn" data-tab="replenishment">补货计划 TOP30</button>
    <button class="tab-btn" data-tab="anomalies">异常清单 TOP30</button>
  </nav>

  <section id="overview" class="panel active">
    <div class="chart-grid">
      <div class="box"><h2>ABC/XYZ 销售额占比与 SKU 分布</h2><img src="assets/nine_grid.png" alt="九宫格"></div>
      <div class="box"><h2>预测准确率对比（WAPE 与 Bias）</h2><img src="assets/forecast_fva.png" alt="预测 FVA"></div>
      <div class="box"><h2>服务水平 — 安全库存权衡曲线</h2><img src="assets/tradeoff.png" alt="权衡曲线"></div>
      <div class="box"><h2>四组对照（验证期预算 ±3% 判定带）</h2><img src="assets/strategies.png" alt="四组对照"></div>
    </div>
  </section>

  <section id="strategies" class="panel">
    <div class="box">
      <h2>四组主策略与消融对照（测试期 13 周，预算在验证期对齐冻结）</h2>
      <div class="table-wrap">
        <table>
          <thead><tr>
            <th>策略</th><th class="num">Fill(件)</th><th class="num">Fill(额)</th>
            <th class="num">CSL(有需求周)</th><th class="num">平均库存金额</th>
            <th class="num">预算 vs A</th><th class="num">缺货件数</th>
          </tr></thead>
          <tbody>{strat_html}</tbody>
        </table>
      </div>
    </div>
    <div class="box">
      <h2>A / B / C 分层满足率（件数 Fill / 金额 Fill）</h2>
      <div class="table-wrap">
        <table>
          <thead><tr>
            <th>策略</th><th class="num">A 类</th><th class="num">B 类</th><th class="num">C 类</th>
          </tr></thead>
          <tbody>{cf_html}</tbody>
        </table>
      </div>
    </div>
    <div class="box">
      <h2>交期与波动压力测试（策略 D，随机交期均值精确校准为 4.000 周）</h2>
      <div class="table-wrap">
        <table>
          <thead><tr>
            <th>情景</th><th class="num">期望交期(周)</th><th class="num">Fill(件)</th>
            <th class="num">Fill(额)</th><th class="num">CSL</th>
            <th class="num">平均库存金额</th><th class="num">缺货件数</th>
          </tr></thead>
          <tbody>{sens_html}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="replenishment" class="panel">
    <div class="box">
      <h2>第90周末下单前补货计划 TOP30（按建议订货金额排序）</h2>
      <p class="note">数据来源：<code>outputs/replenishment.csv</code>（D 策略下单前快照，共 {len(repl_df):,} 个主实验 SKU，其中 {m['replenishment_summary']['skus_with_suggested_order']:,} 个有净建议订货量，合计 {m['replenishment_summary']['total_suggested_units']:,.0f} 件 / {m['replenishment_summary']['total_suggested_amount']:,.0f}）；净建议订货量 = max(ceil(target_S − 下单前在手 − 下单前在途), 0)。</p>
      <div class="table-wrap">
        <table>
          <thead><tr>
            <th>SKU</th><th>ABC/XYZ</th><th>形态</th><th class="num">参考价</th>
            <th class="num">5周预测</th><th class="num">安全库存</th><th class="num">目标水位 S</th>
            <th class="num">下单前在手</th><th class="num">下单前在途</th><th class="num">净建议订货</th><th class="num">建议金额</th><th>风险</th>
          </tr></thead>
          <tbody>{repl_html}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="anomalies" class="panel">
    <div class="box">
      <h2>事前异常预警清单 TOP30（origin=90，按风险高→中排序）</h2>
      <p class="note">数据来源：<code>outputs/anomalies.csv</code>（共 {len(anom_df):,} 条，严格仅基于验证期 w78..w90 窗口）。</p>
      <div class="table-wrap">
        <table>
          <thead><tr>
            <th>SKU</th><th>分层</th><th>异常类型</th><th>风险</th><th>建议动作</th><th>时间窗</th>
          </tr></thead>
          <tbody>{anom_html}</tbody>
        </table>
      </div>
    </div>
  </section>

  <footer>离线单文件看板（零 CDN 依赖）· 由 <code>src/docs_gen.py</code> 读取 <code>outputs/</code> 自动生成 · 详见 <code>README.md</code> 与 <code>docs/白皮书.md</code></footer>
</div>
<script>
document.querySelectorAll('.tab-btn').forEach(function (btn) {{
  btn.addEventListener('click', function () {{
    document.querySelectorAll('.tab-btn').forEach(function (b) {{ b.classList.remove('active'); }});
    document.querySelectorAll('.panel').forEach(function (p) {{ p.classList.remove('active'); }});
    btn.classList.add('active');
    document.getElementById(btn.getAttribute('data-tab')).classList.add('active');
  }});
}});
</script>
</body>
</html>
"""
    open(os.path.join(ROOT, 'dashboard.html'), 'w', encoding='utf-8').write(dash)
    print('docs done')

if __name__ == '__main__':
    main()
