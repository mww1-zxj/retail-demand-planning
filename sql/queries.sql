-- outputs/retail.db 由 run_pipeline.py 本地生成
-- 表: sku_dim(sku,abc,xyz,pattern,ref_price,train_sales_amount)
--     training_demand_long(sku,week_idx,qty) 训练期 w0..w77 净需求(训练期末 as-of 口径, ABC 的计算基础)
--     weekly_flow(sku,week_idx,gross_demand,paired_qty,returns_qty,net_flow) 历史配对量与模拟回库量按取消发生周记录
--     weekly_demand 毛需求宽表(兼容旧口径) / replenishment 下单前快照补货表
--1 九宫格汇总
SELECT abc, xyz, COUNT(*) AS skus FROM sku_dim GROUP BY abc, xyz ORDER BY abc, xyz;
--2 帕累托累计与 ABC 复现: 训练期全期销量乘参考价格, 累计份额 80/95 分界
WITH train_sales AS (
  SELECT t.sku AS sku, SUM(t.qty) * d.ref_price AS sales_amount
  FROM training_demand_long t
  JOIN sku_dim d ON d.sku = t.sku
  WHERE t.week_idx BETWEEN 0 AND 77
  GROUP BY t.sku, d.ref_price
),
ranked AS (
  SELECT sku, sales_amount,
         SUM(sales_amount) OVER (ORDER BY sales_amount DESC, sku ASC)
           / SUM(sales_amount) OVER () AS cum_share
  FROM train_sales
)
SELECT sku, sales_amount, cum_share,
       CASE WHEN cum_share <= 0.80 THEN 'A'
            WHEN cum_share <= 0.95 THEN 'B' ELSE 'C' END AS abc_reproduced
FROM ranked
ORDER BY sales_amount DESC, sku ASC;
--3 先计算完整历史上的前三周均值，再筛选展示期
WITH rolling AS (
  SELECT sku, week_idx, gross_demand,
         AVG(gross_demand) OVER (PARTITION BY sku ORDER BY week_idx
           ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS roll_mean_prev3
  FROM weekly_flow
)
SELECT sku, week_idx, gross_demand, roll_mean_prev3
FROM rolling
WHERE week_idx BETWEEN 85 AND 90
ORDER BY sku, week_idx
LIMIT 20;
--4 净补货预警: 下单前库存位置口径, 建议订货量大于 0, 按金额降序
SELECT sku, abc, xyz, pattern, forecast_5w, safety_stock, target_S,
       on_hand_before_order, on_order_before_order, inv_position_before_order,
       net_suggested_order, suggested_order_amount, risk_level
FROM replenishment
WHERE net_suggested_order > 0
ORDER BY suggested_order_amount DESC;
--5 A/B/C 类安全库存金额占比
SELECT abc, SUM(safety_stock * ref_price) / SUM(target_S * ref_price) AS ss_share
FROM replenishment GROUP BY abc ORDER BY abc;
--6 补货建议覆盖: 有建议量与零建议量 SKU 数(按 ABC)
SELECT abc,
       SUM(CASE WHEN net_suggested_order > 0 THEN 1 ELSE 0 END) AS skus_with_order,
       SUM(CASE WHEN net_suggested_order = 0 THEN 1 ELSE 0 END) AS skus_zero_order,
       SUM(suggested_order_amount) AS suggested_amount
FROM replenishment GROUP BY abc ORDER BY abc;
--7 D 策略配对量与实际退回量核对: 验证期与测试期毛需求和取消退回量
SELECT CASE WHEN week_idx BETWEEN 78 AND 90 THEN 'validation'
            WHEN week_idx BETWEEN 91 AND 103 THEN 'test' END AS period,
       SUM(gross_demand) AS gross_demand, SUM(paired_qty) AS paired_qty, SUM(returns_qty) AS restocked_D,
       SUM(net_flow) AS net_flow
FROM weekly_flow
WHERE week_idx BETWEEN 78 AND 103
GROUP BY period;
