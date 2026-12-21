-- outputs/retail.db 由 run_pipeline.py 本地生成
--1 九宫格汇总
SELECT abc,xyz,COUNT(*) skus FROM weekly_demand GROUP BY abc,xyz;
--2 帕累托累计
SELECT sku, SUM(w0+w1+w2) s, SUM(SUM(w0+w1+w2)) OVER (ORDER BY SUM(w0+w1+w2) DESC)/SUM(SUM(w0+w1+w2)) OVER () cum_share FROM weekly_demand GROUP BY sku;
--3 防泄露滚动均值
WITH long AS (SELECT sku,85 week_idx,w85 qty FROM weekly_demand UNION ALL SELECT sku,86,w86 FROM weekly_demand UNION ALL SELECT sku,87,w87 FROM weekly_demand UNION ALL SELECT sku,88,w88 FROM weekly_demand UNION ALL SELECT sku,89,w89 FROM weekly_demand UNION ALL SELECT sku,90,w90 FROM weekly_demand)
SELECT sku, week_idx, qty, AVG(qty) OVER (PARTITION BY sku ORDER BY week_idx ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) roll_mean FROM long LIMIT 20;
--4 净补货预警
SELECT r.sku, r.target_S-COALESCE(r.inv_position,0) net FROM replenishment r LEFT JOIN weekly_demand w ON w.sku=r.sku WHERE r.net_suggested_order>0 ORDER BY net DESC;
--5 A类安全库存占比
SELECT abc, SUM(safety_stock*ref_price)/SUM(target_S*ref_price) ss_share FROM replenishment GROUP BY abc;
--6 异常汇总见 anomalies.csv
SELECT abc, COUNT(*) FROM replenishment WHERE net_suggested_order=0 GROUP BY abc;
