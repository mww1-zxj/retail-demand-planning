-- Weekly demand by ABC class (train weeks w0..w77, test w91..w103)
SELECT abc, COUNT(*) AS skus FROM weekly_demand GROUP BY abc;
-- Top replenishment value at target stock S
SELECT sku, abc, xyz, pattern, forecast_5w, safety_stock, target_S,
       target_S * ref_price AS stock_value_proxy
FROM replenishment ORDER BY stock_value_proxy DESC LIMIT 50;
-- A-class SKUs with high safety stock share
SELECT sku, safety_stock / NULLIF(target_S,0) AS ss_share
FROM replenishment WHERE abc='A' ORDER BY ss_share DESC LIMIT 50;
