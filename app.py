"""Streamlit workbench: streamlit run app.py"""
import json, os
import pandas as pd
import streamlit as st
ROOT = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="零售需求计划工作台", layout="wide")
st.title("基于真实零售交易数据的需求预测与差异化库存计划优化")
m = json.load(open(os.path.join(ROOT, "outputs", "metrics.json")))
st.caption("销量为可观测需求代理；库存金额为售价口径代理；交期为假设参数。")
c1, c2, c3 = st.columns(3)
c1.metric("主实验 SKU", m["n_main_skus"])
c2.metric("测试期统一预测 WAPE", f"{m['forecast_eval']['test']['unified']['wape']:.3f}")
c3.metric("测试期分级预测 WAPE", f"{m['forecast_eval']['test']['tiered']['wape']:.3f}")
st.subheader("四组对照（测试期）")
rows = {k: v["test"] for k, v in m["strategies"].items()}
st.dataframe(pd.DataFrame(rows).T[["fill_rate_units","fill_rate_amount","csl_demand_weeks",
                                   "avg_inventory_amount","stockout_units"]])
st.subheader("九宫格")
st.dataframe(pd.DataFrame(m["nine_grid"]).T)
st.subheader("补货计划（测试期起点）")
st.dataframe(pd.read_csv(os.path.join(ROOT, "outputs", "replenishment.csv")).head(200))
st.subheader("异常商品清单")
st.dataframe(pd.read_csv(os.path.join(ROOT, "outputs", "anomalies.csv")))
for img in ("nine_grid.png","forecast_fva.png","tradeoff.png","strategies.png"):
    p = os.path.join(ROOT, "assets", img)
    if os.path.exists(p):
        st.image(p)
