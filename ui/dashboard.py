"""Lightweight Streamlit Interactive Demo, Chaos Control, and Evaluation Dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

st.set_page_config(page_title="OmniRec-Agent Control Plane", layout="wide")
API_BASE = st.sidebar.text_input("Backend API URL", value="http://127.0.0.1:8000")
USER_ID = st.sidebar.text_input("User ID", value="u_0001")
SESSION_ID = st.sidebar.text_input("Session ID", value="demo-session-1")

st.title("OmniRec-Agent — Fast-Slow Lane Search, Ads, RecSys & Shopping Agent")
tab_shop, tab_chaos, tab_eval = st.tabs(["1. Search & Shopping Agent", "2. Chaos & Resilience Lab", "3. Evaluation Reports"])

with tab_shop:
    col1, col2 = st.columns([3, 1])
    query = col1.text_input(
        "Enter Head Query or Complex Multi-Constraint Request",
        value="I need a durable waterproof hiking backpack under $120, not black, for 2-day trip",
    )
    force_lane = col2.selectbox("Lane Routing", ["auto", "fast", "agent"])
    if st.button("Run Search / Agent", type="primary"):
        try:
            with httpx.Client(timeout=15.0) as client:
                r = client.post(
                    f"{API_BASE}/v1/agent/shop",
                    json={"user_id": USER_ID, "session_id": SESSION_ID, "message": query, "top_k": 8, "force_lane": force_lane},
                )
                r.raise_for_status()
                data = r.json()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Lane", data["lane"])
            c2.metric("Fallback Level", data["fallback_level"])
            c3.metric("Total Latency (ms)", f"{data['latency']['total_ms']:.2f}")
            c4.metric("Grounded SKUs", f"{len(data['grounded_sku_ids'])} verified")
            if data["degraded_reasons"]:
                st.warning(f"Degraded reasons: {', '.join(data['degraded_reasons'])}")
            st.markdown("#### Agent Advisory Reply")
            st.info(data["reply"])
            st.markdown("#### Ranked Catalog & Sponsored Ads")
            rows = []
            for it in data["items"]:
                rows.append(
                    {
                        "Pos": it["position"],
                        "SKU": it["product_id"],
                        "Ad": "AD" if it["is_ad"] else "Organic",
                        "Title": it["title"][:65],
                        "Brand": it["brand"],
                        "Color": it["color"],
                        "Price ($)": it["price"],
                        "Rel": it["relevance_score"],
                        "pCTR": it["pctr"],
                        "pCVR": it["pcvr"],
                        "eCPM": it["ecpm"],
                        "Sources": ",".join(it["recall_sources"]),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        except Exception as exc:
            st.error(f"Request failed: {exc}")

with tab_chaos:
    st.subheader("Fault Injection & Circuit Breaker Verification")
    dep = st.selectbox("Target Dependency", ["llm", "vector_recall", "onnx_ranker", "redis", "feature_store"])
    c1, c2, c3 = st.columns(3)
    enabled = c1.checkbox("Enable Fault", value=True)
    latency_ms = c2.slider("Injected Latency (ms)", 0, 4000, 2000, step=100)
    force_err = c3.checkbox("Force Error (100%)", value=True)
    b1, b2, b3 = st.columns(3)
    if b1.button("Apply Chaos Rule"):
        r = httpx.post(
            f"{API_BASE}/v1/ops/chaos",
            json={"dependency": dep, "enabled": enabled, "latency_ms": latency_ms, "error_rate": 1.0 if force_err else 0.0, "force_error": force_err},
            timeout=5.0,
        )
        st.json(r.json())
    if b2.button("Reset All Chaos & Breakers"):
        r = httpx.post(f"{API_BASE}/v1/ops/chaos/reset", timeout=5.0)
        st.json(r.json())
    if b3.button("Refresh Live Ops Status"):
        r = httpx.get(f"{API_BASE}/v1/ops/status", timeout=5.0)
        st.json(r.json())

with tab_eval:
    reports_dir = Path(__file__).resolve().parents[1] / "eval" / "reports"
    if not reports_dir.exists():
        st.info("No evaluation reports found yet. Run eval/offline_ablation.py and eval/chaos_benchmark.py first.")
    else:
        for fname in ["week1/ablation.json", "week1/simulator_before.json", "week1/simulator_after.json",
                      "week1/chaos.json", "ablation_latest.json", "simulator_latest.json", "chaos_latest.json"]:
            fpath = reports_dir / fname
            if fpath.exists():
                st.markdown(f"### {fname}")
                st.json(json.loads(fpath.read_text(encoding="utf-8")))
