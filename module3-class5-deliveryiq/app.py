"""
DeliveryIQ - File 4 of 4: app.py
================================
Run from this folder (after train.py):  streamlit run app.py
"""

import json

import joblib
import pandas as pd
import streamlit as st

from pipeline import SAFE_FEATURES
from predict import ARTIFACT_PATH, DEFAULT_CUTOFF, NEW_ORDERS_PATH, ROOT, score_dataframe, score_order

st.set_page_config(page_title="DeliveryIQ", layout="wide")
st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")
st.caption("Estimates at checkout whether an order will take more than 30 minutes to arrive.")

if not ARTIFACT_PATH.exists():
    st.error("No saved model found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_model(modified_time: float):
    """Load the saved Pipeline; reloads if train.py writes a new file."""
    return joblib.load(ARTIFACT_PATH)


model = load_model(ARTIFACT_PATH.stat().st_mtime)
threshold = st.slider(
    "Warning cutoff", 0.10, 0.90, DEFAULT_CUTOFF, 0.05,
    help="Orders at or above this probability get a warning. 0.35 was chosen on validation data.",
)

single_tab, batch_tab, results_tab, card_tab = st.tabs(
    ["Single order", "Batch CSV", "Model results", "Model card"]
)

with single_tab:
    c1, c2, c3, c4, c5 = st.columns(5)
    order = {
        "distance_km": c1.number_input("Distance (km)", 0.5, 30.0, 6.5, 0.5),
        "item_count": c2.number_input("Items", 1, 20, 3),
        "estimated_prep_mins": c3.number_input("Est. prep (min)", 2, 60, 11),
        "is_rainy": int(c4.selectbox("Rainy?", ["No", "Yes"], index=1) == "Yes"),
        "is_peak_hour": int(c5.selectbox("Peak hour?", ["No", "Yes"], index=1) == "Yes"),
    }
    result = score_order(order, threshold, model)
    m1, m2 = st.columns(2)
    m1.metric("Probability of being late", f"{result['prob_late']:.1%}")
    m2.metric(f"Decision at cutoff {threshold:.0%}", "Warn: may be late" if result["warn_late"] else "No warning")
    if order["distance_km"] > 8 or order["estimated_prep_mins"] > 15:
        st.warning("Training orders went up to 8 km and 15 minutes of prep. Treat this estimate with care.")

with batch_tab:
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{c}`" for c in SAFE_FEATURES))
    st.download_button("Download a sample CSV", NEW_ORDERS_PATH.read_bytes(), "sample_orders.csv", "text/csv")
    upload = st.file_uploader("Orders CSV", type="csv")
    if upload is not None:
        try:
            scored = score_dataframe(pd.read_csv(upload), threshold, model)
        except (ValueError, UnicodeDecodeError) as err:
            st.error(f"Could not score this file. {err}")
        else:
            if scored.empty:
                st.warning("This file has no orders in it.")
            else:
                ok = scored["status"] == "OK"
                b1, b2, b3 = st.columns(3)
                b1.metric("Orders scored", int(ok.sum()))
                b2.metric("Late warnings", int((scored["warn_late"] == True).sum()))  # noqa: E712
                b3.metric("Rows rejected", int((~ok).sum()))
                st.dataframe(scored, hide_index=True)
                st.download_button("Download results", scored.to_csv(index=False), "scored_orders.csv", "text/csv")

with results_tab:
    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.subheader(f"Validation scoreboard (cutoff {metrics['scoreboard_cutoff']})")
        st.dataframe(pd.DataFrame(metrics["scoreboard"]), hide_index=True)
        st.subheader(f"Cutoff comparison for {metrics['winner']}")
        st.dataframe(pd.DataFrame(metrics["cutoff_comparison"]), hide_index=True)
        st.subheader("Sealed test result")
        st.dataframe(pd.DataFrame([metrics["sealed_test"]]), hide_index=True)
    else:
        st.info("Run `python train.py` to create the metrics report.")

with card_tab:
    st.markdown((ROOT / "MODEL_CARD.md").read_text(encoding="utf-8"))
