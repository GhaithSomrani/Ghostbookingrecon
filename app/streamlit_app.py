"""Front-desk demo: score a booking through the API and read the latest drift audit.

streamlit run app/streamlit_app.py      (API_URL defaults to http://localhost:8000)
"""

from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
ROOT = Path(__file__).resolve().parents[1]
DRIFT_DIR = ROOT / "reports" / "drift"

ACCENT, CRITICAL, WARNING, NEUTRAL = "#1f6b66", "#b2412f", "#a66a12", "#b9b4aa"
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip
COUNTRIES = ["PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "BEL", "BRA", "NLD", "USA", "CHE"]

st.set_page_config(page_title="Hotel cancellation risk", layout="wide")
st.markdown(
    """
<style>
  #MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
  .block-container {padding-top: 2rem; max-width: 1240px;}
  h1 {font-weight: 500 !important; font-size: 28px !important; letter-spacing: -0.01em;}
  h3 {font-weight: 500 !important; font-size: 16px !important;}
  .meta {color: #8f8b83; font-family: ui-monospace, Menlo, monospace; font-size: 12px;}
  .figure {font-size: 56px; line-height: 64px; font-weight: 500;
           font-variant-numeric: tabular-nums; margin: 4px 0 4px;}
  .label {color: #8f8b83; font-size: 13px;}
  .track {position: relative; height: 10px; border-radius: 5px; background: #f3f1ed;
          border: 1px solid #e4e1db; margin: 20px 0 8px;}
  .fill {position: absolute; inset: 0 auto 0 0; border-radius: 5px;}
  .tick {position: absolute; top: -8px; bottom: -8px; width: 1px; background: #1d1c1a;}
  .tick span {position: absolute; top: -20px; left: 6px; white-space: nowrap;
              font: 12px ui-monospace, Menlo, monospace; color: #5d5a54;}
  .risk {display: inline-flex; align-items: center; gap: 8px; font-weight: 500; margin-top: 16px;}
  .dot {width: 8px; height: 8px; border-radius: 4px; display: inline-block;}
  .action {color: #5d5a54; margin-top: 4px;}
  .card {border: 1px solid #e4e1db; border-radius: 14px; padding: 24px; background: #fdfcfa;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(ttl=10)
def api_health() -> dict | None:
    """Return the API's /health payload, or None when it is unreachable (cached 10 s)."""
    try:
        return requests.get(f"{API_URL}/health", timeout=3).json()
    except requests.RequestException:
        return None


health = api_health()
st.title("Hotel cancellation risk")
if health and health.get("model_loaded"):
    shadow = f" · shadow v{health['shadow_version']}" if health.get("shadow_version") else ""
    st.markdown(
        f"<div class='meta'>Model v{health['model_version']} · {health['model_type']} · "
        f"{health['model_source']}{shadow} · {API_URL}</div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(f"<div class='meta'>API not reachable at {API_URL}</div>", unsafe_allow_html=True)

score_tab, drift_tab = st.tabs(["Score a booking", "Drift audit"])

with score_tab:
    form_col, result_col = st.columns([3, 2], gap="large")
    with form_col:
        with st.form("booking"):
            st.markdown("### Booking")
            c1, c2, c3 = st.columns(3)
            hotel = c1.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
            month = c2.selectbox("Arrival month", MONTHS, index=6)
            lead_time = c3.number_input("Lead time, days", 0, 700, 120)
            c1, c2, c3 = st.columns(3)
            weekend = c1.number_input("Weekend nights", 0, 20, 1)
            week = c2.number_input("Week nights", 0, 50, 3)
            adr = c3.number_input("Daily rate, €", 0.0, 1000.0, 135.0, step=5.0)
            c1, c2, c3 = st.columns(3)
            adults = c1.number_input("Adults", 1, 10, 2)
            children = c2.number_input("Children", 0, 10, 0)
            requests_n = c3.number_input("Special requests", 0, 5, 1)

            st.markdown("### Channel and guest")
            c1, c2, c3 = st.columns(3)
            segment = c1.selectbox(
                "Market segment",
                ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate"],
            )
            channel = c2.selectbox("Distribution channel", ["TA/TO", "Direct", "Corporate", "GDS"])
            deposit = c3.selectbox("Deposit", ["No Deposit", "Non Refund", "Refundable"])
            c1, c2, c3 = st.columns(3)
            customer = c1.selectbox(
                "Customer type", ["Transient", "Transient-Party", "Contract", "Group"]
            )
            country = c2.selectbox("Country", COUNTRIES)
            room = c3.selectbox("Room type", list("ADEFGBCH"))
            c1, c2, c3 = st.columns(3)
            meal = c1.selectbox("Meal", ["BB", "HB", "FB", "SC"])
            prev_cancel = c2.number_input("Previous cancellations", 0, 30, 0)
            repeated = c3.checkbox("Repeat guest")
            submitted = st.form_submit_button("Score booking", type="primary")

    with result_col:
        st.markdown("### Risk")
        if submitted:
            booking = {
                "hotel": hotel,
                "lead_time": int(lead_time),
                "arrival_date_month": month,
                "stays_in_weekend_nights": int(weekend),
                "stays_in_week_nights": int(week),
                "adults": int(adults),
                "children": int(children),
                "babies": 0,
                "meal": meal,
                "country": country,
                "market_segment": segment,
                "distribution_channel": channel,
                "is_repeated_guest": int(repeated),
                "previous_cancellations": int(prev_cancel),
                "previous_bookings_not_canceled": 0,
                "reserved_room_type": room,
                "deposit_type": deposit,
                "agent": 9.0 if channel == "TA/TO" else None,
                "company": None,
                "days_in_waiting_list": 0,
                "customer_type": customer,
                "adr": float(adr),
                "total_of_special_requests": int(requests_n),
            }
            try:
                resp = requests.post(f"{API_URL}/predict", json=booking, timeout=10)
                resp.raise_for_status()
                st.session_state["result"] = resp.json()
            except requests.RequestException as exc:
                st.session_state["result"] = None
                st.error(f"The API did not answer: {exc}")

        result = st.session_state.get("result")
        if result:
            p = result["cancel_probability"]
            color = {"high": CRITICAL, "medium": WARNING, "low": NEUTRAL}[result["risk_level"]]
            fill = ACCENT if result["will_cancel"] else NEUTRAL
            st.markdown(
                f"""
<div class="card">
  <div class="label">Probability of cancellation</div>
  <div class="figure">{p:.0%}</div>
  <div class="track"><span class="fill" style="width:{p * 100:.1f}%;background:{fill}"></span>
    <span class="tick" style="left:50%"><span>threshold 50%</span></span></div>
  <div class="risk"><span class="dot" style="background:{color}"></span>
    {result["risk_level"].capitalize()} risk</div>
  <div class="action">{result["recommended_action"]}</div>
  <div class="meta" style="margin-top:16px">Scored by model v{result["model_version"]}</div>
</div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='card'><div class='label'>Fill in the booking and score it. "
                "The result shows the probability of cancellation and what the front desk "
                "should do about it.</div></div>",
                unsafe_allow_html=True,
            )

with drift_tab:
    latest = DRIFT_DIR / "latest.json"
    page = DRIFT_DIR / "drift_report.html"
    if not latest.exists():
        st.markdown(
            "<div class='card'><div class='label'>No drift audit yet. Run the simulator and "
            "the monitoring flow:<br><code>python -m src.monitoring.simulate --month "
            "2017-05 --scenario crisis</code><br><code>python pipelines/monitoring_flow.py"
            "</code></div></div>",
            unsafe_allow_html=True,
        )
    else:
        # the report is generated by our own monitoring flow (trusted local file)
        st.iframe(page, height=1500)
