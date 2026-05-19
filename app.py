
import io
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

st.set_page_config(
    page_title="RFID AEI Live Monitoring System",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).resolve().parent
SAMPLE_FILE = DATA_DIR / "sample_rfid_log.csv"

# ---------------------------
# Demo login credentials
# ---------------------------
USERS = {
    "admin": "admin123",
    "examiner": "demo123",
    "student": "rfid2025",
}

# ---------------------------
# UI Styling
# ---------------------------
def inject_css():
    st.markdown("""
    <style>
    .stApp { background: linear-gradient(180deg, #f6f8fc 0%, #eef3fb 100%); }
    .block-container { padding-top: 1rem; padding-bottom: 1rem; max-width: 1450px; }
    .hero {
        padding: 1.25rem 1.4rem;
        border-radius: 22px;
        background: linear-gradient(135deg, #132238 0%, #21466f 55%, #2e6db3 100%);
        color: white;
        box-shadow: 0 10px 30px rgba(19,34,56,0.18);
        margin-bottom: 1rem;
    }
    .metric-card {
        background: white; border-radius: 18px; padding: 1rem 1.1rem;
        box-shadow: 0 6px 20px rgba(31,53,89,0.08);
        border: 1px solid rgba(33,70,111,0.06);
    }
    .metric-label { color: #61708a; font-size: 0.92rem; margin-bottom: 0.25rem; }
    .metric-value { font-size: 2rem; font-weight: 700; color: #132238; line-height: 1.1; }
    .section-card {
        background: white; border-radius: 20px; padding: 1rem 1rem 0.6rem 1rem;
        box-shadow: 0 6px 22px rgba(31,53,89,0.08);
        border: 1px solid rgba(33,70,111,0.06); margin-bottom: 1rem;
    }
    .small-note { color: #66758f; font-size: 0.92rem; }
    .login-wrap {
        max-width: 480px; margin: 4rem auto; background: white; padding: 1.6rem;
        border-radius: 20px; box-shadow: 0 8px 24px rgba(31,53,89,0.10);
    }
    .status-ok { color: #147a3f; font-weight: 600; }
    .status-warn { color: #9a6200; font-weight: 600; }
    .status-critical { color: #b42318; font-weight: 600; }
    div[data-testid="stSidebarContent"] {
        background: linear-gradient(180deg, #ffffff 0%, #f6f8fc 100%);
    }
    </style>
    """, unsafe_allow_html=True)

# ---------------------------
# Data helpers
# ---------------------------
def generate_sample_if_missing():
    if SAMPLE_FILE.exists():
        return
    start = pd.Timestamp("2025-03-26 08:00:00")
    tags = [f"TAG-{i:03d}" for i in range(1, 13)]
    rows = []
    rng = np.random.default_rng(42)
    for idx in range(240):
        ts = start + pd.Timedelta(seconds=30 * idx)
        for tag in tags:
            rr = rng.uniform(18, 24)
            dt = rng.uniform(0.8, 1.2)
            rssi = rng.uniform(-58, -44)
            phase = rng.uniform(0.1, 2.8)
            condition = "normal"
            if tag in {"TAG-003", "TAG-007"} and 70 <= idx <= 120:
                rr *= rng.uniform(0.35, 0.65)
                dt *= rng.uniform(1.6, 2.4)
                rssi -= rng.uniform(4, 10)
                condition = "orientation_shift"
            if tag == "TAG-010" and 140 <= idx <= 210:
                rr *= rng.uniform(0.2, 0.55)
                dt *= rng.uniform(1.8, 3.0)
                rssi -= rng.uniform(6, 12)
                condition = "interference"
            rows.append({
                "timestamp": ts,
                "tag_id": tag,
                "read_rate": round(float(rr), 3),
                "delta_t": round(float(dt), 3),
                "rssi": round(float(rssi), 3),
                "phase": round(float(phase), 3),
                "condition": condition,
            })
    pd.DataFrame(rows).to_csv(SAMPLE_FILE, index=False)

@st.cache_data(show_spinner=False)
def load_csv(file_bytes, file_name):
    if file_bytes is None:
        return pd.read_csv(SAMPLE_FILE)
    return pd.read_csv(io.BytesIO(file_bytes))

def compute_aei(
    df: pd.DataFrame,
    rsdc_weight: float,
    cfcc_weight: float,
    ewma_alpha: float,
    warning_threshold: float,
    critical_threshold: float,
    window_size: int,
):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["tag_id", "timestamp"]).reset_index(drop=True)

    groups = []
    for _, g in df.groupby("tag_id", sort=True):
        g = g.sort_values("timestamp").copy().reset_index(drop=True)
        hist_rr, hist_dt = [], []
        prev_aei = None
        rsdc_vals, cfcc_vals, aei_vals, state_vals, risk_vals = [], [], [], [], []

        for _, row in g.iterrows():
            rr = float(row["read_rate"])
            dt = float(row["delta_t"])
            rr_window = hist_rr[-window_size:] if hist_rr else [rr]
            dt_window = hist_dt[-window_size:] if hist_dt else [dt]
            mean_rr = float(np.mean(rr_window))
            mean_dt = float(np.mean(dt_window))

            rsdc = abs(rr - mean_rr) / max(mean_rr, 1e-6)
            cfcc = abs(dt - mean_dt) / max(mean_dt, 1e-6)
            raw_aei = rsdc_weight * rsdc + cfcc_weight * cfcc
            aei = raw_aei if prev_aei is None else ewma_alpha * raw_aei + (1 - ewma_alpha) * prev_aei
            prev_aei = aei

            if aei < warning_threshold:
                state = "Healthy"
                risk = "Low"
            elif aei < critical_threshold:
                state = "Warning"
                risk = "Medium"
            else:
                state = "Critical"
                risk = "High"

            rsdc_vals.append(round(rsdc, 4))
            cfcc_vals.append(round(cfcc, 4))
            aei_vals.append(round(aei, 4))
            state_vals.append(state)
            risk_vals.append(risk)

            hist_rr.append(rr)
            hist_dt.append(dt)

        g["rsdc"] = rsdc_vals
        g["cfcc"] = cfcc_vals
        g["aei"] = aei_vals
        g["state"] = state_vals
        g["risk_level"] = risk_vals
        groups.append(g)

    return pd.concat(groups, ignore_index=True)

def metric_card(label: str, value: str):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)

def state_style(val):
    if val == "Healthy":
        return "background-color: #eaf7ee; color: #147a3f; font-weight: 600;"
    if val == "Warning":
        return "background-color: #fff4df; color: #9a6200; font-weight: 600;"
    if val == "Critical":
        return "background-color: #ffe8e8; color: #b42318; font-weight: 600;"
    return ""

def build_pdf_report(latest_df: pd.DataFrame, alerts_df: pd.DataFrame, report_meta: dict):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = []
    title = Paragraph("RFID AEI Monitoring Report", styles["Title"])
    story.extend([title, Spacer(1, 12)])
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]))
    story.append(Paragraph(f"User: {report_meta.get('user','N/A')}", styles["Normal"]))
    story.append(Paragraph(f"Dataset: {report_meta.get('dataset','N/A')}", styles["Normal"]))
    story.append(Paragraph(f"Warning threshold: {report_meta.get('warning_threshold')}", styles["Normal"]))
    story.append(Paragraph(f"Critical threshold: {report_meta.get('critical_threshold')}", styles["Normal"]))
    story.append(Spacer(1, 14))

    summary_data = [
        ["Metric", "Value"],
        ["Active Tags", str(latest_df["tag_id"].nunique())],
        ["Healthy", str((latest_df["state"] == "Healthy").sum())],
        ["Warning", str((latest_df["state"] == "Warning").sum())],
        ["Critical", str((latest_df["state"] == "Critical").sum())],
        ["Critical Alerts", str(len(alerts_df))],
    ]
    t1 = Table(summary_data, colWidths=[180, 180])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#21466f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
    ]))
    story.append(Paragraph("Executive Summary", styles["Heading2"]))
    story.append(t1)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Top Risk Tags", styles["Heading2"]))
    risk_table = [["Tag ID", "AEI", "RSDC", "CFCC", "State"]]
    for _, r in latest_df.head(10).iterrows():
        risk_table.append([str(r["tag_id"]), f'{r["aei"]:.4f}', f'{r["rsdc"]:.4f}', f'{r["cfcc"]:.4f}', str(r["state"])])
    t2 = Table(risk_table, colWidths=[80, 70, 70, 70, 90])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2e6db3")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(t2)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Critical Alert Sample", styles["Heading2"]))
    alert_table = [["Timestamp", "Tag ID", "AEI", "Condition"]]
    for _, r in alerts_df.tail(12).iterrows():
        alert_table.append([
            str(r["timestamp"])[:19],
            str(r["tag_id"]),
            f'{r["aei"]:.4f}',
            str(r.get("condition", "unknown"))
        ])
    if len(alert_table) == 1:
        alert_table.append(["-", "-", "-", "No critical alerts"])
    t3 = Table(alert_table, colWidths=[150, 70, 60, 170])
    t3.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#b42318")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    story.append(t3)

    doc.build(story)
    buf.seek(0)
    return buf

def export_zip_bundle(results_df, latest_df, alerts_df):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("aei_results.csv", results_df.to_csv(index=False))
        zf.writestr("latest_status.csv", latest_df.to_csv(index=False))
        zf.writestr("critical_alerts.csv", alerts_df.to_csv(index=False))
    buf.seek(0)
    return buf

# ---------------------------
# Authentication
# ---------------------------
def login_screen():
    st.markdown('<div class="login-wrap">', unsafe_allow_html=True)
    st.markdown("## 🔐 RFID AEI Login")
    st.caption("Use one of the demo accounts to access the live dashboard.")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Login", use_container_width=True)
    st.info("Demo accounts: admin / admin123, examiner / demo123, student / rfid2025")
    if submit:
        if username in USERS and USERS[username] == password:
            st.session_state["logged_in"] = True
            st.session_state["username"] = username
            st.rerun()
        st.error("Invalid username or password.")
    st.markdown('</div>', unsafe_allow_html=True)

def logout():
    st.session_state["logged_in"] = False
    st.session_state["username"] = None
    st.rerun()

# ---------------------------
# App start
# ---------------------------
inject_css()
generate_sample_if_missing()

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
if "username" not in st.session_state:
    st.session_state["username"] = None

if not st.session_state["logged_in"]:
    login_screen()
    st.stop()

with st.sidebar:
    st.markdown("## 📡 RFID AEI Live System")
    st.caption(f"Signed in as: **{st.session_state['username']}**")
    if st.button("Logout", use_container_width=True):
        logout()
    st.markdown("---")

    source = st.radio("Data source", ["Sample dataset", "Upload CSV"])
    uploaded = st.file_uploader("Drag and drop or browse CSV", type=["csv"])

    st.markdown("---")
    st.subheader("Live update")
    live_mode = st.toggle("Enable auto refresh", value=True)
    refresh_seconds = st.slider("Refresh interval (seconds)", 2, 30, 5, 1)

    st.markdown("---")
    st.subheader("AEI Controls")
    rsdc_weight = st.slider("RSDC weight", 0.0, 1.0, 0.6, 0.05)
    cfcc_weight = round(1.0 - rsdc_weight, 2)
    st.caption(f"CFCC weight = {cfcc_weight}")
    ewma_alpha = st.slider("EWMA alpha", 0.05, 1.0, 0.35, 0.05)
    window_size = st.slider("Rolling window", 3, 30, 12, 1)
    warning_threshold = st.slider("Warning threshold", 0.05, 0.50, 0.18, 0.01)
    critical_threshold = st.slider("Critical threshold", 0.10, 1.00, 0.35, 0.01)

    st.markdown("---")
    st.caption("Required columns")
    st.code("timestamp, tag_id, read_rate, delta_t", language="text")

if live_mode and st_autorefresh is not None:
    st_autorefresh(interval=refresh_seconds * 1000, key="live_refresh")

file_bytes = uploaded.getvalue() if uploaded is not None else None
input_df = load_csv(file_bytes, uploaded.name if uploaded else "sample_rfid_log.csv")

required_cols = {"timestamp", "tag_id", "read_rate", "delta_t"}
missing_cols = required_cols - set(input_df.columns)
if missing_cols:
    st.error(f"Missing required columns: {', '.join(sorted(missing_cols))}")
    st.stop()

results_df = compute_aei(
    input_df,
    rsdc_weight=rsdc_weight,
    cfcc_weight=cfcc_weight,
    ewma_alpha=ewma_alpha,
    warning_threshold=warning_threshold,
    critical_threshold=critical_threshold,
    window_size=window_size,
)

# simulate live sliding window if live mode
if live_mode:
    max_time = pd.to_datetime(results_df["timestamp"]).max()
    min_time = pd.to_datetime(results_df["timestamp"]).min()
    total_seconds = max((max_time - min_time).total_seconds(), 1)
    current_epoch = time.time()
    offset = int(current_epoch / refresh_seconds) % max(1, int(total_seconds // 30) + 1)
    cutoff = min_time + pd.Timedelta(seconds=offset * 30)
    live_df = results_df[pd.to_datetime(results_df["timestamp"]) <= cutoff].copy()
    if live_df.empty:
        live_df = results_df.head(12).copy()
else:
    live_df = results_df.copy()

latest_df = live_df.groupby("tag_id").tail(1).sort_values(["aei", "tag_id"], ascending=[False, True]).copy()
alerts_df = live_df[live_df["state"] == "Critical"].copy()

st.markdown(f"""
<div class="hero">
    <h1>RFID AEI Live Monitoring Dashboard</h1>
    <p>Advanced dashboard for anomaly scoring, real-time-style monitoring, drag-and-drop upload, secured access, and PDF reporting using <b>RSDC + CFCC → AEI</b>.</p>
</div>
""", unsafe_allow_html=True)

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    metric_card("Active Tags", str(latest_df["tag_id"].nunique()))
with m2:
    metric_card("Healthy", str((latest_df["state"] == "Healthy").sum()))
with m3:
    metric_card("Warning", str((latest_df["state"] == "Warning").sum()))
with m4:
    metric_card("Critical", str((latest_df["state"] == "Critical").sum()))
with m5:
    metric_card("Alerts", str(len(alerts_df)))

tabs = st.tabs(["Overview", "Advanced Charts", "Live Alerts", "Export & Reports", "Raw Data"])

with tabs[0]:
    left, right = st.columns([1.45, 1])
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Latest Tag Status")
        state_filter = st.multiselect("Filter states", ["Healthy", "Warning", "Critical"], default=["Healthy", "Warning", "Critical"])
        filtered_latest = latest_df[latest_df["state"].isin(state_filter)].copy()
        st.dataframe(filtered_latest.style.map(state_style, subset=["state"]), use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("State Distribution")
        pie_df = pd.DataFrame({
            "State": ["Healthy", "Warning", "Critical"],
            "Count": [
                (latest_df["state"] == "Healthy").sum(),
                (latest_df["state"] == "Warning").sum(),
                (latest_df["state"] == "Critical").sum(),
            ],
        })
        fig_pie = px.pie(
            pie_df, names="State", values="Count", hole=0.58, color="State",
            color_discrete_map={"Healthy": "#1f9d55", "Warning": "#d97706", "Critical": "#dc2626"}
        )
        fig_pie.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)
        st.caption("Live mode shows a growing time window based on the selected refresh interval.")
        st.markdown('</div>', unsafe_allow_html=True)

with tabs[1]:
    t1, t2 = st.columns([1.7, 1])
    with t1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("AEI Trend Monitoring")
        tag_options = list(live_df["tag_id"].drop_duplicates())
        default_tags = tag_options[:min(4, len(tag_options))]
        selected_tags = st.multiselect("Select tags", tag_options, default=default_tags)
        if selected_tags:
            trend_df = live_df[live_df["tag_id"].isin(selected_tags)].copy()
            fig_line = px.line(
                trend_df, x="timestamp", y="aei", color="tag_id",
                hover_data=["rsdc", "cfcc", "condition", "state"]
            )
            fig_line.add_hline(y=warning_threshold, line_dash="dash", line_color="#d97706")
            fig_line.add_hline(y=critical_threshold, line_dash="dash", line_color="#dc2626")
            fig_line.update_layout(height=430, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Select at least one tag.")
        st.markdown('</div>', unsafe_allow_html=True)

    with t2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Top Risk Tags")
        risk_view = latest_df[["tag_id", "aei", "rsdc", "cfcc", "state", "risk_level"]].head(10).copy()
        st.dataframe(risk_view.style.map(state_style, subset=["state"]), use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

    b1, b2 = st.columns(2)
    with b1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("AEI Heatmap")
        heat_df = live_df.copy()
        heat_df["time_bin"] = pd.to_datetime(heat_df["timestamp"]).dt.strftime("%H:%M")
        heat_pivot = heat_df.pivot_table(index="tag_id", columns="time_bin", values="aei", aggfunc="mean")
        fig_heat = px.imshow(heat_pivot, aspect="auto", color_continuous_scale="YlOrRd", labels=dict(color="AEI"))
        fig_heat.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_heat, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with b2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Multi-Signal Snapshot")
        signal_choice = st.selectbox("Select tag", list(latest_df["tag_id"]))
        sg = live_df[live_df["tag_id"] == signal_choice].copy()
        fig_signal = go.Figure()
        fig_signal.add_trace(go.Scatter(x=sg["timestamp"], y=sg["read_rate"], name="Read rate", mode="lines"))
        fig_signal.add_trace(go.Scatter(x=sg["timestamp"], y=sg["delta_t"], name="Delta t", mode="lines", yaxis="y2"))
        if "rssi" in sg.columns:
            fig_signal.add_trace(go.Scatter(x=sg["timestamp"], y=sg["rssi"], name="RSSI", mode="lines", yaxis="y3"))
        fig_signal.update_layout(
            height=360,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(title="Read rate"),
            yaxis2=dict(title="Delta t", overlaying="y", side="right"),
            yaxis3=dict(title="RSSI", anchor="free", overlaying="y", side="left", position=0.05),
            legend=dict(orientation="h"),
        )
        st.plotly_chart(fig_signal, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("AEI vs RSDC vs CFCC Scatter")
    scatter_fig = px.scatter(
        latest_df,
        x="rsdc",
        y="cfcc",
        size="aei",
        color="state",
        hover_name="tag_id",
        color_discrete_map={"Healthy": "#1f9d55", "Warning": "#d97706", "Critical": "#dc2626"},
    )
    scatter_fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(scatter_fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with tabs[2]:
    a1, a2 = st.columns([1.5, 1])
    with a1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Critical Alert Events")
        if alerts_df.empty:
            st.success("No critical alerts detected for the current live window.")
        else:
            show_cols = ["timestamp", "tag_id", "aei", "rsdc", "cfcc", "condition", "state"]
            st.dataframe(alerts_df[show_cols].tail(300).style.map(state_style, subset=["state"]),
                         use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with a2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Alert Summary")
        if alerts_df.empty:
            st.info("No critical events.")
        else:
            alert_counts = alerts_df.groupby("tag_id").size().reset_index(name="count").sort_values("count", ascending=False)
            fig_bar = px.bar(alert_counts.head(10), x="tag_id", y="count", text="count",
                             color="count", color_continuous_scale="OrRd")
            fig_bar.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

with tabs[3]:
    e1, e2 = st.columns([1.2, 1])
    with e1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Download Data")
        st.download_button(
            "Download processed CSV",
            data=live_df.to_csv(index=False),
            file_name="aei_live_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            "Download ZIP bundle",
            data=export_zip_bundle(live_df, latest_df, alerts_df),
            file_name="rfid_aei_live_bundle.zip",
            mime="application/zip",
            use_container_width=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with e2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("PDF Report Export")
        dataset_name = uploaded.name if uploaded is not None else "sample_rfid_log.csv"
        pdf_buf = build_pdf_report(
            latest_df,
            alerts_df,
            {
                "user": st.session_state["username"],
                "dataset": dataset_name,
                "warning_threshold": warning_threshold,
                "critical_threshold": critical_threshold,
            },
        )
        st.download_button(
            "Download PDF report",
            data=pdf_buf,
            file_name="rfid_aei_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        st.caption("The PDF includes summary metrics, top risk tags, and a critical alert sample.")
        st.markdown('</div>', unsafe_allow_html=True)

with tabs[4]:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Raw Data Preview")
    st.dataframe(input_df.head(200), use_container_width=True, hide_index=True)
    st.markdown('<p class="small-note">Drag-and-drop upload is supported through the Streamlit file uploader in the sidebar.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.caption("Features enabled: live auto-refresh, advanced Plotly charts, drag-and-drop upload, demo login system, and PDF report export.")
