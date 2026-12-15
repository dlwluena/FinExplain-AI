import json
import os

import altair as alt
import httpx
import pandas as pd
import streamlit as st

from finexplain.labels import CHECKING, SAVINGS

st.set_page_config(page_title="FinExplain AI", page_icon="📊", layout="wide")
API = os.getenv("API_URL", "http://127.0.0.1:8000")
names = {
    "months": "Duration",
    "amount": "Credit amount",
    "credits": "Existing credits",
    "checking": "Checking account",
    "savings": "Savings",
}
teal = "#087769"
orange = "#C65D2E"
st.html("""<style>
.block-container{padding-top:2rem;max-width:1360px}
[data-testid="stMetric"]{background:white;border:1px solid #DBE3EA;border-radius:14px;padding:14px 18px}
[data-testid="stMetricValue"]{font-weight:650}
[data-testid="stVerticalBlockBorderWrapper"]{background:white}
h1,h2,h3{letter-spacing:-.035em}
</style>""")


def request(route, payload=None):
    try:
        with httpx.Client(base_url=API, timeout=120) as client:
            result = (
                client.get(route)
                if payload is None
                else client.post(route, json=payload)
            )
            return result.raise_for_status().json()
    except httpx.HTTPError:
        st.error("Could not reach the local API. Check the server logs.")
        st.stop()


report = request("/report")
st.caption(f"FINEXPLAIN AI     /     CREDIT ANALYTICS     •     v{report['version']}")
st.title("Credit risk lab")
st.caption(
    "Historical German Credit data  ·  Educational use only  ·  No lending decisions"
)
lab, data, models, guide = st.tabs(
    ["Scenario explorer", "Data profile", "Model audit", "Ask the guide"]
)
with lab:
    left, right = st.columns([1, 2], gap="large")
    with left, st.container(border=True):
        st.subheader("Loan details")
        amount = st.number_input("Credit amount (DM)", 250, 18424, 3500)
        months = st.slider("Duration (months)", 4, 72, 24)
        credits = st.slider("Existing credits at this bank", 1, 4, 1)
        checking = st.selectbox(
            "Checking account", list(CHECKING), index=1, format_func=CHECKING.get
        )
        savings = st.selectbox("Savings", list(SAVINGS), format_func=SAVINGS.get)
        case = dict(
            amount=amount,
            months=months,
            credits=credits,
            checking=checking,
            savings=savings,
        )
        result = request("/explain", case)
        if st.button("Pin for comparison", type="primary", width="stretch"):
            st.session_state.pin = (case, result["score"])
    with right:
        a, b, c = st.columns(3)
        a.metric("Class 2 estimate", f"{result['score']:.1%}")
        b.metric("Test ROC AUC", f"{report['holdout']['roc_auc']:.3f}")
        c.metric("Test Brier", f"{report['holdout']['brier']:.3f}")
        st.markdown("**Class 1** · Good credit　 **Class 2** · Bad credit")
        st.caption(
            f"The model estimates a {result['score']:.1%} chance of the historical Class 2 label. This is not a verified probability of default."
        )
        if "pin" in st.session_state:
            saved, score = st.session_state.pin
            changes = [
                f"{names[k]} {saved[k]} → {v}" for k, v in case.items() if saved[k] != v
            ]
            st.info(
                f"Pinned {score:.1%}   ·   Change {(result['score'] - score) * 100:+.2f} percentage points   ·   "
                + (" / ".join(changes) or "Edit a field to compare.")
            )
        st.subheader("What shaped this score?")
        st.caption(
            "SHAP waterfall   /   Log-odds     ·     Orange raises the estimate, green lowers it."
        )
        rows = []
        pos = result["baseline"]

        def step(label, start, end, color):
            rows.append(
                {
                    "Factor": label,
                    "Start": start,
                    "End": end,
                    "Effect": end - start,
                    "Color": color,
                }
            )

        step("Baseline", 0, pos, "#526782")
        for key, val in sorted(
            result["contributions"].items(), key=lambda kv: -abs(kv[1])
        ):
            step(names[key], pos, pos + val, orange if val > 0 else teal)
            pos += val
        step("Final log-odds", 0, pos, "#14283F")
        chart = alt.Chart(pd.DataFrame(rows)).encode(
            y=alt.Y("Factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=160))
        )
        bars = chart.mark_bar(size=22, cornerRadius=3).encode(
            x=alt.X("Start:Q", title=None),
            x2="End:Q",
            color=alt.Color("Color:N", scale=None),
            tooltip=["Factor", alt.Tooltip("Effect:Q", format="+.3f")],
        )
        labels = (
            chart.mark_text(align="left", dx=6, fontSize=12)
            .encode(x="maxpos:Q", text=alt.Text("Effect:Q", format="+.3f"))
            .transform_calculate(maxpos="max(datum.Start,datum.End)")
        )
        st.altair_chart(
            (bars + labels).properties(height=275, padding={"right": 50}),
            theme=None,
            width="stretch",
        )
        st.caption(
            "SHAP describes model associations. Changing a feature does not establish cause and effect."
        )
with data:
    st.markdown(
        "**Class 1** · Good credit (700 records)　 **Class 2** · Bad credit (300 records)"
    )
    st.caption(
        "Class 2 share is the fraction of records labelled bad credit in each group."
    )
    e = report["eda"]
    a, b, c, d = st.columns(4)
    a.metric("Records", f"{e['records']:,}")
    b.metric("Class 2 share", f"{e['bad'] / e['records']:.1%}")
    c.metric("Median amount", f"{e['median_amount']:,.0f} DM")
    d.metric("Missing cells", e["missing"])
    key = st.selectbox("Group records by", list(names), format_func=names.get)
    frame = pd.DataFrame([r for r in e["groups"] if r["feature"] == key]).drop(
        columns="feature"
    )
    frame["group"] = frame["group"].replace({**CHECKING, **SAVINGS})
    for col, field, title, fmt in zip(
        st.columns(2), ["count", "rate"], ["Records", "Class 2 share"], ["d", ".0%"]
    ):
        with col:
            st.subheader(title)
            st.altair_chart(
                alt.Chart(frame)
                .mark_bar(color=teal, cornerRadiusEnd=5)
                .encode(
                    x=alt.X(
                        "group:N", sort=None, title=None, axis=alt.Axis(labelAngle=-20)
                    ),
                    y=alt.Y(field + ":Q", title=None, axis=alt.Axis(format=fmt)),
                    tooltip=["group", "count", alt.Tooltip("rate:Q", format=".1%")],
                ),
                width="stretch",
            )
    st.caption(
        "Amount and duration use quartile intervals. Missing cells exclude coded unknowns such as A65. All 1,000 rows are included here."
    )
with models:
    st.subheader("Model comparison")
    st.caption(
        "Five stratified folds on 800 training rows. Higher AUC and lower Brier are better. The scenario model stays fixed for interpretation."
    )
    st.dataframe(
        pd.DataFrame(report["comparison"]).rename(
            columns={"model": "Model", "auc": "ROC AUC", "brier": "Brier"}
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Global feature importance")
    imp = pd.DataFrame(
        [
            {"Feature": names[k], "Mean absolute SHAP": v}
            for k, v in report["importance"].items()
        ]
    )
    st.altair_chart(
        alt.Chart(imp)
        .mark_bar(color=teal, cornerRadiusEnd=4)
        .encode(
            y=alt.Y("Feature:N", sort="-x", title=None),
            x="Mean absolute SHAP:Q",
            tooltip=list(imp.columns),
        )
        .properties(height=165),
        width="stretch",
    )
    st.caption(
        "Logistic regression · 200 held-out rows · mean absolute grouped contribution in log-odds"
    )
    st.subheader("Age group diagnostics")
    st.caption(
        "Observed is the Class 2 share. Mean score is the average model estimate for that group."
    )
    st.dataframe(report["audit"], hide_index=True, width="stretch")
    st.caption(
        "Age is used only for this audit. Small samples and group differences limit interpretation. These statistics cannot establish fairness."
    )
    st.code("Model ID   " + report["model_id"])
    st.download_button(
        "Download audit report",
        data=json.dumps(report, indent=2),
        file_name="report.json",
    )
with guide:
    st.subheader("Ask about your scenario")
    st.caption(
        "Local Qwen uses retrieved notes and computed effects. Verify its answer against the sources below."
    )
    question = st.text_input(
        "Question",
        "Which feature has the largest absolute SHAP contribution in this scenario?",
        max_chars=400,
    )
    if st.button("Ask locally", type="primary", disabled=len(question.strip()) < 3):
        with st.spinner("Retrieving evidence…"):
            reply = request("/ask", {"question": question, "case": case})
        for title, note in reply["sources"].items():
            if title.startswith("Scenario"):
                st.info(note)
        st.markdown(
            "**Generated answer**" if reply["generated"] else "**Retrieval status**"
        )
        st.text(reply["answer"])
        for title, note in reply["sources"].items():
            if not title.startswith("Scenario"):
                with st.container(border=True):
                    st.markdown(
                        f"[{title}]({reply['links'][title]})"
                        if title in reply["links"]
                        else f"**{title}**"
                    )
                    st.write(note)
