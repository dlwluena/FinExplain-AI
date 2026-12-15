import httpx
import streamlit as st

from finexplain.labels import CHECKING, SAVINGS

st.set_page_config(page_title="FinExplain AI", page_icon="📊", layout="wide")
API = "http://127.0.0.1:8000"


def request(route, payload=None):
    try:
        with httpx.Client(base_url=API, timeout=120) as client:
            result = client.get(route) if payload is None else client.post(route, json=payload)
            return result.raise_for_status().json()
    except httpx.HTTPError:
        st.error("Could not complete the request. Check the local FastAPI server.")
        st.stop()


st.caption("FINEXPLAIN AI   /   UCI GERMAN CREDIT")
st.title("Explore a credit score")
st.write("Change a historical scenario to see how each input shapes the model’s estimate.")
st.info("Educational use only. This score cannot determine credit eligibility.")
lab, notes = st.tabs(["Scenario explorer", "Ask the project guide"])
with lab:
    left, right = st.columns([2, 3], gap="large")
    with left, st.container(border=True):
        st.subheader("Loan scenario")
        amount = st.number_input("Credit amount (DM)", 250, 18424, 3500)
        months = st.slider("Duration (months)", 4, 72, 24)
        credits = st.slider("Existing credits at this bank", 1, 4, 1)
        checking = st.selectbox("Checking account", list(CHECKING), index=1,
                                format_func=CHECKING.get)
        savings = st.selectbox("Savings", list(SAVINGS), format_func=SAVINGS.get)
    with right:
        result = request("/explain", dict(amount=amount, months=months, credits=credits,
                                          checking=checking, savings=savings))
        metrics = request("/metrics")
        a, b, c = st.columns(3)
        a.metric("Class 2 estimate", f"{result['score']:.1%}")
        b.metric("Test ROC AUC", f"{metrics['roc_auc']:.3f}")
        c.metric("Test Brier", f"{metrics['brier']:.3f}")
        st.caption("Class 2 is the historical ‘bad credit’ label. Test metrics use 200 held-out records.")
        st.subheader("What moved the estimate?")
        effects = result["contributions"]
        limit = max(map(abs, effects.values())) or 1
        for key, value in sorted(effects.items(), key=lambda item: -abs(item[1])):
            label = {"months": "Duration", "credits": "Existing credits"}.get(key, key.title())
            color = "#c56236" if value > 0 else "#108478"
            width = abs(value) / limit * 49
            start = 50 if value > 0 else 50 - width
            st.markdown(f"**{label}**　{value:+.3f}")
            st.html(f'<div style="background:#8998a52b;border-radius:6px">'
                    f'<div style="margin-left:{start}%;width:{width}%;height:9px;'
                    f'border-radius:6px;background:{color}"></div></div>')
        st.caption(f"SHAP contributions in log-odds from a baseline of {result['baseline']:+.3f}. "
                   "Left lowers the estimate. Right raises it. Effects are not causal.")
with notes:
    st.subheader("Ask about the model or dataset")
    st.caption("MiniLM + FAISS retrieve project notes. Local Qwen answers may contain errors.")
    question = st.text_input("Question", "What does a positive SHAP value mean?", max_chars=400)
    if st.button("Ask locally", type="primary", disabled=len(question.strip()) < 3):
        with st.spinner("Reading local notes…"):
            reply = request("/ask", {"question": question})
        st.write(reply["answer"])
        for title, note in reply["sources"].items():
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.write(note)
