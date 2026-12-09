import json, joblib, pandas as pd, altair as alt, streamlit as st

st.set_page_config(page_title="Heart Risk Screener", page_icon="❤️", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2rem;max-width:1150px}
.hero{background:linear-gradient(120deg,#7f1d1d,#dc2626);color:#fff;padding:1.4rem 1.8rem;border-radius:16px;margin-bottom:1rem}
.hero h1{margin:0;font-size:1.9rem;color:#fff}.hero p{margin:.3rem 0 0;opacity:.9}
.card{border-radius:16px;padding:1.4rem;text-align:center;color:#fff}
.card .big{font-size:3.4rem;font-weight:800;line-height:1}.card .lbl{font-size:1.1rem;opacity:.95}
.note{font-size:.85rem;color:#6b7280}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load():
    return joblib.load("model.joblib"), json.load(open("metrics.json"))
pipe, M = load()
FEATS = M["features"]

st.markdown(f"""<div class="hero"><h1>❤️ 10-Year Heart Disease Risk Screener</h1>
<p>Logistic Regression trained on the Framingham Heart Study ({M['n']:,} patients). Educational demo, not a medical device.</p></div>""",
            unsafe_allow_html=True)

with st.sidebar:
    st.header("Patient details")
    sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
    age = st.slider("Age", 30, 70, 55)
    smoker = st.toggle("Current smoker", False)
    cigs = st.slider("Cigarettes per day", 0, 60, 0 if not smoker else 10, disabled=not smoker)
    sys_bp = st.slider("Systolic BP (mmHg)", 85, 220, 130)
    dia_bp = st.slider("Diastolic BP (mmHg)", 50, 130, 82)
    chol = st.slider("Total cholesterol (mg/dL)", 110, 450, 235)
    glu = st.slider("Glucose (mg/dL)", 45, 300, 80)
    bmi = st.slider("BMI", 15.0, 50.0, 25.5, 0.1)
    hr = st.slider("Heart rate (bpm)", 45, 130, 75)
    c1, c2 = st.columns(2)
    bpm = c1.checkbox("BP medication"); hyp = c1.checkbox("Hypertension")
    dia = c2.checkbox("Diabetes"); stk = c2.checkbox("Prior stroke")

row = pd.DataFrame([{"male": int(sex == "Male"), "age": age, "education": M["medians"]["education"],
    "currentSmoker": int(smoker), "cigsPerDay": cigs if smoker else 0, "BPMeds": int(bpm),
    "prevalentStroke": int(stk), "prevalentHyp": int(hyp), "diabetes": int(dia), "totChol": chol,
    "sysBP": sys_bp, "diaBP": dia_bp, "BMI": bmi, "heartRate": hr, "glucose": glu}])[FEATS]

risk = float(pipe.predict_proba(row)[0, 1])
band, color = (("LOW", "#16a34a") if risk < 0.10 else ("MODERATE", "#d97706") if risk < 0.20 else ("HIGH", "#dc2626"))
mult = risk / M["base_rate"]

left, right = st.columns([1, 1.5], gap="large")
with left:
    st.markdown(f"""<div class="card" style="background:{color}"><div class="lbl">Estimated 10-year CHD risk</div>
    <div class="big">{risk:.1%}</div><div class="lbl">{band} RISK</div></div>""", unsafe_allow_html=True)
    st.write("")
    st.metric("vs. average patient", f"{mult:.1f}x", f"average risk is {M['base_rate']:.1%}", delta_color="off")
    st.markdown("<p class='note'>Bands (&lt;10% / 10-20% / &gt;20%) are illustrative, not clinical guidelines.</p>", unsafe_allow_html=True)

with right:
    st.subheader("Why this score?")
    scaled = pipe[:-1].transform(row)[0]
    contrib = pd.DataFrame({"factor": FEATS, "impact": scaled * pipe[-1].coef_[0]})
    contrib = contrib.reindex(contrib.impact.abs().sort_values(ascending=False).index).head(7)
    contrib["direction"] = contrib.impact.map(lambda v: "Raises risk" if v > 0 else "Lowers risk")
    chart = alt.Chart(contrib).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("impact:Q", title="Push on risk (log-odds)"), y=alt.Y("factor:N", sort=None, title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=["#dc2626", "#16a34a"]),
                        legend=alt.Legend(orient="bottom", title=None))).properties(height=300)
    st.altair_chart(chart, width="stretch")
    st.caption("Each bar = this patient's value (vs. average) x the model's learned weight.")

t1, t2 = st.tabs(["Model performance", "Limitations"])
with t1:
    a, b, c, d = st.columns(4)
    a.metric("CV ROC-AUC", f"{M['cv_auc_mean']}", f"± {M['cv_auc_std']} (5x5 folds)", delta_color="off")
    b.metric("Test ROC-AUC", M["test_auc"])
    c.metric("Recall at ≥20% risk", f"{M['high_recall']:.0%}")
    d.metric("Precision at ≥20% risk", f"{M['high_precision']:.0%}")
    st.caption("An always-'no disease' model scores ~85% accuracy but catches 0% of cases, so accuracy is not used here.")
with t2:
    st.markdown(f"""- Only {M['n_pos']} positive cases in {M['n']:,} patients, so estimates are uncertain.
- Old, single-town cohort; may not transfer to other populations (e.g. India).
- Missing family history, exercise and diet; model signal plateaus at ROC-AUC ≈ 0.73.
- Screening illustration only. Not for diagnosis.""")
