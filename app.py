"""Web demo. Run: streamlit run app.py"""
import streamlit as st

from readmission.model import LABELS, Predictor

st.set_page_config(page_title="Hospital readmission risk", page_icon="🏥")


@st.cache_resource
def get_predictor():
    return Predictor()


p = get_predictor()
st.title("Hospital readmission risk")
st.write("Estimates how likely a patient with diabetes is to return to hospital within 30 days of discharge.")
st.warning("Student project using US records from 1999 to 2008. Not for medical decisions. Don't enter real patient details.")

LIMITS = {"age_years": (5, 95), "time_in_hospital": (1, 14), "num_lab_procedures": (1, 130),
          "num_procedures": (0, 6), "num_medications": (1, 80), "number_outpatient": (0, 40),
          "number_emergency": (0, 60), "number_inpatient": (0, 20), "number_diagnoses": (1, 16)}

with st.form("patient"):
    patient, columns = {}, st.columns(3)
    for i, name in enumerate(["age_years", "number_inpatient", "number_emergency", "time_in_hospital",
                              "num_medications", "number_diagnoses", "num_lab_procedures",
                              "num_procedures", "number_outpatient"]):
        low, high = LIMITS[name]
        patient[name] = columns[i % 3].number_input(LABELS[name], low, high, int(p.typical[name]))
    for i, (name, options) in enumerate(p.options.items()):
        patient[name] = columns[i % 3].selectbox(LABELS[name], options, options.index(p.typical[name]))
    pressed = st.form_submit_button("Estimate risk", type="primary")

if pressed:
    result = p.predict(patient)
    left, right = st.columns(2)
    left.metric("Estimated risk", f"{result['risk']:.0%}", help="Chance of returning within 30 days.")
    right.metric("Average patient", f"{p.average:.0%}")
    if result["flag"]:
        st.error("Higher risk: in the top fifth, so this patient would get a follow-up call.")
    else:
        st.info("Not in the top fifth. This doesn't mean there is no risk.")
    if result["shifts"]:
        st.subheader("What moved this estimate")
        for name, value, shift in result["shifts"]:
            st.write(f"- **{name}: {value}** {'raised' if shift > 0 else 'lowered'} it by {abs(shift) * 100:.1f} points")
        st.caption("Each line compares this value with a typical patient's. These are patterns in the data, not causes.")
