import streamlit as st
import numpy as np
import joblib

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Student Placement Predictor",
    page_icon="🎓",
    layout="centered"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main {
    padding-top: 2rem;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #777;
    margin-bottom: 35px;
}

.card {
    padding: 25px;
    border-radius: 15px;
    background: #f8f9fa;
    border: 1px solid #e5e7eb;
    margin-bottom: 20px;
}

.result-success {
    padding: 25px;
    border-radius: 15px;
    background: #dff7e7;
    border: 1px solid #9be0b3;
    text-align: center;
}

.result-fail {
    padding: 25px;
    border-radius: 15px;
    background: #ffe3e3;
    border: 1px solid #ffaaaa;
    text-align: center;
}

.result-title {
    font-size: 28px;
    font-weight: 700;
}

.probability {
    font-size: 40px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #888;
    margin-top: 40px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="title">🎓 Student Placement Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict placement chances using CGPA and IQ</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.markdown("### 👨‍🎓 Student Information")

col1, col2 = st.columns(2)

with col1:
    cgpa = st.number_input(
        "📚 CGPA",
        min_value=0.0,
        max_value=10.0,
        value=7.0,
        step=0.1
    )

with col2:
    iq = st.number_input(
    "🧠 IQ",
    min_value=70,
    max_value=150,
    value=100,
    step=1
)

st.write("")

# --------------------------------------------------
# PREDICT BUTTON
# --------------------------------------------------

if st.button("🔮 Predict Placement", use_container_width=True):

    # Create input
    new_student = np.array([[cgpa, iq]])

    # Scale
    new_student_scaled = scaler.transform(new_student)

    # Prediction
    prediction = model.predict(new_student_scaled)

    # Probability
    probabilities = model.predict_proba(new_student_scaled)

    placement_probability = probabilities[0][1] * 100

    st.divider()

    # --------------------------------------------------
    # RESULT
    # --------------------------------------------------

    if prediction[0] == 1:

        st.markdown(
            f"""
            <div class="result-success">
                <div class="result-title">
                    🎉 Student is likely to get placed!
                </div>
                <br>
                <div>Placement Probability</div>
                <div class="probability">
                    {placement_probability:.1f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"""
            <div class="result-fail">
                <div class="result-title">
                    ❌ Student is unlikely to get placed
                </div>
                <br>
                <div>Placement Probability</div>
                <div class="probability">
                    {placement_probability:.1f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------
    # STUDENT SUMMARY
    # --------------------------------------------------

    st.markdown("### 📊 Student Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("CGPA", f"{cgpa:.2f}")

    with col2:
        st.metric("IQ", f"{iq}")

    with col3:
        st.metric(
            "Prediction",
            "Placed" if prediction[0] == 1 else "Not Placed"
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        Built with Python • Scikit-learn • Logistic Regression • Streamlit
    </div>
    """,
    unsafe_allow_html=True
)