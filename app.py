import streamlit as st
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "notebooks"))

from pred_testing import full_email_analysis

st.set_page_config(
    page_title="Explainable Email Spam Detector",
    page_icon="",
    layout="centered"
)

st.title("Explainable Email Spam Detection System")
st.markdown(
    "Detects spam emails with **confidence, explanation, risk level, and spam type**."
)

email_text = st.text_area(
    "Paste email content below:",
    height=180,
    placeholder="Enter the email text here..."
)

if st.button("Analyze Email"):

    if email_text.strip() == "":
        st.warning("Please enter an email to analyze.")
    else:
        result = full_email_analysis(email_text)

        st.subheader("Analysis Result")

        # Prediction Badge
        if result["Prediction"] == "Spam":
            st.error(f"Spam Detected")
        else:
            st.success("Legitimate Email")

        st.write("Details")

        st.write(f"**Confidence:** {result['Confidence (%)']}%")
        st.write(f"**Spam Type:** {result['Spam Type']}")
        st.write(f"**Risk Level:** {result['Risk Level']}")

        st.write("Explanation")
        for reason in result["Reason"]:
            st.write(f"- {reason}")

        if "Highlighted Text" in result:
            st.write("Highlighted Email Content")
            st.code(result["Highlighted Text"])
