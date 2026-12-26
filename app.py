import streamlit as st
import fitz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄")

st.title("🤖 AI Resume Analyzer")
st.write("Analyze your resume against a job description")

resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
job = st.text_area("Paste Job Description")

if st.button("Analyze Resume"):
    if resume and job.strip():
        doc = fitz.open(stream=resume.read(), filetype="pdf")
        text = ""

        for page in doc:
            text += page.get_text()

        if not text.strip():
            st.error("No readable text found in PDF.")
        else:
            vectorizer = TfidfVectorizer()
            vectors = vectorizer.fit_transform([text, job])

            score = cosine_similarity(
                vectors[0:1], vectors[1:2]
            )[0][0] * 100

            st.subheader("Analysis Results")
            st.metric("Resume Match Score", f"{score:.2f}%")
            st.write("### Extracted Resume Text")
            st.write(text)
    else:
        st.warning("Upload a resume and enter a job description.")
