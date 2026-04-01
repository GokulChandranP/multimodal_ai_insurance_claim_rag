import streamlit as st
import tempfile

from pdf_processor import extract_text
from image_pipeline import get_image_caption
from vector_store import create_vector_store
from rag_pipeline import build_qa
from report_generator import generate_report

st.set_page_config(page_title="AI Insurance Claim Analyzer", layout="wide")

st.title("🚗 AI Insurance Claim Report Generator")

pdf = st.file_uploader("Upload Claim PDF", type=["pdf"])
image = st.file_uploader("Upload Damage Image", type=["jpg", "png", "jpeg"])

if pdf and image:
    if st.button("Generate Report"):

        with st.spinner("Processing..."):

            # Save temp files
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
                tmp_pdf.write(pdf.getvalue())
                pdf_path = tmp_pdf.name

            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_img:
                tmp_img.write(image.getvalue())
                image_path = tmp_img.name

            # Process PDF + Image
            pdf_text = extract_text(pdf_path)
            image_text = get_image_caption(image_path)

            combined_text = pdf_text + "\nImage Description: " + image_text

            # RAG Pipeline
            vector_db = create_vector_store([combined_text])
            qa = build_qa(vector_db)

            report = generate_report(qa, combined_text)

        st.success("✅ Report Generated")

        st.subheader("🖼 Image Caption")
        st.write(image_text)

        st.subheader("📄 AI Generated Report")
        st.write(report)