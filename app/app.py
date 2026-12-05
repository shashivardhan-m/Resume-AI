"""
Streamlit UI for Resume Screening AI
"""
import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path
import tempfile

# Add src directory to path
src_path = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, src_path)

from src.main import ResumeScreeningSystem
from src.pdf_parser import PDFParser, ResumePDFProcessor

# Page configuration
st.set_page_config(
    page_title="Resume Screening AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    """Main Streamlit application."""
    
    # Header
    st.title("📄 Resume Screening AI")
    st.markdown("### Automatically rank resumes based on job requirements using NLP")
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs([" screening", " analytics", " about"])
    
    with tab1:
        screening_tab()
    
    with tab2:
        analytics_tab()
    
    with tab3:
        about_tab()

def screening_tab():
    """Main screening interface."""
    
    st.header("Job Description & Resumes")
    
    # Job description input
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Job Description")
        job_desc_option = st.radio(
            "How to provide job description?",
            ["Paste text", "Upload file"],
            horizontal=True
        )
        
        if job_desc_option == "Paste text":
            job_description = st.text_area(
                "Enter job description:",
                height=200,
                placeholder="Paste the job description here..."
            )
        else:
            job_desc_file = st.file_uploader(
                "Upload job description file",
                type=['txt', 'pdf'],
                key="job_desc_file"
            )
            job_description = ""
            if job_desc_file:
                if job_desc_file.name.endswith('.pdf'):
                    parser = PDFParser()
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                        tmp_file.write(job_desc_file.getvalue())
                        tmp_file_path = tmp_file.name
                    job_description = parser.extract_text(tmp_file_path)
                    os.unlink(tmp_file_path)
                else:
                    job_description = job_desc_file.getvalue().decode('utf-8')
    
    with col2:
        st.subheader("Resumes")
        resume_option = st.radio(
            "How to provide resumes?",
            ["Upload files", "Paste texts"],
            horizontal=True
        )
        
        resumes = []
        resume_names = []
        
        if resume_option == "Upload files":
            resume_files = st.file_uploader(
                "Upload resume files",
                type=['txt', 'pdf'],
                accept_multiple_files=True,
                key="resume_files"
            )
            
            if resume_files:
                parser = PDFParser()
                for file in resume_files:
                    if file.name.endswith('.pdf'):
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                            tmp_file.write(file.getvalue())
                            tmp_file_path = tmp_file.name
                        text = parser.extract_text(tmp_file_path)
                        os.unlink(tmp_file_path)
                    else:
                        text = file.getvalue().decode('utf-8')
                    
                    if text.strip():
                        resumes.append(text)
                        resume_names.append(file.name)
        
        else:
            st.markdown("**Enter resumes one by one:**")
            num_resumes = st.number_input("Number of resumes", min_value=1, max_value=20, value=3)
            
            for i in range(num_resumes):
                resume_text = st.text_area(
                    f"Resume {i+1}:",
                    height=100,
                    key=f"resume_{i}",
                    placeholder=f"Enter resume {i+1} text here..."
                )
                if resume_text.strip():
                    resumes.append(resume_text)
                    resume_names.append(f"Resume_{i+1}")
    
    # Screening parameters
    st.header("Screening Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        threshold = st.slider("Similarity Threshold", 0.0, 1.0, 0.0, 0.05)
    
    with col2:
        top_n = st.number_input("Top Candidates to Show", min_value=1, max_value=50, value=10)
    
    with col3:
        max_features = st.selectbox(
            "Vocabulary Size",
            [5000, 10000, 15000, 20000],
            index=1
        )
    
    # Run screening button
    if st.button("🚀 Run Resume Screening", type="primary", use_container_width=True):
        if not job_description:
            st.error("Please provide a job description")
            return
        
        if not resumes:
            st.error("Please provide at least one resume")
            return
        
        # Show progress
        with st.spinner("Processing resumes..."):
            try:
                # Initialize screening system
                screening_system = ResumeScreeningSystem(
                    max_features=max_features,
                    ngram_range=(1, 2)
                )
                
                # Run screening
                results = screening_system.run_complete_pipeline(
                    job_description=job_description,
                    resumes=resumes,
                    resume_names=resume_names,
                    threshold=threshold
                )
                
                # Display results
                display_results(results, screening_system)
                
            except Exception as e:
                st.error(f"Error during screening: {str(e)}")
                st.exception(e)

def display_results(results, screening_system):
    """Display screening results."""
    
    st.header("Results")
    
    # Summary metrics
    stats = screening_system.get_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Candidates", stats['total_candidates'])
    
    with col2:
        st.metric("Qualified Candidates", stats['qualified_candidates'])
    
    with col3:
        st.metric("Average Score", f"{stats['average_score']:.3f}")
    
    with col4:
        st.metric("Best Match", f"{stats['max_score']:.3f}")
    
    # Top candidates table
    if results:
        st.subheader("Top Candidates")
        
        # Create DataFrame for display
        df = pd.DataFrame(results)
        df_display = df[['rank', 'name', 'match_percentage', 'similarity_score']].copy()
        df_display.columns = ['Rank', 'Candidate', 'Match %', 'Similarity Score']
        
        # Style the dataframe
        st.dataframe(
            df_display.style.format({
                'Match %': '{:.1f}%',
                'Similarity Score': '{:.3f}'
            }),
            use_container_width=True,
            height=400
        )

def analytics_tab():
    """Analytics and insights tab."""
    st.header("Analytics Dashboard")
    
    st.info("Upload data to see analytics insights about your resume screening process.")

def about_tab():
    """About and instructions tab."""
    st.header("About This System")
    
    st.markdown("""
    ### What This System Does
    
    This AI-powered resume screening system automatically ranks candidates based on how well their resumes match a job description using advanced Natural Language Processing techniques.
    
    ### How It Works
    
    1. **Text Preprocessing**: Cleans and normalizes all text data
    2. **TF-IDF Vectorization**: Converts text to numerical vectors
    3. **Similarity Calculation**: Uses cosine similarity to measure matches
    4. **Ranking**: Orders candidates by relevance score
    
    ### Key Features
    
    - **Automated Screening**: Process hundreds of resumes quickly
    - **Objective Ranking**: Reduces human bias in initial screening
    - **Customizable Thresholds**: Adjust sensitivity to your needs
    - **PDF Support**: Handle both text and PDF resume formats
    - **Detailed Analytics**: Get insights into the screening process
    """)

if __name__ == "__main__":
    main()