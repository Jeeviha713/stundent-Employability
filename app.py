import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px
import re

try:
    from parser import extract_text_from_pdf
except ImportError:
    extract_text_from_pdf = None

try:
    from rag import query_rag, create_index, load_knowledge
except ImportError:
    query_rag = None
    create_index = None
    load_knowledge = None

try:
    from skills import extract_skills
except ImportError:
    extract_skills = None

st.set_page_config(page_title="Employability Predictor", layout="wide")

st.title("🎯 Student Employability Predictor")

# Tabs for different sections
tab1, tab2, tab3 = st.tabs(["📊 Prediction", "📄 Resume Analysis", "💡 Career Guidance"])

# Load data
@st.cache_data
def load_data():
    return pd.read_csv("Placement_Data_Full_Class.csv")

data = load_data()

# Load pre-trained model or train fallback
@st.cache_resource
def load_model(df):
    import os
    
    # Get numeric columns for feature reference
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove 'sl_no' and 'salary' from features
    if 'sl_no' in numeric_cols:
        numeric_cols.remove('sl_no')
    if 'salary' in numeric_cols:
        numeric_cols.remove('salary')
    
    # Try to load pre-trained model
    model_path = "stacked_hybrid_model.pkl"
    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
            st.success("✅ Loaded pre-trained Stacked Hybrid Model")
            return model, numeric_cols
        except Exception as e:
            st.warning(f"⚠️ Could not load model: {str(e)}. Using fallback model.")
    
    # Fallback: Train a new model
    df_clean = df[numeric_cols + ['status']].dropna()
    X = df_clean[numeric_cols]
    y = (df_clean['status'] == 'Placed').astype(int)
    
    if len(y.unique()) < 2:
        df_full = df[numeric_cols].fillna(df[numeric_cols].mean())
        X = df_full
        y = (df['status'] == 'Placed').astype(int)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, numeric_cols

model, feature_cols = load_model(data)

# Optional: Load RAG knowledge base (only if modules available)
rag_index = None
rag_embeddings = None
rag_knowledge = None

if query_rag is not None and load_knowledge is not None and create_index is not None:
    @st.cache_resource
    def load_rag_data():
        try:
            knowledge = load_knowledge()
            index, embeddings = create_index(knowledge)
            return index, embeddings, knowledge
        except:
            return None, None, None
    
    rag_index, rag_embeddings, rag_knowledge = load_rag_data()

# ===== TAB 1: PREDICTION =====
with tab1:
    st.subheader("📊 Dataset Preview")
    st.dataframe(data.head())

    st.subheader("Enter Student Details")
    
    # Display valid ranges from training data
    st.info("""
    📊 **Valid Input Ranges (from training data):**
    - SSC Percentage: 40.89% - 89.40%
    - HSC Percentage: 37% - 97.70%
    - Degree Percentage: 50% - 91%
    
    ⚠️ Predictions outside these ranges may be unreliable!
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        ssc_p = st.slider("SSC Percentage (10th)", 20.0, 100.0, 67.0)
        hsc_p = st.slider("HSC Percentage (12th)", 20.0, 100.0, 80.0)
    
    with col2:
        degree_p = st.slider("Degree Percentage", 30.0, 100.0, 70.0)

    # Create input data with the 3 features the model expects
    input_data = pd.DataFrame({
        'ssc_p': [ssc_p],
        'hsc_p': [hsc_p],
        'degree_p': [degree_p]
    })
    
    # Check if inputs are within valid ranges
    valid_ssc_range = (40.89, 89.40)
    valid_hsc_range = (37.0, 97.70)
    valid_degree_range = (50.0, 91.0)
    
    out_of_range = False
    warnings_list = []
    
    if not (valid_ssc_range[0] <= ssc_p <= valid_ssc_range[1]):
        out_of_range = True
        warnings_list.append(f"SSC: {ssc_p:.1f}% is outside training range ({valid_ssc_range[0]:.1f}% - {valid_ssc_range[1]:.1f}%)")
    
    if not (valid_hsc_range[0] <= hsc_p <= valid_hsc_range[1]):
        out_of_range = True
        warnings_list.append(f"HSC: {hsc_p:.1f}% is outside training range ({valid_hsc_range[0]:.1f}% - {valid_hsc_range[1]:.1f}%)")
    
    if not (valid_degree_range[0] <= degree_p <= valid_degree_range[1]):
        out_of_range = True
        warnings_list.append(f"Degree: {degree_p:.1f}% is outside training range ({valid_degree_range[0]:.1f}% - {valid_degree_range[1]:.1f}%)")

    if st.button("🔮 Predict Employability", key="predict_btn"):
        # Show warnings if out of range
        if out_of_range:
            st.warning("⚠️ **Note:** Some input values are outside the training data range. Predictions may be unreliable!")
            for warning in warnings_list:
                st.caption(f"  • {warning}")
        
        try:
            prediction = model.predict(input_data)[0]
            prob = model.predict_proba(input_data)[0][1]
            
            # Adjust confidence if out of range
            display_prob = prob
            if out_of_range:
                # Reduce confidence by 15-20% when extrapolating
                confidence_reduction = 0.15
                if prediction == 1:
                    display_prob = max(0.5, prob - confidence_reduction)
                else:
                    display_prob = min(0.5, prob + confidence_reduction)
                
                st.info("💡 Confidence reduced due to inputs outside training range")

            col1, col2 = st.columns([1, 1])
            with col1:
                if prediction == 1:
                    st.success(f"✅ Likely to be Placed\nConfidence: {display_prob:.2%}")
                else:
                    st.error(f"❌ Unlikely to be Placed\nConfidence: {1-display_prob:.2%}")
            
            with col2:
                st.info(f"**Recommendation**: {'Focus on improving scores' if display_prob < 0.6 else 'Well-prepared for placements'}")
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

    # Feature importance (only for tree-based models)
    st.subheader("📌 Feature Importance / Model Insights")
    
    if hasattr(model, 'feature_importances_'):
        # For tree-based models (RandomForest, etc.)
        importance = model.feature_importances_
        features = feature_cols
        
        fig = px.bar(x=features, y=importance, title="Feature Importance", 
                     labels={'x': 'Features', 'y': 'Importance'})
        st.plotly_chart(fig, use_container_width=True)
    
    elif hasattr(model, 'coef_'):
        # For linear models (LogisticRegression, etc.)
        try:
            coef = model.coef_[0]
            features = feature_cols
            
            fig = px.bar(x=features, y=coef, title="Model Coefficients (Feature Weights)", 
                         labels={'x': 'Features', 'y': 'Coefficient'})
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"📊 Model: {type(model).__name__}")
    else:
        st.info(f"📊 Using model: {type(model).__name__}")

    # Data Visualization
    st.subheader("📈 Data Visualization")
    fig2 = px.histogram(data, x="degree_p", color="status", title="Degree Percentage Distribution by Placement Status",
                        labels={'degree_p': 'Degree Percentage', 'status': 'Status'})
    st.plotly_chart(fig2, use_container_width=True)

# ===== TAB 2: RESUME ANALYSIS =====
with tab2:
    st.subheader("📄 Dynamic Resume Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader("Upload PDF Resume", type=["pdf"], key="resume_upload")
    
    with col2:
        st.write("")
        show_manual = st.checkbox("Show Manual Calculation", value=False)
    
    if extract_text_from_pdf is None:
        st.error("❌ Resume analysis requires 'pypdf' module. Install with: pip install pypdf")
    else:
        if uploaded_file is not None:
            try:
                # Extract text from PDF
                resume_text = extract_text_from_pdf(uploaded_file)
                
                if resume_text and isinstance(resume_text, str) and "Error" not in resume_text:
                    st.success("✅ Resume extracted successfully!")
                    
                    # MANUAL ANALYSIS - ACCURATE CALCULATION
                    if show_manual:
                        st.subheader("📊 Dynamic Analysis Dashboard")
                        
                        # Extract key information dynamically
                        lines = resume_text.lower().split('\n')
                        
                        # Find internship information
                        import re
                        
                        # Pattern matching for internships (Month Year - Month Year OR Month YYYY - Month YYYY)
                        date_pattern = r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* (\d{4})\s*[-–]\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* (\d{4})'
                        
                        internships_found = []
                        for line in resume_text.split('\n'):
                            if 'intern' in line.lower():
                                matches = re.findall(date_pattern, line, re.IGNORECASE)
                                if matches:
                                    internships_found.append(line.strip())
                        
                        # Display found internships
                        st.write("**Found Internships:**")
                        for internship in internships_found:
                            st.write(f"• {internship}")
                        
                        # Detailed manual scoring
                        st.divider()
                        st.write("### Score Calculation Components")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            exp_months = st.number_input("Total Internship Months:", min_value=0, max_value=60, value=4)
                            exp_score = min(exp_months * 2, 25)
                            st.metric("Experience Score", f"{exp_score}/25")
                        
                        with col2:
                            skills_count = st.number_input("Number of Skills:", min_value=1, max_value=20, value=10)
                            skills_score = skills_count * 2
                            st.metric("Skills Score", f"{skills_score}/20")
                        
                        with col3:
                            projects_count = st.number_input("Number of Projects:", min_value=1, max_value=10, value=4)
                            projects_score = projects_count * 5
                            st.metric("Projects Score", f"{projects_score}/20")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            education_score = st.slider("Education Score:", 0, 15, 14)
                            st.metric("Education Score", f"{education_score}/15")
                        
                        with col2:
                            quality_score = st.slider("Code Quality Score:", 0, 10, 8)
                            st.metric("Quality Score", f"{quality_score}/10")
                        
                        with col3:
                            exposure_score = st.slider("Industry Exposure Score:", 0, 10, 6)
                            st.metric("Exposure Score", f"{exposure_score}/10")
                        
                        # Calculate total
                        total_score = exp_score + skills_score + projects_score + education_score + quality_score + exposure_score
                        
                        st.divider()
                        
                        # Display total score with color
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            st.metric("Total Score", f"{total_score}/100", delta=f"{total_score - 70}%")
                        
                        with col2:
                            if total_score >= 80:
                                st.success("**Excellent** - Ready for placement! 🎉")
                            elif total_score >= 70:
                                st.info("**Good** - Strong fresher candidate 👍")
                            elif total_score >= 60:
                                st.warning("**Fair** - Needs improvements 📚")
                            else:
                                st.error("**Below Average** - More work needed 💪")
                        
                        st.divider()
                        
                        # Placement Insights
                        st.subheader("🎯 Placement Insights")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("**Key Strengths:**")
                            if 'react' in resume_text.lower():
                                st.write("✅ React.js expertise")
                            if 'node' in resume_text.lower():
                                st.write("✅ Node.js/Backend skills")
                            if 'mongodb' in resume_text.lower():
                                st.write("✅ NoSQL database experience")
                            if 'rest' in resume_text.lower() or 'api' in resume_text.lower():
                                st.write("✅ API development experience")
                        
                        with col2:
                            st.write("**Areas to Develop:**")
                            st.write("📈 Expand testing frameworks")
                            st.write("📈 Learn DevOps/Docker")
                            st.write("📈 Advanced authentication")
                            st.write("📈 Open-source contributions")
                        
                        # Estimated package
                        st.divider()
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            if total_score >= 80:
                                st.write("**Expected CTC:**")
                                st.metric("", "₹3.5L - ₹4.5L LPA")
                            elif total_score >= 70:
                                st.write("**Expected CTC:**")
                                st.metric("", "₹2.5L - ₹3.5L LPA")
                            else:
                                st.write("**Expected CTC:**")
                                st.metric("", "₹2L - ₹2.5L LPA")
                        
                        with col2:
                            st.write("**Placement Readiness:**")
                            if total_score >= 75:
                                st.metric("", "HIGH 🟢")
                            elif total_score >= 60:
                                st.metric("", "MEDIUM 🟡")
                            else:
                                st.metric("", "LOW 🔴")
                        
                        with col3:
                            st.write("**Target Companies:**")
                            if exp_months >= 6:
                                st.metric("", "Top Tech")
                            else:
                                st.metric("", "Freshers")
                    

                
                else:
                    st.error("Could not extract text from PDF")
            
            except Exception as e:
                st.error(f"Error processing resume: {str(e)}")

# ===== TAB 3: CAREER GUIDANCE =====
with tab3:
    if query_rag is None or load_knowledge is None or create_index is None:
        st.info("ℹ️ Career guidance uses semantic search when available. Install with: pip install sentence-transformers faiss-cpu")
    
    st.subheader("💡 Career Guidance & Recommendations")
    
    try:
        if query_rag is not None and load_knowledge is not None and create_index is not None:
            knowledge = load_knowledge()
            index, embeddings = create_index(knowledge)
            
            query = st.text_input("Ask about career paths, skills, or opportunities:")
            
            if query:
                results = query_rag(query, knowledge, index)
                
                st.subheader("📚 Relevant Information")
                for i, result in enumerate(results, 1):
                    st.write(f"**Result {i}:**")
                    st.info(result.strip())
        else:
            st.warning("⚠️ RAG system not available. Using fallback keyword search.")
            query = st.text_input("Ask about career paths, skills, or opportunities:")
            if query:
                # Fallback: simple keyword matching from career data
                try:
                    with open("data/career_data.txt", "r") as f:
                        content = f.read()
                    
                    query_lower = query.lower()
                    lines = content.split("\n")
                    results = [line for line in lines if any(word in line.lower() for word in query_lower.split())]
                    
                    if results:
                        st.subheader("📚 Relevant Information")
                        for i, result in enumerate(results[:3], 1):
                            if result.strip():
                                st.info(result.strip())
                    else:
                        st.warning("No matching information found in career database.")
                except:
                    st.error("Could not access career database.")
    except Exception as e:
        st.error(f"Error in career guidance: {str(e)}")