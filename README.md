# 🎓 Student Employability Predictor

A comprehensive Streamlit web application that predicts student placement employability using machine learning, analyzes resumes, and provides career guidance.

## 📋 Features

### 1. **📊 Placement Prediction**
- Predict student placement probability based on academic scores
- Uses a pre-trained Stacked Hybrid Model (LogisticRegression)
- Features: SSC %, HSC %, Degree %
- **Smart Validation**: Warns when scores are outside training data range
- **Realistic Confidence**: Adjusts confidence levels for out-of-range predictions
- Feature coefficients visualization for model insights

### 2. **📄 Resume Analysis**
- Upload PDF resumes for analysis
- **Dynamic Scoring System** with interactive sliders:
  - Total Internship Months (0-60)
  - Number of Skills (1-20)
  - Number of Projects (1-10)
  - Education Score (0-15)
  - Code Quality Score (0-10)
  - Industry Exposure Score (0-10)
- Real-time total score calculation (out of 100)
- Placement readiness assessment (HIGH/MEDIUM/LOW)
- Expected CTC estimation
- Target companies based on experience level
- Automatic skill extraction from resume text

### 3. **💡 Career Guidance**
- RAG (Retrieval-Augmented Generation) based career guidance
- Fallback keyword search when ML models unavailable
- Knowledge base with comprehensive career information
- Answer student queries about:
  - Career paths and opportunities
  - Skill development recommendations
  - Interview preparation tips
  - Industry trends and demands

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- Virtual environment (recommended)

### Step 1: Clone or Download Project
```bash
cd c:\Users\prane\Downloads\archive (15)
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install streamlit pandas numpy scikit-learn joblib plotly pypdf
# Optional (for RAG feature):
pip install sentence-transformers faiss-cpu
```

### Step 4: Run the Application
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## 📁 Project Structure

```
├── app.py                              # Main Streamlit application
├── parser.py                           # PDF text extraction module
├── rag.py                              # RAG system for career guidance
├── skills.py                           # Technical skill detection
├── stacked_hybrid_model.pkl            # Pre-trained ML model
├── Placement_Data_Full_Class.csv       # Training dataset (215 records)
├── data/
│   └── career_data.txt                # Career guidance knowledge base
├── current jeevi resume .pdf           # Sample resume for testing
├── student_employability_hybrid_ml.ipynb  # Jupyter notebook
└── README.md                           # This file
```

## 📊 Dataset Information

**File**: `Placement_Data_Full_Class.csv`
- **Records**: 215 students
- **Placement Rate**: 68.8% (148 placed, 67 not placed)
- **Features**:
  - SSC Percentage: 40.89% - 89.40%
  - HSC Percentage: 37% - 97.70%
  - Degree Percentage: 50% - 91%
  - Gender, Board info, Specialization
  - Work experience, MBA details, Salary

## 🤖 Model Details

**Model**: Stacked Hybrid Model (LogisticRegression)
- **Type**: Ensemble/Hybrid Learning Model
- **Training Features**: 3 (SSC %, HSC %, Degree %)
- **Output**: Binary classification (Placed/Not Placed)
- **File**: `stacked_hybrid_model.pkl`

### Important Notes:
- Model is trained on specific data ranges (see Dataset Information)
- Predictions outside training ranges show confidence reduction warning
- Confidence adjusted by 15% when using out-of-range inputs
- Coefficients visualization shows feature importance for model interpretability

## 📖 How to Use

### Tab 1: Prediction 📊
1. Move sliders to enter student scores:
   - SSC Percentage (10th grade)
   - HSC Percentage (12th grade)
   - Degree Percentage
2. Click "🔮 Predict Employability"
3. View prediction result with confidence level
4. Check model coefficients chart below

### Tab 2: Resume Analysis 📄
1. Upload a PDF resume
2. System extracts text automatically
3. Use sliders to adjust evaluation scores:
   - Experience months
   - Skills count
   - Projects count
   - Academic scores
4. View:
   - Total placement score (0-100)
   - Placement readiness
   - Expected CTC range
   - Target companies
   - Key strengths and improvement areas

### Tab 3: Career Guidance 💡
1. Enter a query about:
   - Career paths
   - Skill development
   - Interview tips
   - Industry information
2. View relevant recommendations from knowledge base
3. Get actionable insights for career planning

## 🔧 Technologies Used

| Technology | Purpose |
|-----------|---------|
| **Streamlit** | Web application framework |
| **Scikit-learn** | Machine learning model (fallback) |
| **Pandas, NumPy** | Data processing and manipulation |
| **Plotly Express** | Interactive data visualization |
| **PyPDF** | PDF text extraction |
| **SentenceTransformers** | Embeddings for RAG (optional) |
| **FAISS** | Vector similarity search (optional) |
| **Joblib** | Model serialization |

## 📝 Module Descriptions

### `app.py`
Main Streamlit application with three tabs:
- Prediction tab with score inputs and model visualization
- Resume analysis tab with PDF upload and dynamic scoring
- Career guidance tab with RAG-based recommendations
- Input validation and confidence adjustment for out-of-range predictions

### `parser.py`
Extracts text from PDF files:
- Uses PyPDF library for reliable extraction
- Error handling for corrupted or unsupported PDFs
- Returns plain text for further processing

### `rag.py`
Implements Retrieval-Augmented Generation:
- Optional SentenceTransformer + FAISS for semantic search
- Graceful fallback to keyword matching
- Loads career guidance knowledge base
- Provides contextual answers to student queries

### `skills.py`
Technical skill detection from resume text:
- Regex-based pattern matching
- Predefined skills database (14+ skills)
- Case-insensitive detection
- Returns list of identified skills

### `Placement_Data_Full_Class.csv`
Training dataset containing:
- Student academic records (SSC, HSC, Degree percentages)
- Employment status (Placed/Not Placed)
- Salary information for placed students
- Additional contextual features

## ⚠️ Important Warnings

1. **Out-of-Range Inputs**: Model confidence is reduced by 15% when predictions involve scores outside training ranges
2. **Data Imbalance**: Dataset has 68.8% placement rate; model may be biased towards "Placed" predictions
3. **Limited Features**: Model uses only 3 features; other factors like skills and experience aren't directly used in prediction
4. **Extrapolation**: Very low scores (< 40%) are outside training data and confidence is unreliable

## 🎯 Valid Input Ranges

| Feature | Min | Max | Training Data Range |
|---------|-----|-----|-------------------|
| SSC % | 20 | 100 | 40.89 - 89.40 |
| HSC % | 20 | 100 | 37.00 - 97.70 |
| Degree % | 30 | 100 | 50.00 - 91.00 |

## 🔄 Model Decision Logic

- **High Score (≥80%)** → Predicted: "Placed"
- **Medium Score (60-80%)** → Predicted: "Placed" (confidence varies)
- **Low Score (<60%)** → Predicted: "Not Placed" (may vary based on model)

## 📊 Sample Predictions

| SSC | HSC | Degree | Prediction | Confidence |
|-----|-----|--------|-----------|-----------|
| 75% | 80% | 73% | Placed | 100% |
| 65% | 65% | 65% | Placed | 100% |
| 45% | 40% | 55% | Not Placed | ~50% |

## 🐛 Troubleshooting

### Issue: "Model expects 3 features"
- Ensure you're only using SSC, HSC, and Degree percentages
- Check that all three values are provided

### Issue: "Can't load PDF"
- Ensure PDF is not corrupted
- Try with sample resume: `current jeevi resume .pdf`
- Supported format: PDF with text content

### Issue: RAG not working
- Install optional dependencies: `pip install sentence-transformers faiss-cpu`
- System falls back to keyword search if unavailable

### Issue: Low confidence for valid inputs
- Your input might be outside the training data range
- Check the warning messages displayed on app
- Valid ranges: SSC 40.89-89.40%, HSC 37-97.70%, Degree 50-91%

## 📈 Future Enhancements

- [ ] Add more prediction features (skills, experience, projects)
- [ ] Implement model retraining with new data
- [ ] Add interview preparation module
- [ ] Include company-specific placement data
- [ ] Add alumni success stories
- [ ] Implement user feedback loop for model improvement
- [ ] Deploy to cloud platform (Heroku, AWS, GCP)

## 📄 License

This project is provided as-is for educational purposes.

## 👤 Author

Praneeth  
Created: April 2026

## 📧 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review dataset information for valid input ranges
3. Verify all dependencies are installed correctly
4. Check console output for error messages

---

**Happy Predicting! 🎯**

For more information about the placement prediction model, refer to `student_employability_hybrid_ml.ipynb`
#   s t u n d e n t - E m p l o y a b i l i t y  
 