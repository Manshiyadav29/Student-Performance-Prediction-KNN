Student Academic Performance Prediction

A machine learning web application that predicts student performance class 
(High / Middle / Low) based on behavioral, demographic, and engagement features 
from the xAPI Educational Dataset (480 students, 16 features).

What It Does
- Takes 16 student inputs (engagement metrics, demographics, parental involvement)
- Preprocesses data using StandardScaler + One-Hot Encoding
- Predicts performance class using a trained K-Nearest Neighbors (KNN) model
- Displays results with confidence scores and visual analytics

Tech Stack🛠️
- Python · Scikit-learn · Pandas · NumPy
- Streamlit (UI) · Plotly (visualizations)
- Dataset: xAPI-Edu-Data (Kaggle)

Model Performance📊
- Algorithm: K-Nearest Neighbors (KNN)
- Accuracy: 70% on test set
- Classes: High (H), Middle (M), Low (L)

Run Locally
pip install -r requirements.txt
streamlit run app.py
