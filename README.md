Electricity Peak Demand Prediction

A machine learning–based Streamlit application for predicting next-day electricity peak demand using historical data. The project provides interactive visualization, model evaluation, and a rule-based expert system for allocating energy demand across solar, renewable, and grid sources.

Features

Next-day peak electricity demand prediction

Random Forest and Gradient Boosting models

Interactive Streamlit dashboard

Daily aggregation from hourly data

Model performance metrics (MAE, R²)

Rule-based energy allocation system

Feature importance visualization

Tech Stack

Language: Python

Framework: Streamlit

Libraries: Pandas, NumPy, Scikit-learn, Plotly, Joblib

Tools: Jupyter Notebook, VS Code

Project Structure
├── Electricity.py            # Streamlit dashboard
├── Model_Train.ipynb         # Model training notebook
├── Report.ipynb              # Analysis and report
├── model.joblib              # Trained ML model
├── hourly data(2000-2023).csv
├── requirements.txt
└── README.md

Dataset

Hourly electricity demand data (2000–2023)

Aggregated to daily peak demand

Includes temperature, solar generation, weekend, and holiday indicators

Workflow

Load hourly electricity data

Aggregate to daily peak demand

Extract features

Train machine learning model

Evaluate model performance

Predict next-day peak demand

Allocate energy using expert system logic

Visualize results in the dashboard

Running the Application
pip install -r requirements.txt
streamlit run Electricity.py

Limitations

No real-time data ingestion

No backend or database integration

Model performance depends on historical data quality

Future Enhancements

Real-time data integration

Deep learning models (LSTM)

Cloud deployment

Advanced energy optimization strategies

Author

Xiao
