# Electricity Peak Demand Prediction

A machine learning–based Streamlit application for predicting next-day electricity peak demand using historical electricity consumption data. The system aggregates hourly data into daily peak demand, trains regression models, and provides interactive visualizations along with a rule-based energy allocation mechanism.

---

## Features
- Next-day peak electricity demand prediction  
- Random Forest and Gradient Boosting regression models  
- Interactive Streamlit dashboard  
- Daily peak demand aggregation from hourly data  
- Model evaluation using MAE and R² score  
- Rule-based expert system for energy allocation  
- Feature importance visualization  

---

## Tech Stack
- **Programming Language:** Python  
- **Framework:** Streamlit  
- **Libraries:** Pandas, NumPy, Scikit-learn, Plotly, Joblib  
- **Tools:** Jupyter Notebook, VS Code  

---

## Project Structure
```text
Electricity-Peak-Demand-Prediction/
├── Electricity.py            # Streamlit dashboard application
├── Model_Train.ipynb         # Model training and experimentation
├── Report.ipynb              # Data analysis and report
├── model.joblib              # Trained machine learning model
├── hourly data(2000-2023).csv
├── requirements.txt
└── README.md
```

---

## Dataset
- Hourly electricity demand data from 2000 to 2023  
- Aggregated into daily peak demand values  
- Includes features such as temperature, solar generation, weekend, and holiday indicators  

---

## Workflow
1. Load hourly electricity demand dataset  
2. Aggregate data to daily peak demand  
3. Perform feature extraction  
4. Train machine learning regression model  
5. Evaluate model performance  
6. Predict next-day peak demand  
7. Allocate energy using rule-based expert system  
8. Visualize predictions and metrics in Streamlit dashboard  

---

## Running the Application
```bash
pip install -r requirements.txt
streamlit run Electricity.py
```

---

## Limitations
- No real-time data ingestion  
- No backend or database integration  
- Prediction accuracy depends on historical data quality  

---

## Future Enhancements
- Integration of real-time smart grid data  
- Deep learning models such as LSTM for time-series forecasting  
- Cloud deployment  
- Advanced energy optimization techniques  

---

## Author
Mayank

