📊 Sales Price Prediction Using Machine Learning
📌 Project Overview

This project focuses on predicting product sales based on advertising expenditure across different media channels.
Using multiple machine learning regression models, the system analyzes the impact of TV, Radio, and Newspaper advertising on sales and provides accurate predictions.

The project also includes an interactive Streamlit dashboard for real-time sales prediction.

🎯 Objectives

Analyze the relationship between advertising budgets and sales

Build and compare multiple regression models

Apply hyperparameter tuning to improve performance

Visualize insights and feature importance

Deploy an interactive dashboard for business users

📂 Dataset

Advertising Dataset containing:

TV – Advertising budget spent on TV

Radio – Advertising budget spent on Radio

Newspaper – Advertising budget spent on Newspaper

Sales – Product sales (target variable)

🛠️ Tech Stack

Programming Language: Python

Libraries:

Pandas, NumPy

Scikit-learn

Matplotlib, Seaborn

Streamlit

🤖 Machine Learning Models Used

Linear Regression

Ridge Regression

Lasso Regression

ElasticNet Regression

Decision Tree Regressor

Random Forest Regressor

Extra Trees Regressor

Gradient Boosting Regressor

AdaBoost Regressor

Tuned Random Forest (GridSearchCV)

📈 Model Evaluation Metrics

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

R² Score

Models are compared, and the best-performing model is selected based on R² score.

📊 Visualizations

Correlation Heatmap

Feature Importance Plot

Model Performance Comparison

Interactive Charts in Streamlit

🌐 Streamlit Dashboard

The Streamlit app allows users to:

Adjust advertising budgets using sliders

Instantly predict sales

View feature importance

Preview dataset samples

📁 Project Structure
Sales Price Prediction/
│
├── Advertising.csv
├── data_loader.py
├── modeling.py
├── evaluation.py
├── visualization.py
├── main.py
├── app.py
└── README.md

🚀 How to Run the Project
1️⃣ Install Dependencies
pip install -r requirements.txt

2️⃣ Run ML Pipeline
python main.py

3️⃣ Launch Streamlit Dashboard
streamlit run app.py

🏆 Key Outcomes

Successfully compared 9+ regression models

Improved performance using hyperparameter tuning

Identified TV advertising as the most influential feature

Built a business-friendly interactive dashboard

💼 Use Case

This system can help marketing teams:

Optimize advertising budgets

Predict expected sales before campaigns

Make data-driven marketing decisions

📌 Author

Aadarsh Shukla
Aspiring AI/ML Engineer | Data Science Enthusiast

⭐ Future Improvements

Add XGBoost / LightGBM models

Deploy dashboard online

Add automated reporting

Include cross-validation visual analysis

🔥 Resume-Ready Line

Built an end-to-end sales prediction system using multiple machine learning models with hyperparameter tuning and an interactive Streamlit dashboard.
