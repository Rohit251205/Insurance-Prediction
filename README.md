# Insurance Charges Prediction

An end-to-end Machine Learning project that predicts estimated medical insurance charges based on user information.

## Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://insurance-prediction-2512.streamlit.app)

**Live Application:** https://insurance-prediction-2512.streamlit.app

## Project Overview

This project uses Machine Learning regression algorithms to estimate medical insurance charges based on personal and lifestyle-related information.

The application provides an interactive interface built with Streamlit, allowing users to enter their details and receive estimated insurance charges.

## Machine Learning Models

Two regression algorithms were implemented and evaluated:

- Linear Regression
- Random Forest Regressor

| Model | R² Score |
|---|---:|
| Linear Regression | 0.80 |
| Random Forest Regressor | 0.87 |

**Final Model:** Random Forest Regressor

## Features

The application accepts the following inputs:

- Age
- Gender
- BMI (Body Mass Index)
- Number of Children
- Smoking Status
- Region

## Prediction Output

The application displays:

- Estimated Yearly Insurance Charges (USD)
- Estimated Yearly Insurance Charges (INR)
- Estimated Monthly Insurance Charges (INR)

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Project Structure

```text
Insurance_Prediction/
│
├── app.py
├── insurance_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
└── notebooks/
    └── Insurance_Model_Prediction.ipynb
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Rohit251205/Insurance-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Insurance-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## Model Files

The trained Machine Learning model and scaler are stored as serialized `.pkl` files and loaded by the Streamlit application for predictions.

- `insurance_model.pkl`
- `scaler.pkl`

## Deployment

The application is deployed using **Streamlit Community Cloud** and connected to the GitHub repository.

## Disclaimer

This is an estimated prediction, not a final insurance quote.

## Author

**Rohit Prajapati**

GitHub: https://github.com/Rohit251205

---

If you find this project useful, feel free to explore the repository.
