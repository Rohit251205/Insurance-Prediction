# Insurance Charges Prediction

A Machine Learning project that predicts estimated medical insurance charges based on user information.

## Project Overview

This project uses Machine Learning regression models to estimate yearly medical insurance charges.

The application provides a simple and interactive interface built using Streamlit.

## Machine Learning Models

- Linear Regression
- Random Forest Regressor

Random Forest Regressor is used for the final prediction.

## Features

- Age
- Gender
- BMI
- Number of Children
- Smoking Status
- Region

## Technologies Used

- Python
- Pandas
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
    └── insurance_model_training.ipynb
```

## Run Locally

1. Clone this repository.
2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## Prediction Output

The application displays:

- Estimated yearly insurance charges in USD
- Estimated yearly insurance charges in INR
- Estimated monthly insurance charges in INR

## Disclaimer

This is an estimated prediction, not a final insurance quote.

## Author

Rohit Prajapati
