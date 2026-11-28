
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path


# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "insurance_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

USD_TO_INR = 93


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Medical Insurance Predictor",
    page_icon="🏥",
    layout="centered",
)


# ---------------- CUSTOM CSS ----------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f5f7fb;
    }

    .main-title {
        text-align: center;
        color: #1e3a8a;
        font-size: 2.1rem;
        font-weight: 750;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 1rem;
        margin-bottom: 25px;
    }

    div[data-testid="stForm"] {
        background-color: white;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.5rem;
    }

    div[data-testid="stFormSubmitButton"] button {
        width: 100%;
        background-color: #2563eb;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7rem;
        font-weight: 600;
        font-size: 1rem;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #1d4ed8;
        color: white;
    }

    .result-card {
        padding: 1.5rem 0.8rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin-top: 10px;
        min-height: 135px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        box-sizing: border-box;
    }

    .yearly-card {
        background: linear-gradient(135deg, #2563eb, #3b82f6);
    }

    .monthly-card {
        background: linear-gradient(135deg, #059669, #10b981);
    }

    .result-label {
        font-size: 1rem;
        font-weight: 600;
        margin-bottom: 10px;
    }

    .result-amount {
        font-size: 1.9rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.3;
        overflow-wrap: anywhere;
    }

    .currency-note {
        margin-top: 14px;
        color: #64748b;
        font-size: 0.85rem;
    }

    .footer-text {
        text-align: center;
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- LOAD MODEL AND SCALER ----------------

@st.cache_resource(show_spinner="Loading prediction model...")
def load_files():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("insurance_model.pkl not found.")

    if not SCALER_PATH.exists():
        raise FileNotFoundError("scaler.pkl not found.")

    loaded_model = joblib.load(MODEL_PATH)
    loaded_scaler = joblib.load(SCALER_PATH)

    return loaded_model, loaded_scaler


try:
    model, scaler = load_files()

except Exception as error:
    st.error(f"Unable to load model files: {error}")
    st.stop()


# ---------------- HELPER FUNCTIONS ----------------

def format_inr(amount):

    amount = int(round(max(float(amount), 0)))
    number_text = str(amount)

    if len(number_text) <= 3:
        return f"₹{number_text}"

    last_three = number_text[-3:]
    remaining = number_text[:-3]

    groups = []

    while len(remaining) > 2:
        groups.insert(0, remaining[-2:])
        remaining = remaining[:-2]

    if remaining:
        groups.insert(0, remaining)

    return "₹" + ",".join(groups) + "," + last_three


def get_model_name():

    name = model.__class__.__name__

    if name == "RandomForestRegressor":
        return "Random Forest Regressor"

    if name == "LinearRegression":
        return "Linear Regression"

    return name


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🏥 Medical Insurance Charge Predictor</div>'
    '<div class="subtitle">Enter your details to estimate your medical insurance charges.</div>',
    unsafe_allow_html=True,
)


# ---------------- INPUT FORM ----------------

with st.form("insurance_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30,
            step=1,
        )

        bmi = st.number_input(
            "BMI (Body Mass Index)",
            min_value=10.0,
            max_value=60.0,
            value=25.0,
            step=0.1,
            format="%.1f",
        )

        children = st.number_input(
            "Number of Children",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
        )

    with col2:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"],
        )

        smoker = st.selectbox(
            "Do you smoke?",
            ["No", "Yes"],
        )

        region = st.selectbox(
            "Region",
            ["Southeast", "Southwest", "Northeast", "Northwest"],
        )

    submitted = st.form_submit_button(
        "Predict Insurance Charge"
    )


# ---------------- PREDICTION ----------------

if submitted:

    try:

        with st.spinner("Generating prediction..."):

            # Convert categorical inputs

            is_female = 1 if gender == "Female" else 0

            is_smoker = 1 if smoker == "Yes" else 0

            region_southeast = 1 if region == "Southeast" else 0

            bmi_category_Obese = 1 if bmi >= 30.0 else 0


            # Scale numerical inputs

            scaled_values = scaler.transform(
                [[age, bmi, children]]
            )


            # Create model input DataFrame

            input_data = pd.DataFrame(
                [[
                    scaled_values[0][0],
                    is_female,
                    scaled_values[0][1],
                    scaled_values[0][2],
                    is_smoker,
                    region_southeast,
                    bmi_category_Obese,
                ]],

                columns=[
                    "age",
                    "is_female",
                    "bmi",
                    "children",
                    "is_smoker",
                    "region_southeast",
                    "bmi_category_Obese",
                ],
            )


            # Generate prediction

            prediction = model.predict(input_data)

            yearly_usd = float(prediction[0])

            if not pd.notna(yearly_usd) or yearly_usd < 0:
                raise ValueError("Invalid prediction returned by model.")


            # Currency conversion

            yearly_inr = yearly_usd * USD_TO_INR

            monthly_inr = yearly_inr / 12


        # ---------------- DISPLAY RESULTS ----------------

        st.divider()

        st.subheader("Your Prediction Results")

        st.caption(f"Prediction Model: {get_model_name()}")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            yearly_html = (
                '<div class="result-card yearly-card">'
                '<div class="result-label">Yearly Charge</div>'
                f'<div class="result-amount">{format_inr(yearly_inr)}</div>'
                '</div>'
            )

            st.markdown(
                yearly_html,
                unsafe_allow_html=True,
            )

        with result_col2:

            monthly_html = (
                '<div class="result-card monthly-card">'
                '<div class="result-label">Monthly Charge</div>'
                f'<div class="result-amount">{format_inr(monthly_inr)}</div>'
                '</div>'
            )

            st.markdown(
                monthly_html,
                unsafe_allow_html=True,
            )

        st.markdown(
            f'<div class="currency-note">Currency conversion: 1 USD = ₹{USD_TO_INR}</div>',
            unsafe_allow_html=True,
        )


    except Exception as error:

        st.error(f"Prediction failed: {error}")


# ---------------- FOOTER ----------------

st.divider()

st.info(
    "Disclaimer: This is an estimated prediction, not a final insurance quote."
)

st.markdown(
    '<div class="footer-text">'
    'Built with Python, Scikit-learn and Streamlit'
    '<br>Machine Learning Project'
    '</div>',
    unsafe_allow_html=True,
)
