# Food Delivery Time Prediction App

This is a Streamlit web application that predicts food delivery times based on various input parameters.

## Setup Instructions

1. Create a virtual environment (recommended):
```
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

2. Install the required packages:
```
pip install -r requirements.txt
```

3. Run the Streamlit app:
```
streamlit run app.py
```

The application will open in your default web browser.

## Using the App

1. Enter the required delivery details in the input fields
2. Click the "Predict Delivery Time" button
3. View the predicted delivery time

## Requirements

- Python 3.7+
- Required packages are listed in requirements.txt

## Model file

Place your trained model file in the same folder as `app.py` with the filename:

```
food_delivery_time_model.pkl
```

If you don't have that file locally you can upload a `.pkl` model from the Streamlit sidebar after starting the app — the app will accept the uploaded model at runtime.