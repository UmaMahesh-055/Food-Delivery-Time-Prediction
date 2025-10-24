import streamlit as st
import pandas as pd
import pickle
import io
from pathlib import Path
import numpy as np

# Attempt to load the trained model from a known filename. If not present,
# leave `model` as None and allow user to upload it via the UI.
# Try a few common filenames, otherwise pick the first .pkl in the app folder
POSSIBLE_NAMES = [
    'best_delivery_time_model.pkl',
    'food_delivery_time_model.pkl',
    'delivery_time_model.pkl',
]
model = None
model_path = None
found = None
for name in POSSIBLE_NAMES:
    p = Path(name)
    if p.exists():
        found = p
        break
if found is None:
    # fallback: first pkl file in the current folder
    pkls = list(Path('.').glob('*.pkl'))
    if len(pkls) == 1:
        found = pkls[0]

if found is not None:
    MODEL_FILENAME = found.name
    model_path = found
    try:
        with model_path.open('rb') as file:
            model = pickle.load(file)
        load_error = None
    except Exception as e:
        model = None
        load_error = str(e)
else:
    MODEL_FILENAME = POSSIBLE_NAMES[0]
    load_error = None

# Set page configuration
st.set_page_config(page_title='Food Delivery Time Prediction', layout='wide')

# Create the web app
st.title('Food Delivery Time Prediction')

# Create input fields
st.subheader('Enter Delivery Details:')

col1, col2 = st.columns(2)

with col1:
    delivery_person_age = st.number_input('Delivery Person Age', min_value=18, max_value=70)
    delivery_person_ratings = st.number_input('Delivery Person Ratings', min_value=1.0, max_value=5.0, step=0.1)
    restaurant_latitude = st.number_input('Restaurant Latitude', value=0.0)
    restaurant_longitude = st.number_input('Restaurant Longitude', value=0.0)

with col2:
    delivery_location_latitude = st.number_input('Delivery Location Latitude', value=0.0)
    delivery_location_longitude = st.number_input('Delivery Location Longitude', value=0.0)
    vehicle_condition = st.selectbox('Vehicle Condition', options=[1, 2, 3])
    multiple_deliveries = st.selectbox('Multiple Deliveries', options=['No', 'Yes'])

# Add a predict button
# Provide a sidebar area to upload a model if the file is missing or invalid.
st.sidebar.header('Model')
if model is None:
    st.sidebar.warning(f'No local model found at `{MODEL_FILENAME}`.')
    uploaded_file = st.sidebar.file_uploader('Upload a trained .pkl model', type=['pkl'])
    if uploaded_file is not None:
        try:
            model = pickle.load(io.BytesIO(uploaded_file.read()))
            st.sidebar.success('Model uploaded successfully.')
        except Exception as e:
            st.sidebar.error(f'Failed to load uploaded model: {e}')
else:
    st.sidebar.success(f'Loaded model from `{MODEL_FILENAME}`')


if st.button('Predict Delivery Time'):
    try:
        if model is None:
            st.error('Model is not available. Place the model file named `'+ MODEL_FILENAME + '` in the app folder or upload it in the sidebar.')
        else:
            # Prepare the input data
            multiple_deliveries = 1 if multiple_deliveries == 'Yes' else 0

            # Current app-provided features and their values (in declared order)
            app_feature_names = [
                'delivery_person_age',
                'delivery_person_ratings',
                'restaurant_latitude',
                'restaurant_longitude',
                'delivery_location_latitude',
                'delivery_location_longitude',
                'vehicle_condition',
                'multiple_deliveries',
            ]
            app_feature_values = [
                delivery_person_age,
                delivery_person_ratings,
                restaurant_latitude,
                restaurant_longitude,
                delivery_location_latitude,
                delivery_location_longitude,
                vehicle_condition,
                multiple_deliveries,
            ]

            # If model exposes n_features_in_, validate and allow mapping/fallback
            n_expected = getattr(model, 'n_features_in_', None)
            if n_expected is not None and n_expected != len(app_feature_values):
                st.warning(f'Model expects {n_expected} features but app is providing {len(app_feature_values)}.')
                st.info('Choose how to map the inputs to the model expected inputs.')

                # Option 1: auto-drop a single feature (useful when model trained without one of these)
                drop_choice = st.selectbox('If the model was trained without one of these features, select the feature to DROP (or choose None)', ['None'] + app_feature_names)
                mapped_values = None
                if drop_choice != 'None':
                    # Build values dropping the selected one, keep original order for remaining
                    mapped_values = [v for name, v in zip(app_feature_names, app_feature_values) if name != drop_choice]
                    if len(mapped_values) != n_expected:
                        st.error('Dropping that feature did not produce the required feature count. Please use manual mapping.')
                        mapped_values = None

                # Option 2: manual ordered mapping (user specifies exact order of features used for training)
                st.markdown('Or provide the exact ordered mapping of features used when training the model:')
                manual_mapping = []
                available = list(app_feature_names)
                for i in range(n_expected if n_expected is not None else len(app_feature_values)):
                    choice = st.selectbox(f'Feature position {i+1}', options=['-- select --'] + available, key=f'map_{i}')
                    if choice == '-- select --':
                        manual_mapping = None
                        break
                    manual_mapping.append(choice)
                    # remove chosen from available so selections are unique
                    available.remove(choice)

                if manual_mapping is not None:
                    # Build mapped values in the requested order
                    mapped_values = [app_feature_values[app_feature_names.index(name)] for name in manual_mapping]

                if mapped_values is None:
                    st.error('Feature mapping incomplete or invalid. Cannot run prediction.')
                else:
                    input_data = np.array(mapped_values).reshape(1, -1)
                    prediction = model.predict(input_data)
                    st.success(f'Estimated Delivery Time: {prediction[0]:.2f} minutes')
            else:
                # Default case: counts match or model does not expose expected feature count
                input_data = np.array(app_feature_values).reshape(1, -1)
                prediction = model.predict(input_data)
                st.success(f'Estimated Delivery Time: {prediction[0]:.2f} minutes')

    except Exception as e:
        st.error(f'An error occurred: {str(e)}')

# Add some information about the project
st.sidebar.header('About')
st.sidebar.info('This app predicts food delivery time based on various factors like delivery person details, location coordinates, and vehicle condition.')

