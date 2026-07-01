import streamlit as st
import pandas as pd
import os
import sys

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from predict import predict_species

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
    }
    .result-container {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# Header
st.title("🌸 Iris Flower Classification")
st.markdown("---")

# Sidebar for inputs
st.sidebar.header("Input Flower Measurements")

def user_input_features():
    sepal_length = st.sidebar.slider('Sepal Length (cm)', 4.3, 7.9, 5.4)
    sepal_width = st.sidebar.slider('Sepal Width (cm)', 2.0, 4.4, 3.4)
    petal_length = st.sidebar.slider('Petal Length (cm)', 1.0, 6.9, 1.3)
    petal_width = st.sidebar.slider('Petal Width (cm)', 0.1, 2.5, 0.2)
    
    features = [sepal_length, sepal_width, petal_length, petal_width]
    return features

input_features = user_input_features()

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Model Prediction")
    st.write("Adjust the sliders in the sidebar to predict the species of the Iris flower.")
    
    if st.button('Predict'):
        species, probs, confidence = predict_species(input_features)
        
        st.markdown(f"""
        <div class="result-container">
            <h3>Prediction: <span style="color: #4CAF50;">{species.capitalize()}</span></h3>
            <h4>Confidence: {confidence:.2f}%</h4>
        </div>
        """, unsafe_allow_html=True)
        
        # Display probabilities
        st.write("### Prediction Probabilities")
        prob_df = pd.DataFrame(list(probs.items()), columns=['Species', 'Probability'])
        st.bar_chart(prob_df.set_index('Species'))

with col2:
    st.subheader("Flower Species Info")
    st.write("The three species of Iris flowers:")
    
    species_info = {
        "Setosa": "Iris setosa is a species of Iris, it is one of the three species in the Iris dataset.",
        "Versicolor": "Iris versicolor is also known as the blue flag, harlequin blueflag, larger blue flag, northern blue flag, and poison flag.",
        "Virginica": "Iris virginica is a species of flowering plant in the genus Iris, also known as the Virginia iris."
    }
    
    selected_species = st.selectbox("Select species to learn more:", ["Setosa", "Versicolor", "Virginica"])
    st.info(species_info[selected_species])
    
    # Placeholder for flower images
    st.write("*Note: In a production app, actual images of the flowers would be displayed here.*")

# Footer
st.markdown("---")
st.markdown("Developed for CodeAlpha Data Science Internship")
