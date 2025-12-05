import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# -------------------------------------------------------
# Load data (cached)
# -------------------------------------------------------
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = iris.target
    return df, iris.target_names

# -------------------------------------------------------
# Page Title
# -------------------------------------------------------
st.title("🌸 Iris Flower Species Predictor")
st.write("Use the sliders below to predict the flower species using a RandomForest model.")

# -------------------------------------------------------
# Load and prepare data
# -------------------------------------------------------
df, target_name = load_data()

X = df.iloc[:, :-1]
y = df["species"]

# Train the RandomForest model
model = RandomForestClassifier()
model.fit(X, y)

# -------------------------------------------------------
# Store test samples
# -------------------------------------------------------
if "df" not in st.session_state:
    st.session_state.df = pd.DataFrame({
        'sepal length (cm)': [],
        'sepal width (cm)': [],
        'petal length (cm)': [],
        'petal width (cm)': [],
        'predicted species': []
    })

# -------------------------------------------------------
# User Input Form
# -------------------------------------------------------
st.subheader("Enter values for the input features:")

with st.form("add_row_form"):
    sepal_length = st.slider(
        "Sepal length", 
        float(df['sepal length (cm)'].min()),
        float(df['sepal length (cm)'].max())
    )

    sepal_width = st.slider(
        "Sepal width",
        float(df['sepal width (cm)'].min()),
        float(df['sepal width (cm)'].max())
    )

    petal_length = st.slider(
        "Petal length",
        float(df['petal length (cm)'].min()),
        float(df['petal length (cm)'].max())
    )

    petal_width = st.slider(
        "Petal width",
        float(df['petal width (cm)'].min()),
        float(df['petal width (cm)'].max())
    )

    submitted = st.form_submit_button("Predict")

    if submitted:
        input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
        prediction = model.predict(input_data)
        predicted_species = target_name[prediction[0]]

        new_row = pd.DataFrame([{
            'sepal length (cm)': sepal_length,
            'sepal width (cm)': sepal_width,
            'petal length (cm)': petal_length,
            'petal width (cm)': petal_width,
            'predicted species': predicted_species
        }])

        st.session_state.df = pd.concat(
            [st.session_state.df, new_row],
            ignore_index=True
        )

        st.success(f"🌼 Prediction: **{predicted_species}**")

# -------------------------------------------------------
# Display results table
# -------------------------------------------------------
st.subheader("Predicted species for tested samples:")
st.dataframe(st.session_state.df)
