import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# ---------------------------------------------------------
# 1. Page Configuration & Title
# ---------------------------------------------------------
st.set_page_config(page_title="Uber Demand Predictor", layout="wide")
st.title("🚖 Uber Spatio-Temporal Demand Forecaster")
st.markdown("""
Predicting the volume of ride requests in specific geographic areas at specific times. 
This application preprocesses Uber pickup data, identifies temporal patterns, and compares three predictive models to forecast demand.
""")

# ---------------------------------------------------------
# 2. Data Loading & Preprocessing
# ---------------------------------------------------------
@st.cache_data
def load_and_preprocess_data(filepath="uber_nyc_enriched.csv"):
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        st.error(f"Dataset not found. Please ensure '{filepath}' is in the directory.")
        return None
    
    # Drop rows where target or key features are missing
    df = df.dropna(subset=['borough', 'pickups', 'pickup_dt'])
    
    # Datetime features
    df['pickup_dt'] = pd.to_datetime(df['pickup_dt'])
    df['hour'] = df['pickup_dt'].dt.hour
    df['day_of_week'] = df['pickup_dt'].dt.dayofweek
    df['month'] = df['pickup_dt'].dt.month
    
    # Map holiday Y/N to 1/0
    df['hday'] = df['hday'].map({'Y': 1, 'N': 0})
    
    return df

df = load_and_preprocess_data()

if df is not None:
    # ---------------------------------------------------------
    # 3. Exploratory Data Analysis (EDA) Tabs
    # ---------------------------------------------------------
    st.header("1. Data Exploration")
    tab1, tab2, tab3 = st.tabs(["Dataset Snapshot", "Temporal Patterns", "Spatial Patterns"])
    
    with tab1:
        st.dataframe(df.head(10))
        st.write(f"**Total Records:** {df.shape[0]} | **Date Range:** {df['pickup_dt'].min()} to {df['pickup_dt'].max()}")
        
    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            hourly_demand = df.groupby('hour')['pickups'].mean().reset_index()
            fig1 = px.line(hourly_demand, x='hour', y='pickups', title='Average Pickups by Hour of Day', markers=True)
            st.plotly_chart(fig1, use_container_width=True)
        with col2:
            dow_demand = df.groupby('day_of_week')['pickups'].mean().reset_index()
            # 0=Monday, 6=Sunday
            dow_demand['day_name'] = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            fig2 = px.bar(dow_demand, x='day_name', y='pickups', title='Average Pickups by Day of Week')
            st.plotly_chart(fig2, use_container_width=True)
            
    with tab3:
        borough_demand = df.groupby('borough')['pickups'].sum().reset_index().sort_values(by='pickups', ascending=False)
        fig3 = px.pie(borough_demand, values='pickups', names='borough', title='Total Pickups Distribution by Borough')
        st.plotly_chart(fig3, use_container_width=True)

    # ---------------------------------------------------------
    # 4. Feature Engineering for Machine Learning
    # ---------------------------------------------------------
    # Select features
    features = ['hour', 'day_of_week', 'month', 'temp', 'spd', 'hday', 'borough']
    target = 'pickups'
    
    # One-hot encode categorical variable (borough)
    ml_df = pd.get_dummies(df[features + [target]], columns=['borough'], drop_first=True)
    
    X = ml_df.drop(columns=[target])
    y = ml_df[target]
    
    # Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ---------------------------------------------------------
    # 5. Model Training & Evaluation
    # ---------------------------------------------------------
    st.header("2. Model Training & Evaluation")
    st.write("We compare three models: Linear Regression, Random Forest, and XGBoost using **Root Mean Square Error (RMSE)**.")
    
    @st.cache_resource
    def train_models(X_train, y_train):
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1),
            "XGBoost": XGBRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        }
        trained_models = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            trained_models[name] = model
        return trained_models
        
    with st.spinner('Training models... (This might take a minute)'):
        models = train_models(X_train, y_train)
        
    # Evaluate
    results = []
    for name, model in models.items():
        preds = model.predict(X_test)
        # Calculate RMSE
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        results.append({"Model": name, "RMSE": rmse})
        
    results_df = pd.DataFrame(results).sort_values(by="RMSE")
    
    col3, col4 = st.columns([1, 2])
    with col3:
        st.dataframe(results_df.style.highlight_min(subset=['RMSE'], color='lightgreen'))
        best_model_name = results_df.iloc[0]['Model']
        st.success(f"🏆 Best Model: **{best_model_name}**")
        
    with col4:
        fig4 = px.bar(results_df, x='Model', y='RMSE', text='RMSE', color='Model', 
                      title='Model Performance Comparison (Lower is Better)')
        fig4.update_traces(texttemplate='%{text:.2f}', textposition='outside')
        st.plotly_chart(fig4, use_container_width=True)

    # ---------------------------------------------------------
    # 6. Interactive Prediction Interface
    # ---------------------------------------------------------
    st.header("3. Proactive Positioning (Simulator)")
    st.markdown("Use the best performing model to predict demand based on custom scenarios.")
    
    best_model = models[best_model_name]
    
    st.sidebar.header("Simulation Parameters")
    sim_borough = st.sidebar.selectbox("Borough", df['borough'].unique())
    sim_hour = st.sidebar.slider("Hour of Day", 0, 23, 17) # Default to 5 PM rush hour
    sim_dow = st.sidebar.selectbox("Day of Week", options=[0, 1, 2, 3, 4, 5, 6], 
                                   format_func=lambda x: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][x])
    sim_month = st.sidebar.slider("Month", 1, 12, 6)
    sim_temp = st.sidebar.slider("Temperature (°F)", int(df['temp'].min()), int(df['temp'].max()), 65)
    sim_spd = st.sidebar.slider("Wind Speed (mph)", int(df['spd'].min()), int(df['spd'].max()), 5)
    sim_hday = st.sidebar.radio("Is Holiday?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    
    # Create a prediction dataframe matching the training schema
    input_data = pd.DataFrame(columns=X.columns)
    input_data.loc[0] = 0 # Initialize with zeros
    
    # Fill in user inputs
    input_data['hour'] = sim_hour
    input_data['day_of_week'] = sim_dow
    input_data['month'] = sim_month
    input_data['temp'] = sim_temp
    input_data['spd'] = sim_spd
    input_data['hday'] = sim_hday
    
    # Handle borough one-hot encoding dynamically
    borough_col = f'borough_{sim_borough}'
    if borough_col in input_data.columns:
        input_data[borough_col] = 1
        
    # Predict
    if st.button("Predict Demand Volume"):
        prediction = best_model.predict(input_data)[0]
        st.metric(label=f"Predicted Hourly Pickups for {sim_borough}", value=int(max(0, prediction)))
        if prediction > 1000:
            st.warning("High Demand Expected! Recommend surging drivers to this area.")
        else:
            st.info("Normal/Low Demand Expected.")