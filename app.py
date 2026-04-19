import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from model import HousePricePredictor
import os

# Page configuration
st.set_page_config(
    page_title="🏠 House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    .feature-importance {
        margin-top: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🏠 House Price Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-powered property valuation using machine learning</p>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.header("📊 Navigation")
    page = st.sidebar.selectbox("Choose a page", ["🏡 Predict Price", "📈 Training & Analytics"])
    
    if page == "🏡 Predict Price":
        predict_page()
    else:
        analytics_page()

def predict_page():
    """Main prediction page"""
    
    # Initialize predictor
    predictor = HousePricePredictor()
    
    # Load or train model
    model_exists = os.path.exists('house_price_model.joblib')
    
    if not model_exists:
        st.info("🔄 No trained model found. Training a new model with sample data...")
        with st.spinner("Training model..."):
            predictor.create_sample_data(500).to_csv('house_data.csv', index=False)
            df = predictor.create_sample_data(500)
            X, y = predictor.prepare_data(df)
            metrics = predictor.train(X, y)
            predictor.save_model()
        
        st.success("✅ Model trained successfully!")
        st.cache_data.clear()
    
    # Try to load model
    try:
        predictor.load_model()
    except:
        st.error("⚠️ Could not load model. Please train a new one first.")
        return
    
    st.sidebar.markdown("### 🏠 Property Details")
    
    # Input form
    st.subheader("Enter Property Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        bedrooms = st.number_input("🛏️ Number of Bedrooms", min_value=1, max_value=5, value=3)
        bathrooms = st.number_input("🚿 Number of Bathrooms", min_value=1.0, max_value=4.5, value=2.0, step=0.5)
        area_sqft = st.number_input("📐 Area (sq ft)", min_value=500, max_value=5000, value=1500, step=100)
    
    with col2:
        garage = st.selectbox("🚗 Garage", options=[("Yes", 1), ("No", 0)], format_func=lambda x: x[0])[1]
        pool = st.selectbox("🏊 Pool", options=[("Yes", 1), ("No", 0)], format_func=lambda x: x[0])[1]
        location_score = st.slider("⭐ Location Score", min_value=1, max_value=10, value=6, 
                                     help="Higher score means better neighborhood")
    
    # Predict button
    if st.button("🔮 Predict Price", type="primary", use_container_width=True):
        # Prepare input data
        input_data = pd.DataFrame({
            'bedrooms': [bedrooms],
            'bathrooms': [bathrooms],
            'area_sqft': [area_sqft],
            'garage': [garage],
            'pool': [pool],
            'location_score': [location_score]
        })
        
        # Make prediction
        prediction = predictor.predict(input_data)[0]
        
        # Display prediction
        st.markdown("---")
        st.markdown(f"""
        <div class="prediction-box">
            <h2 style="margin: 0;">Predicted House Price</h2>
            <h1 style="font-size: 3rem; margin: 0.5rem 0;">${prediction:,.2f}</h1>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature importance visualization
        st.subheader("📊 How Your Features Affect the Price")
        importance = predictor.get_feature_importance()
        
        fig = px.bar(
            x=list(importance.keys()),
            y=list(importance.values()),
            labels={'x': 'Feature', 'y': 'Importance'},
            color=list(importance.values()),
            color_continuous_scale='Viridis'
        )
        fig.update_layout(
            showlegend=False,
            height=400,
            xaxis_title="Features",
            yaxis_title="Importance Score"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Sample data download
    if st.sidebar.button("📥 Download Sample Dataset"):
        sample_data = predictor.create_sample_data(500)
        csv = sample_data.to_csv(index=False)
        st.sidebar.download_button(
            label="Download CSV",
            data=csv,
            file_name="house_sample_data.csv",
            mime="text/csv"
        )

def analytics_page():
    """Analytics and training page"""
    
    st.subheader("📊 Model Training & Analytics")
    
    # Sidebar options
    st.sidebar.subheader("🔧 Training Options")
    n_samples = st.sidebar.slider("Number of Samples", min_value=100, max_value=1000, value=500)
    model_type = st.sidebar.selectbox("Model Type", ["Random Forest", "Gradient Boosting"])
    
    # Load existing data if available
    df = None
    if os.path.exists('house_data.csv'):
        st.success("✅ Found existing data file")
        df = pd.read_csv('house_data.csv')
        st.session_state['df'] = df
    else:
        st.info("📝 No data file found. You can train with synthetic data.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🎯 Train New Model", type="primary", use_container_width=True):
            predictor = HousePricePredictor()
            
            with st.spinner("🔄 Training model..."):
                df = predictor.create_sample_data(n_samples)
                df.to_csv('house_data.csv', index=False)
                X, y = predictor.prepare_data(df)
                metrics = predictor.train(X, y, use_gradient_boosting=(model_type=="Gradient Boosting"))
                predictor.save_model()
            
            st.session_state['metrics'] = metrics
            st.session_state['df'] = df
            st.success("✅ Model trained successfully!")
    
    with col2:
        if st.button("📤 Upload Your Data", use_container_width=True):
            st.info("Upload CSV file with columns: bedrooms, bathrooms, area_sqft, garage, pool, location_score, price")
    
    # Display metrics if available
    if 'metrics' in st.session_state:
        st.markdown("---")
        st.subheader("📈 Model Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        metrics = st.session_state['metrics']
        
        with col1:
            st.metric("Train RMSE", f"${metrics['train_rmse']:,.2f}")
        with col2:
            st.metric("Test RMSE", f"${metrics['test_rmse']:,.2f}")
        with col3:
            st.metric("Train R²", f"{metrics['train_r2']:.4f}")
        with col4:
            st.metric("Test R²", f"{metrics['test_r2']:.4f}")
    
    # Data visualization
    if 'df' in st.session_state and st.session_state['df'] is not None and df is not None:
        viz_df = st.session_state['df']
        
        st.markdown("---")
        st.subheader("📊 Data Visualizations")
        
        tab1, tab2, tab3 = st.tabs(["📉 Price Distribution", "🔗 Feature Correlations", "📈 Feature vs Price"])
        
        with tab1:
            fig = px.histogram(viz_df, x='price', nbins=30, 
                              title='Price Distribution',
                              labels={'price': 'Price ($)', 'count': 'Count'},
                              color_discrete_sequence=['#667eea'])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            corr_matrix = viz_df.drop('price', axis=1).corr()
            fig = px.imshow(corr_matrix, 
                           labels=dict(color="Correlation"),
                           color_continuous_scale='RdBu',
                           aspect="auto")
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            feature = st.selectbox("Select Feature", viz_df.columns[:-1])
            fig = px.scatter(viz_df, x=feature, y='price',
                           title=f'{feature} vs Price',
                           trendline="ols",
                           labels={'price': 'Price ($)'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Raw data
        with st.expander("📋 View Raw Data"):
            st.dataframe(viz_df, use_container_width=True)

if __name__ == "__main__":
    main()

