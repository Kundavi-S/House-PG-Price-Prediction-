# 🏠 House Price Prediction Project

A beautiful and interactive machine learning application for predicting house prices using Random Forest and Gradient Boosting algorithms.

## ✨ Features

- 🤖 **AI-Powered Predictions**: Trained on synthetic housing data with realistic features
- 📊 **Interactive Visualizations**: Beautiful charts and graphs using Plotly
- 🎨 **Modern UI**: Clean, professional Streamlit interface
- 📈 **Performance Analytics**: Model performance metrics and feature importance
- 💾 **Model Persistence**: Save and load trained models
- 📥 **Data Export**: Download sample datasets

## 🚀 Quick Start

### Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Application

Simply run:

```bash
streamlit run app.py
```

The application will automatically open in your default browser.

## 📋 Project Structure

```
house-price-prediction/
│
├── app.py              # Streamlit web application
├── model.py            # Machine learning model and training logic
├── requirements.txt    # Python dependencies
├── README.md          # This file
│
├── house_price_model.joblib  # Saved model (generated after training)
└── house_data.csv     # Sample dataset (generated after training)
```

## 🏡 How It Works

### 1. Predict Price Page

Enter property details:
- **Bedrooms**: Number of bedrooms (1-5)
- **Bathrooms**: Number of bathrooms (0.5 increments)
- **Area**: Square footage of the property
- **Garage**: Has a garage (Yes/No)
- **Pool**: Has a pool (Yes/No)
- **Location Score**: Neighborhood quality (1-10)

Click "Predict Price" to get an AI-powered price estimate along with feature importance visualization.

### 2. Training & Analytics Page

- **Train New Model**: Create and train a model with customizable parameters
- **Model Selection**: Choose between Random Forest and Gradient Boosting
- **Performance Metrics**: View RMSE, MAE, and R² scores
- **Data Visualizations**: 
  - Price distribution histograms
  - Feature correlation heatmaps
  - Feature vs Price scatter plots

## 🧠 Model Architecture

### Algorithms Used

1. **Random Forest Regressor**: Default model, fast and robust
2. **Gradient Boosting Regressor**: Alternative with high accuracy

### Features

The model considers:
- Number of bedrooms
- Number of bathrooms
- Total square footage
- Garage availability
- Pool availability
- Location/neighborhood score

## 📊 Sample Data

The application generates synthetic but realistic housing data with:
- Realistic price relationships
- Proper feature distributions
- Statistical noise for model robustness

## 🛠️ Development

### Training Your Own Model

```python
from model import HousePricePredictor

# Create predictor
predictor = HousePricePredictor()

# Generate sample data
df = predictor.create_sample_data(500)

# Prepare data
X, y = predictor.prepare_data(df)

# Train
metrics = predictor.train(X, y)

# Save model
predictor.save_model('my_model.joblib')
```

### Loading and Using Trained Models

```python
from model import HousePricePredictor
import pandas as pd

# Initialize
predictor = HousePricePredictor()

# Load trained model
predictor.load_model('house_price_model.joblib')

# Predict
input_data = pd.DataFrame({
    'bedrooms': [3],
    'bathrooms': [2.5],
    'area_sqft': [2000],
    'garage': [1],
    'pool': [0],
    'location_score': [7]
})

prediction = predictor.predict(input_data)
print(f"Predicted price: ${prediction[0]:,.2f}")
```

## 📦 Dependencies

- **streamlit**: Web application framework
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **plotly**: Interactive visualizations
- **joblib**: Model serialization

## 🎯 Future Enhancements

- [ ] Real dataset integration
- [ ] More advanced features (crime rates, schools, etc.)
- [ ] Model comparison dashboard
- [ ] Export predictions to CSV
- [ ] Model versioning
- [ ] Hyperparameter tuning interface

## 📝 License

This project is open source and available for educational purposes.

## 👨‍💻 Author

Built with ❤️ for data science enthusiasts

---

**Enjoy predicting house prices!** 🏡💰

