import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

class HousePricePredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def create_sample_data(self, n_samples=500):
        """Create synthetic sample data for demonstration"""
        np.random.seed(42)
        
        # Generate realistic housing data
        bedrooms = np.random.randint(1, 6, n_samples)
        bathrooms = np.random.uniform(1, 4.5, n_samples)
        bathrooms = np.round(bathrooms * 2) / 2  # 0.5 increments
        area_sqft = np.random.randint(800, 3000, n_samples)
        garage = np.random.choice([0, 1], n_samples)
        pool = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
        location_score = np.random.randint(1, 11, n_samples)
        
        # Create target price with realistic relationships
        base_price = 50000
        price = (base_price +
                 bedrooms * 15000 +
                 bathrooms * 12000 +
                 area_sqft * 80 +
                 garage * 15000 +
                 pool * 25000 +
                 location_score * 5000 +
                 np.random.normal(0, 30000, n_samples))
        
        # Ensure no negative prices
        price = np.maximum(price, 50000)
        
        data = {
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'area_sqft': area_sqft,
            'garage': garage,
            'pool': pool,
            'location_score': location_score,
            'price': price
        }
        
        df = pd.DataFrame(data)
        return df
    
    def prepare_data(self, df):
        """Prepare data for training"""
        # Separate features and target
        X = df.drop('price', axis=1)
        y = df['price']
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def train(self, X, y, test_size=0.2, use_gradient_boosting=False):
        """Train the model"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Choose model
        if use_gradient_boosting:
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)
        
        metrics = {
            'train_mse': mean_squared_error(y_train, train_pred),
            'test_mse': mean_squared_error(y_test, test_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, train_pred)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, test_pred)),
            'train_mae': mean_absolute_error(y_train, train_pred),
            'test_mae': mean_absolute_error(y_test, test_pred),
            'train_r2': r2_score(y_train, train_pred),
            'test_r2': r2_score(y_test, test_pred),
        }
        
        return metrics
    
    def predict(self, X):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained yet. Please train the model first.")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_feature_importance(self):
        """Get feature importance"""
        if self.model is None:
            return None
        
        importances = self.model.feature_importances_
        return dict(zip(self.feature_names, importances))
    
    def save_model(self, filepath='house_price_model.joblib'):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("No model to save")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath='house_price_model.joblib'):
        """Load a trained model"""
        if not os.path.exists(filepath):
            raise ValueError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']

if __name__ == "__main__":
    # Create predictor
    predictor = HousePricePredictor()
    
    # Create or load data
    print("Creating sample data...")
    df = predictor.create_sample_data(500)
    
    # Prepare data
    X, y = predictor.prepare_data(df)
    
    # Train model
    print("Training model...")
    metrics = predictor.train(X, y, use_gradient_boosting=False)
    
    # Print metrics
    print("\nModel Performance:")
    print(f"Train RMSE: ${metrics['train_rmse']:,.2f}")
    print(f"Test RMSE: ${metrics['test_rmse']:,.2f}")
    print(f"Train R²: {metrics['train_r2']:.4f}")
    print(f"Test R²: {metrics['test_r2']:.4f}")
    
    # Save model
    predictor.save_model()
    print("\nModel saved successfully!")
    
    # Show feature importance
    feature_importance = predictor.get_feature_importance()
    print("\nFeature Importance:")
    for feature, importance in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True):
        print(f"{feature}: {importance:.4f}")

