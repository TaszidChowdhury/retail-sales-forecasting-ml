"""
Machine learning models for retail sales forecasting.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import json
from typing import Dict, Tuple, Any, List
import warnings
warnings.filterwarnings('ignore')


class SalesForecastModel:
    """Base class for sales forecasting models."""
    
    def __init__(self, model_type: str = 'linear', random_state: int = 42):
        """
        Initialize the forecasting model.
        
        Args:
            model_type: Type of model ('linear', 'rf', 'xgb')
            random_state: Random state for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.is_fitted = False
        
        # Initialize model based on type
        if model_type == 'linear':
            self.model = LinearRegression()
        elif model_type == 'rf':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1
            )
        elif model_type == 'xgb':
            self.model = XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=-1,
                eval_metric='rmse'
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def prepare_features(self, df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """
        Prepare features for training/prediction.
        
        Args:
            df: Input dataframe
            feature_cols: List of feature column names
            
        Returns:
            Prepared feature matrix
        """
        X = df[feature_cols].copy()
        
        # Handle any remaining missing values
        X = X.fillna(0)
        
        # Scale features for linear regression
        if self.model_type == 'linear':
            if not self.is_fitted:
                X_scaled = self.scaler.fit_transform(X)
            else:
                X_scaled = self.scaler.transform(X)
            return X_scaled
        
        return X.values
    
    def train(self, train_df: pd.DataFrame, feature_cols: List[str], 
              target_col: str = 'weekly_sales') -> Dict[str, float]:
        """
        Train the forecasting model.
        
        Args:
            train_df: Training dataframe
            feature_cols: List of feature column names
            target_col: Target column name
            
        Returns:
            Training metrics
        """
        print(f"Training {self.model_type.upper()} model...")
        
        # Prepare features and target
        X_train = self.prepare_features(train_df, feature_cols)
        y_train = train_df[target_col].values
        
        # Store feature columns
        self.feature_columns = feature_cols
        
        # Train model
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        
        # Calculate training metrics
        y_train_pred = self.model.predict(X_train)
        train_metrics = self._calculate_metrics(y_train, y_train_pred, 'train')
        
        print(f"✓ {self.model_type.upper()} model trained successfully")
        print(f"Training R² Score: {train_metrics['train_r2']:.4f}")
        
        return train_metrics
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            df: Input dataframe
            
        Returns:
            Predictions array
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        X = self.prepare_features(df, self.feature_columns)
        predictions = self.model.predict(X)
        
        return predictions
    
    def evaluate(self, df: pd.DataFrame, target_col: str = 'weekly_sales', 
                 prefix: str = 'test') -> Dict[str, float]:
        """
        Evaluate the model on given data.
        
        Args:
            df: Evaluation dataframe
            target_col: Target column name
            prefix: Prefix for metric names
            
        Returns:
            Evaluation metrics
        """
        y_true = df[target_col].values
        y_pred = self.predict(df)
        
        metrics = self._calculate_metrics(y_true, y_pred, prefix)
        
        print(f"{prefix.capitalize()} Evaluation:")
        print(f"  MAE: {metrics[f'{prefix}_mae']:.2f}")
        print(f"  RMSE: {metrics[f'{prefix}_rmse']:.2f}")
        print(f"  R² Score: {metrics[f'{prefix}_r2']:.4f}")
        
        return metrics
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                          prefix: str) -> Dict[str, float]:
        """Calculate regression metrics."""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100
        
        return {
            f'{prefix}_mae': mae,
            f'{prefix}_rmse': rmse,
            f'{prefix}_r2': r2,
            f'{prefix}_mape': mape
        }
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the trained model.
        
        Returns:
            DataFrame with feature importance
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before getting feature importance")
        
        if self.model_type == 'linear':
            # For linear regression, use absolute coefficients
            importance = np.abs(self.model.coef_)
        elif self.model_type in ['rf', 'xgb']:
            # For tree-based models, use feature_importances_
            importance = self.model.feature_importances_
        else:
            raise ValueError(f"Feature importance not supported for {self.model_type}")
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Normalize importance to sum to 1
        importance_df['importance_normalized'] = (
            importance_df['importance'] / importance_df['importance'].sum()
        )
        
        return importance_df
    
    def save_model(self, filepath: str):
        """Save the trained model to disk."""
        if not self.is_fitted:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'model_type': self.model_type,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model from disk."""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.model_type = model_data['model_type']
        self.is_fitted = model_data['is_fitted']
        
        print(f"✓ Model loaded from {filepath}")


class ModelComparison:
    """Compare multiple forecasting models."""
    
    def __init__(self, models: List[str] = ['linear', 'rf', 'xgb'], 
                 random_state: int = 42):
        """
        Initialize model comparison.
        
        Args:
            models: List of model types to compare
            random_state: Random state for reproducibility
        """
        self.models = {}
        self.results = {}
        self.random_state = random_state
        
        # Initialize models
        for model_type in models:
            self.models[model_type] = SalesForecastModel(
                model_type=model_type, 
                random_state=random_state
            )
    
    def train_all_models(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                        feature_cols: List[str], target_col: str = 'weekly_sales'):
        """
        Train and evaluate all models.
        
        Args:
            train_df: Training dataframe
            val_df: Validation dataframe
            feature_cols: List of feature column names
            target_col: Target column name
        """
        print("=== Training All Models ===")
        
        for model_type, model in self.models.items():
            print(f"\n--- {model_type.upper()} Model ---")
            
            # Train model
            train_metrics = model.train(train_df, feature_cols, target_col)
            
            # Evaluate on validation set
            val_metrics = model.evaluate(val_df, target_col, 'val')
            
            # Store results
            self.results[model_type] = {**train_metrics, **val_metrics}
            
            print(f"✓ {model_type.upper()} model completed")
        
        print("\n=== Training Complete ===")
    
    def evaluate_test_set(self, test_df: pd.DataFrame, 
                         target_col: str = 'weekly_sales'):
        """
        Evaluate all models on test set.
        
        Args:
            test_df: Test dataframe
            target_col: Target column name
        """
        print("\n=== Test Set Evaluation ===")
        
        for model_type, model in self.models.items():
            print(f"\n--- {model_type.upper()} Test Results ---")
            test_metrics = model.evaluate(test_df, target_col, 'test')
            
            # Add test metrics to results
            self.results[model_type].update(test_metrics)
    
    def get_comparison_summary(self) -> pd.DataFrame:
        """
        Get comparison summary of all models.
        
        Returns:
            DataFrame with model comparison
        """
        summary_data = []
        
        for model_type, metrics in self.results.items():
            summary_data.append({
                'model': model_type.upper(),
                'train_r2': metrics.get('train_r2', 0),
                'val_r2': metrics.get('val_r2', 0),
                'test_r2': metrics.get('test_r2', 0),
                'train_rmse': metrics.get('train_rmse', 0),
                'val_rmse': metrics.get('val_rmse', 0),
                'test_rmse': metrics.get('test_rmse', 0),
                'test_mae': metrics.get('test_mae', 0),
                'test_mape': metrics.get('test_mape', 0)
            })
        
        summary_df = pd.DataFrame(summary_data)
        return summary_df
    
    def save_results(self, filepath: str):
        """Save comparison results to JSON."""
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"✓ Results saved to {filepath}")
    
    def get_best_model(self, metric: str = 'val_r2') -> Tuple[str, SalesForecastModel]:
        """
        Get the best performing model based on specified metric.
        
        Args:
            metric: Metric to use for selection
            
        Returns:
            Tuple of (model_type, model_instance)
        """
        if not self.results:
            raise ValueError("No models have been trained yet")
        
        # For R² score, higher is better; for error metrics, lower is better
        reverse = 'r2' in metric.lower()
        
        best_model_type = max(
            self.results.keys(),
            key=lambda x: self.results[x].get(metric, 0 if reverse else float('inf'))
        )
        
        return best_model_type, self.models[best_model_type]


def main():
    """Main modeling pipeline."""
    print("Loading processed data...")
    
    # Load data
    train_df = pd.read_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/processed/train.csv')
    val_df = pd.read_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/processed/val.csv')
    test_df = pd.read_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/processed/test.csv')
    feature_cols = pd.read_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/processed/feature_columns.csv')['feature'].tolist()
    
    print(f"Data loaded: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(f"Features: {len(feature_cols)}")
    
    # Initialize model comparison
    comparison = ModelComparison(models=['linear', 'rf', 'xgb'])
    
    # Train all models
    comparison.train_all_models(train_df, val_df, feature_cols)
    
    # Evaluate on test set
    comparison.evaluate_test_set(test_df)
    
    # Get comparison summary
    summary_df = comparison.get_comparison_summary()
    print("\n=== Model Comparison Summary ===")
    print(summary_df.round(4))
    
    # Save results
    comparison.save_results('/Users/taszidc/Desktop/retail-sales-forecasting-ml/reports/metrics/model_metrics.json')
    summary_df.to_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/reports/metrics/model_comparison.csv', index=False)
    
    # Get best model and save feature importance
    best_model_type, best_model = comparison.get_best_model('val_r2')
    print(f"\n✓ Best model: {best_model_type.upper()}")
    
    # Save feature importance
    importance_df = best_model.get_feature_importance()
    importance_df.to_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/reports/metrics/feature_importance.csv', index=False)
    print(f"✓ Feature importance saved")
    
    # Save best model
    best_model.save_model(f'/Users/taszidc/Desktop/retail-sales-forecasting-ml/reports/metrics/best_model_{best_model_type}.joblib')
    
    print(f"\n✓ Modeling pipeline completed successfully!")


if __name__ == "__main__":
    main()
