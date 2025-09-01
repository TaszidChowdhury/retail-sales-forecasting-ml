"""
Model interpretability and explainability using SHAP and feature importance analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class ModelInterpreter:
    """Interpret and explain model predictions using various techniques."""
    
    def __init__(self, model_path: str, model_type: str):
        """
        Initialize model interpreter.
        
        Args:
            model_path: Path to saved model file
            model_type: Type of model ('linear', 'rf', 'xgb')
        """
        self.model_path = model_path
        self.model_type = model_type
        self.model_data = None
        self.explainer = None
        
        # Load model
        self.load_model()
    
    def load_model(self):
        """Load the trained model."""
        self.model_data = joblib.load(self.model_path)
        print(f"✓ Loaded {self.model_type.upper()} model from {self.model_path}")
    
    def create_shap_explainer(self, X_background: pd.DataFrame, max_samples: int = 100):
        """
        Create SHAP explainer for the model.
        
        Args:
            X_background: Background dataset for SHAP
            max_samples: Maximum samples to use for background
        """
        # Prepare background data
        if len(X_background) > max_samples:
            X_background = X_background.sample(max_samples, random_state=42)
        
        # Get model and feature columns
        model = self.model_data['model']
        feature_cols = self.model_data['feature_columns']
        
        # Prepare features
        X_bg = X_background[feature_cols].fillna(0)
        
        # Ensure all columns are numeric
        for col in X_bg.columns:
            X_bg[col] = pd.to_numeric(X_bg[col], errors='coerce')
        X_bg = X_bg.fillna(0)
        
        if self.model_type == 'linear':
            # For linear models, scale the background data
            scaler = self.model_data['scaler']
            X_bg_scaled = scaler.transform(X_bg)
            self.explainer = shap.LinearExplainer(model, X_bg_scaled)
        elif self.model_type in ['rf', 'xgb']:
            # For tree-based models, ensure float64 dtype
            X_bg_array = X_bg.astype(np.float64).values
            self.explainer = shap.TreeExplainer(model, X_bg_array)
        
        print(f"✓ Created SHAP explainer for {self.model_type.upper()} model")
    
    def get_shap_values(self, X_explain: pd.DataFrame) -> np.ndarray:
        """
        Get SHAP values for given samples.
        
        Args:
            X_explain: Data to explain
            
        Returns:
            SHAP values array
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not created. Call create_shap_explainer first.")
        
        # Prepare features
        feature_cols = self.model_data['feature_columns']
        X_exp = X_explain[feature_cols].fillna(0)
        
        # Ensure all columns are numeric
        for col in X_exp.columns:
            X_exp[col] = pd.to_numeric(X_exp[col], errors='coerce')
        X_exp = X_exp.fillna(0)
        
        if self.model_type == 'linear':
            # Scale features for linear model
            scaler = self.model_data['scaler']
            X_exp_scaled = scaler.transform(X_exp)
            shap_values = self.explainer.shap_values(X_exp_scaled)
        else:
            X_exp_array = X_exp.astype(np.float64).values
            shap_values = self.explainer.shap_values(X_exp_array)
        
        return shap_values
    
    def plot_feature_importance(self, save_path: Optional[str] = None, 
                              top_n: int = 20) -> plt.Figure:
        """
        Plot feature importance from the model.
        
        Args:
            save_path: Path to save plot
            top_n: Number of top features to show
            
        Returns:
            Matplotlib figure
        """
        # Get feature importance
        model = self.model_data['model']
        feature_cols = self.model_data['feature_columns']
        
        if self.model_type == 'linear':
            importance = np.abs(model.coef_)
        else:
            importance = model.feature_importances_
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': importance
        }).sort_values('importance', ascending=True).tail(top_n)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
        
        bars = ax.barh(range(len(importance_df)), importance_df['importance'])
        ax.set_yticks(range(len(importance_df)))
        ax.set_yticklabels(importance_df['feature'])
        ax.set_xlabel('Feature Importance')
        ax.set_title(f'{self.model_type.upper()} Model - Feature Importance (Top {top_n})')
        
        # Color bars
        colors = plt.cm.viridis(np.linspace(0, 1, len(bars)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Feature importance plot saved to {save_path}")
        
        return fig
    
    def plot_shap_summary(self, X_explain: pd.DataFrame, save_path: Optional[str] = None,
                         max_display: int = 20) -> plt.Figure:
        """
        Create SHAP summary plot.
        
        Args:
            X_explain: Data to explain
            save_path: Path to save plot
            max_display: Maximum features to display
            
        Returns:
            Matplotlib figure
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not created. Call create_shap_explainer first.")
        
        # Get SHAP values
        shap_values = self.get_shap_values(X_explain)
        feature_cols = self.model_data['feature_columns']
        
        # Prepare feature data
        X_display = X_explain[feature_cols].fillna(0)
        
        # Create plot
        plt.figure(figsize=(10, max(6, max_display * 0.3)))
        shap.summary_plot(shap_values, X_display, max_display=max_display, show=False)
        plt.title(f'{self.model_type.upper()} Model - SHAP Summary Plot')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ SHAP summary plot saved to {save_path}")
        
        return plt.gcf()
    
    def plot_shap_waterfall(self, X_explain: pd.DataFrame, sample_idx: int = 0,
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Create SHAP waterfall plot for a single prediction.
        
        Args:
            X_explain: Data to explain
            sample_idx: Index of sample to explain
            save_path: Path to save plot
            
        Returns:
            Matplotlib figure
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not created. Call create_shap_explainer first.")
        
        # Get SHAP values for single sample
        shap_values = self.get_shap_values(X_explain.iloc[sample_idx:sample_idx+1])
        feature_cols = self.model_data['feature_columns']
        
        # Create explanation object
        if self.model_type == 'linear':
            expected_value = self.explainer.expected_value
        else:
            expected_value = self.explainer.expected_value[0] if isinstance(self.explainer.expected_value, np.ndarray) else self.explainer.expected_value
        
        # Create waterfall plot
        plt.figure(figsize=(10, 8))
        
        # Get feature values for the sample
        feature_values = X_explain.iloc[sample_idx][feature_cols].fillna(0)
        
        # Create explanation object for waterfall
        explanation = shap.Explanation(
            values=shap_values[0],
            base_values=expected_value,
            data=feature_values.values,
            feature_names=feature_cols
        )
        
        shap.waterfall_plot(explanation, show=False)
        plt.title(f'{self.model_type.upper()} Model - SHAP Waterfall (Sample {sample_idx})')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ SHAP waterfall plot saved to {save_path}")
        
        return plt.gcf()
    
    def analyze_feature_interactions(self, X_explain: pd.DataFrame, 
                                   feature1: str, feature2: str,
                                   save_path: Optional[str] = None) -> plt.Figure:
        """
        Analyze interaction between two features.
        
        Args:
            X_explain: Data to explain
            feature1: First feature name
            feature2: Second feature name
            save_path: Path to save plot
            
        Returns:
            Matplotlib figure
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not created. Call create_shap_explainer first.")
        
        # Get SHAP values
        shap_values = self.get_shap_values(X_explain)
        feature_cols = self.model_data['feature_columns']
        
        # Get feature indices
        try:
            feat1_idx = feature_cols.index(feature1)
            feat2_idx = feature_cols.index(feature2)
        except ValueError as e:
            raise ValueError(f"Feature not found: {e}")
        
        # Create interaction plot
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: SHAP values vs feature1 colored by feature2
        X_display = X_explain[feature_cols].fillna(0)
        
        scatter = axes[0].scatter(
            X_display[feature1], 
            shap_values[:, feat1_idx],
            c=X_display[feature2],
            alpha=0.6,
            cmap='viridis'
        )
        axes[0].set_xlabel(feature1)
        axes[0].set_ylabel(f'SHAP value for {feature1}')
        axes[0].set_title(f'SHAP values for {feature1} (colored by {feature2})')
        plt.colorbar(scatter, ax=axes[0], label=feature2)
        
        # Plot 2: SHAP values vs feature2 colored by feature1
        scatter2 = axes[1].scatter(
            X_display[feature2], 
            shap_values[:, feat2_idx],
            c=X_display[feature1],
            alpha=0.6,
            cmap='plasma'
        )
        axes[1].set_xlabel(feature2)
        axes[1].set_ylabel(f'SHAP value for {feature2}')
        axes[1].set_title(f'SHAP values for {feature2} (colored by {feature1})')
        plt.colorbar(scatter2, ax=axes[1], label=feature1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Feature interaction plot saved to {save_path}")
        
        return fig
    
    def generate_interpretation_report(self, X_train: pd.DataFrame, X_test: pd.DataFrame,
                                     output_dir: str = 'reports/plots'):
        """
        Generate comprehensive interpretation report.
        
        Args:
            X_train: Training data for SHAP background
            X_test: Test data to explain
            output_dir: Directory to save plots
        """
        print(f"🔍 Generating interpretation report for {self.model_type.upper()} model...")
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Create SHAP explainer
        print("Creating SHAP explainer...")
        self.create_shap_explainer(X_train, max_samples=100)
        
        # 1. Feature Importance Plot
        print("Creating feature importance plot...")
        self.plot_feature_importance(
            save_path=f'{output_dir}/{self.model_type}_feature_importance.png'
        )
        plt.close()
        
        # 2. SHAP Summary Plot
        print("Creating SHAP summary plot...")
        self.plot_shap_summary(
            X_test.sample(min(500, len(X_test)), random_state=42),
            save_path=f'{output_dir}/{self.model_type}_shap_summary.png'
        )
        plt.close()
        
        # 3. SHAP Waterfall for a few samples
        print("Creating SHAP waterfall plots...")
        for i in range(min(3, len(X_test))):
            self.plot_shap_waterfall(
                X_test, 
                sample_idx=i,
                save_path=f'{output_dir}/{self.model_type}_shap_waterfall_sample_{i}.png'
            )
            plt.close()
        
        # 4. Feature interactions for key features
        print("Creating feature interaction plots...")
        feature_cols = self.model_data['feature_columns']
        
        # Get top features for interaction analysis
        model = self.model_data['model']
        if self.model_type == 'linear':
            importance = np.abs(model.coef_)
        else:
            importance = model.feature_importances_
        
        top_features = [feature_cols[i] for i in np.argsort(importance)[-5:]]
        
        # Create interaction plots for top feature pairs
        for i, feat1 in enumerate(top_features[:3]):
            for feat2 in top_features[i+1:i+2]:  # Limit to avoid too many plots
                try:
                    self.analyze_feature_interactions(
                        X_test.sample(min(300, len(X_test)), random_state=42),
                        feat1, feat2,
                        save_path=f'{output_dir}/{self.model_type}_interaction_{feat1}_{feat2}.png'
                    )
                    plt.close()
                except Exception as e:
                    print(f"Warning: Could not create interaction plot for {feat1} vs {feat2}: {e}")
        
        print(f"✅ Interpretation report completed! Plots saved to {output_dir}")


def main():
    """Generate interpretation reports for all models."""
    
    # Load test data
    test_df = pd.read_csv('data/processed/test.csv')
    train_df = pd.read_csv('data/processed/train.csv')
    
    # Model files (assuming they exist from previous training)
    models = {
        'xgb': 'reports/metrics/best_model_xgb.joblib',
        'rf': 'reports/metrics/model_rf_seed42.joblib',
        'linear': 'reports/metrics/model_linear_seed42.joblib'
    }
    
    for model_type, model_path in models.items():
        if Path(model_path).exists():
            print(f"\\n=== Interpreting {model_type.upper()} Model ===")
            
            interpreter = ModelInterpreter(model_path, model_type)
            interpreter.generate_interpretation_report(train_df, test_df)
        else:
            print(f"Model file not found: {model_path}")


if __name__ == "__main__":
    main()
