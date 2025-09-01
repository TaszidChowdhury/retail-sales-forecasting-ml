"""
CLI entry point for training retail sales forecasting models.
Usage: python -m src.train --model <linreg|rf|xgb> --seed 42
"""

import click
import pandas as pd
import numpy as np
from pathlib import Path
import json
import sys
import os

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import SalesForecastModel
from preprocessing import SalesDataPreprocessor


@click.command()
@click.option('--model', 
              type=click.Choice(['linreg', 'rf', 'xgb'], case_sensitive=False),
              default='xgb',
              help='Model type to train (linreg, rf, xgb)')
@click.option('--seed', 
              type=int, 
              default=42,
              help='Random seed for reproducibility')
@click.option('--data-dir', 
              type=click.Path(exists=True),
              default='data/processed',
              help='Directory containing processed data files')
@click.option('--output-dir',
              type=click.Path(),
              default='reports/metrics',
              help='Directory to save model outputs')
@click.option('--reprocess',
              is_flag=True,
              help='Reprocess data from raw files')
def train_model(model, seed, data_dir, output_dir, reprocess):
    """Train a retail sales forecasting model."""
    
    click.echo(f"🚀 Training {model.upper()} model with seed {seed}")
    
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Map model names
    model_mapping = {
        'linreg': 'linear',
        'rf': 'rf',
        'xgb': 'xgb'
    }
    model_type = model_mapping[model.lower()]
    
    try:
        # Reprocess data if requested
        if reprocess:
            click.echo("🔄 Reprocessing data...")
            reprocess_data()
        
        # Load processed data
        click.echo("📊 Loading processed data...")
        train_df = pd.read_csv(f'{data_dir}/train.csv')
        val_df = pd.read_csv(f'{data_dir}/val.csv')
        test_df = pd.read_csv(f'{data_dir}/test.csv')
        feature_cols = pd.read_csv(f'{data_dir}/feature_columns.csv')['feature'].tolist()
        
        click.echo(f"   Train: {len(train_df)} samples")
        click.echo(f"   Val: {len(val_df)} samples")
        click.echo(f"   Test: {len(test_df)} samples")
        click.echo(f"   Features: {len(feature_cols)}")
        
        # Initialize and train model
        click.echo(f"🤖 Training {model_type.upper()} model...")
        forecast_model = SalesForecastModel(model_type=model_type, random_state=seed)
        
        # Train model
        train_metrics = forecast_model.train(train_df, feature_cols)
        
        # Evaluate on validation set
        click.echo("📈 Evaluating on validation set...")
        val_metrics = forecast_model.evaluate(val_df, prefix='val')
        
        # Evaluate on test set
        click.echo("🎯 Evaluating on test set...")
        test_metrics = forecast_model.evaluate(test_df, prefix='test')
        
        # Combine all metrics
        all_metrics = {**train_metrics, **val_metrics, **test_metrics}
        all_metrics['model_type'] = model_type
        all_metrics['seed'] = seed
        
        # Save metrics to JSON
        metrics_file = f'{output_dir}/metrics_{model_type}_seed{seed}.json'
        with open(metrics_file, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        click.echo(f"✅ Metrics saved to {metrics_file}")
        
        # Get and save feature importance
        click.echo("🔍 Calculating feature importance...")
        importance_df = forecast_model.get_feature_importance()
        
        # Save feature importance to CSV
        importance_file = f'{output_dir}/feature_importance_{model_type}_seed{seed}.csv'
        importance_df.to_csv(importance_file, index=False)
        click.echo(f"✅ Feature importance saved to {importance_file}")
        
        # Display top 10 most important features
        click.echo("\\n🏆 Top 10 Most Important Features:")
        for idx, row in importance_df.head(10).iterrows():
            click.echo(f"   {idx+1:2d}. {row['feature']:<25} {row['importance_normalized']:.4f}")
        
        # Save trained model
        model_file = f'{output_dir}/model_{model_type}_seed{seed}.joblib'
        forecast_model.save_model(model_file)
        click.echo(f"✅ Model saved to {model_file}")
        
        # Print summary
        click.echo("\\n📊 Model Performance Summary:")
        click.echo(f"   Model Type: {model_type.upper()}")
        click.echo(f"   Train R²: {all_metrics['train_r2']:.4f}")
        click.echo(f"   Val R²: {all_metrics['val_r2']:.4f}")
        click.echo(f"   Test R²: {all_metrics['test_r2']:.4f}")
        click.echo(f"   Test RMSE: {all_metrics['test_rmse']:.2f}")
        click.echo(f"   Test MAE: {all_metrics['test_mae']:.2f}")
        click.echo(f"   Test MAPE: {all_metrics['test_mape']:.2f}%")
        
        click.echo(f"\\n🎉 Training completed successfully!")
        
    except Exception as e:
        click.echo(f"❌ Error during training: {str(e)}", err=True)
        sys.exit(1)


def reprocess_data():
    """Reprocess data from raw files."""
    from data_generator import RetailSalesDataGenerator
    
    # Generate fresh data
    generator = RetailSalesDataGenerator(seed=42)
    df = generator.generate_sales_data()
    
    # Save raw data
    df.to_csv('data/raw/retail_sales_raw.csv', index=False)
    generator.store_info.to_csv('data/raw/store_info.csv', index=False)
    
    # Process data
    preprocessor = SalesDataPreprocessor()
    df_processed = preprocessor.prepare_features(df)
    
    # Split data
    train_df, val_df, test_df = preprocessor.split_data(df_processed)
    
    # Get feature columns
    feature_cols = preprocessor.get_feature_columns(df_processed)
    
    # Save processed data
    df_processed.to_csv('data/processed/sales_features.csv', index=False)
    train_df.to_csv('data/processed/train.csv', index=False)
    val_df.to_csv('data/processed/val.csv', index=False)
    test_df.to_csv('data/processed/test.csv', index=False)
    
    # Save feature list
    pd.DataFrame({'feature': feature_cols}).to_csv('data/processed/feature_columns.csv', index=False)


@click.command()
@click.option('--data-dir', 
              type=click.Path(exists=True),
              default='data/processed',
              help='Directory containing processed data files')
@click.option('--output-dir',
              type=click.Path(),
              default='reports/metrics',
              help='Directory to save comparison outputs')
@click.option('--seed', 
              type=int, 
              default=42,
              help='Random seed for reproducibility')
def compare_models(data_dir, output_dir, seed):
    """Compare all available models."""
    
    click.echo("🔬 Comparing all models...")
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    from models import ModelComparison
    
    try:
        # Load data
        train_df = pd.read_csv(f'{data_dir}/train.csv')
        val_df = pd.read_csv(f'{data_dir}/val.csv')
        test_df = pd.read_csv(f'{data_dir}/test.csv')
        feature_cols = pd.read_csv(f'{data_dir}/feature_columns.csv')['feature'].tolist()
        
        # Initialize comparison
        comparison = ModelComparison(models=['linear', 'rf', 'xgb'], random_state=seed)
        
        # Train all models
        comparison.train_all_models(train_df, val_df, feature_cols)
        
        # Evaluate on test set
        comparison.evaluate_test_set(test_df)
        
        # Get comparison summary
        summary_df = comparison.get_comparison_summary()
        
        # Save results
        comparison.save_results(f'{output_dir}/model_comparison_metrics.json')
        summary_df.to_csv(f'{output_dir}/model_comparison_summary.csv', index=False)
        
        # Display results
        click.echo("\\n📊 Model Comparison Results:")
        click.echo(summary_df.to_string(index=False))
        
        # Get best model
        best_model_type, best_model = comparison.get_best_model('val_r2')
        click.echo(f"\\n🏆 Best Model: {best_model_type.upper()}")
        
        # Save best model feature importance
        importance_df = best_model.get_feature_importance()
        importance_df.to_csv(f'{output_dir}/best_model_feature_importance.csv', index=False)
        
        click.echo("\\n✅ Model comparison completed successfully!")
        
    except Exception as e:
        click.echo(f"❌ Error during comparison: {str(e)}", err=True)
        sys.exit(1)


# Create CLI group
@click.group()
def cli():
    """Retail Sales Forecasting ML Pipeline"""
    pass


# Add commands to group
cli.add_command(train_model, name='train')
cli.add_command(compare_models, name='compare')


if __name__ == '__main__':
    cli()
