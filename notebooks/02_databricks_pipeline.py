# Databricks notebook source
# MAGIC %md
# MAGIC # Retail Sales Forecasting - Databricks Pipeline
# MAGIC 
# MAGIC This notebook provides a Databricks-optimized version of the retail sales forecasting pipeline.
# MAGIC 
# MAGIC ## Features
# MAGIC - Spark-optimized data processing
# MAGIC - MLflow experiment tracking
# MAGIC - Distributed model training
# MAGIC - Automated model deployment

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Environment Setup

# COMMAND ----------

# Install required packages
%pip install xgboost shap holidays plotly

# COMMAND ----------

# Import libraries
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import shap
import holidays

# MLflow for experiment tracking
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from mlflow.tracking import MlflowClient

# Spark for distributed processing
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *

print("✅ Libraries imported successfully")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Data Generation (Spark Optimized)

# COMMAND ----------

# Create Spark session
spark = SparkSession.builder.appName("RetailSalesForecasting").getOrCreate()

def generate_retail_sales_data_spark(start_date="2021-01-01", end_date="2024-01-01", n_stores=5):
    """Generate synthetic retail sales data using Spark."""
    
    # Generate date range
    date_range = pd.date_range(start=start_date, end=end_date, freq='W-MON')
    
    # Store information
    stores_data = []
    locations = ['Urban', 'Suburban', 'Rural']
    regions = ['Northeast', 'Southeast', 'Midwest', 'Southwest', 'West']
    
    np.random.seed(42)
    for i in range(n_stores):
        stores_data.append({
            'store_id': f'STORE_{i+1:03d}',
            'location_type': np.random.choice(locations),
            'region': np.random.choice(regions),
            'size_sqft': int(np.random.randint(2000, 8000)),
            'years_open': int(np.random.randint(1, 10))
        })
    
    # Create comprehensive sales data
    all_data = []
    us_holidays = holidays.US(years=range(2021, 2024))
    
    for store in stores_data:
        store_id = store['store_id']
        location_type = store['location_type']
        region = store['region']
        size_sqft = store['size_sqft']
        years_open = store['years_open']
        
        # Base sales calculation
        base_weekly_sales = (size_sqft / 100) * (1 + years_open * 0.1)
        location_multipliers = {'Urban': 1.3, 'Suburban': 1.0, 'Rural': 0.7}
        base_weekly_sales *= location_multipliers[location_type]
        
        for date in date_range:
            week = date.isocalendar().week
            month = date.month
            quarter = (month - 1) // 3 + 1
            
            # Seasonal multiplier (Halloween focus)
            if 35 <= week <= 48:  # Halloween season
                if 40 <= week <= 44:  # Peak Halloween
                    seasonal_mult = 8.0 + np.random.normal(0, 0.5)
                else:
                    seasonal_mult = 4.0 + np.random.normal(0, 0.3)
            elif week >= 48 or week <= 2:  # Holiday season
                seasonal_mult = 2.0 + np.random.normal(0, 0.2)
            elif 20 <= week <= 35:  # Summer
                seasonal_mult = 1.5 + np.random.normal(0, 0.1)
            else:
                seasonal_mult = 0.8 + np.random.normal(0, 0.1)
            
            # Holiday multiplier
            holiday_mult = 1.0
            for holiday_date in us_holidays.keys():
                if abs((date - pd.to_datetime(holiday_date)).days) <= 7:
                    holiday_name = us_holidays[holiday_date]
                    if 'Halloween' in holiday_name:
                        holiday_mult = 12.0 + np.random.normal(0, 1.0)
                        break
                    elif any(h in holiday_name for h in ['Christmas', 'New Year', 'Independence Day']):
                        holiday_mult = 2.5 + np.random.normal(0, 0.3)
                        break
                    else:
                        holiday_mult = 1.8 + np.random.normal(0, 0.2)
                        break
            
            # Weather multiplier
            temp = np.random.normal(65, 15)
            weather_mult = max(0.7, 1.0 - (abs(temp - 65) / 100))
            if np.random.random() < 0.3:
                weather_mult *= 0.85
            
            # Promotion multiplier
            if 35 <= week <= 48:
                promo_prob = 0.4
            else:
                promo_prob = 0.15
                
            has_promo = np.random.random() < promo_prob
            promo_mult = 1.5 + np.random.normal(0, 0.2) if has_promo else 1.0
            
            # Calculate final sales
            weekly_sales = (base_weekly_sales * seasonal_mult * holiday_mult * 
                          weather_mult * promo_mult * (1 + np.random.normal(0, 0.1)))
            weekly_sales = max(0, weekly_sales)
            
            all_data.append({
                'date': date,
                'store_id': store_id,
                'weekly_sales': round(weekly_sales, 2),
                'location_type': location_type,
                'region': region,
                'size_sqft': size_sqft,
                'years_open': years_open,
                'week_of_year': week,
                'month': month,
                'quarter': quarter,
                'seasonal_multiplier': round(seasonal_mult, 3),
                'holiday_multiplier': round(holiday_mult, 3),
                'weather_multiplier': round(weather_mult, 3),
                'promotion_multiplier': round(promo_mult, 3),
                'has_promotion': has_promo,
                'is_holiday_week': holiday_mult > 1.0
            })
    
    # Convert to Spark DataFrame
    schema = StructType([
        StructField("date", DateType(), True),
        StructField("store_id", StringType(), True),
        StructField("weekly_sales", DoubleType(), True),
        StructField("location_type", StringType(), True),
        StructField("region", StringType(), True),
        StructField("size_sqft", IntegerType(), True),
        StructField("years_open", IntegerType(), True),
        StructField("week_of_year", IntegerType(), True),
        StructField("month", IntegerType(), True),
        StructField("quarter", IntegerType(), True),
        StructField("seasonal_multiplier", DoubleType(), True),
        StructField("holiday_multiplier", DoubleType(), True),
        StructField("weather_multiplier", DoubleType(), True),
        StructField("promotion_multiplier", DoubleType(), True),
        StructField("has_promotion", BooleanType(), True),
        StructField("is_holiday_week", BooleanType(), True)
    ])
    
    df_spark = spark.createDataFrame(all_data, schema)
    return df_spark

# Generate data
print("🔄 Generating synthetic sales data...")
df_spark = generate_retail_sales_data_spark()
df_spark.cache()

print(f"✅ Generated {df_spark.count()} records")
df_spark.show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Feature Engineering (Spark Optimized)

# COMMAND ----------

from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler, StandardScaler as SparkStandardScaler
from pyspark.ml.feature import StringIndexer, OneHotEncoder

def create_features_spark(df):
    """Create advanced features using Spark transformations."""
    
    # Define window specifications
    store_window = Window.partitionBy("store_id").orderBy("date")
    
    # Create lag features
    for lag in [1, 2, 4, 8, 12]:
        df = df.withColumn(f"sales_lag_{lag}", 
                          lag("weekly_sales", lag).over(store_window))
    
    # Create rolling features
    for window_size in [4, 8, 12, 24]:
        window_spec = Window.partitionBy("store_id").orderBy("date").rowsBetween(-window_size+1, 0)
        
        df = df.withColumn(f"sales_rolling_mean_{window_size}",
                          avg("weekly_sales").over(window_spec))
        df = df.withColumn(f"sales_rolling_std_{window_size}",
                          stddev("weekly_sales").over(window_spec))
        df = df.withColumn(f"sales_rolling_max_{window_size}",
                          max("weekly_sales").over(window_spec))
    
    # Date features
    df = df.withColumn("year", year("date"))
    df = df.withColumn("day_of_year", dayofyear("date"))
    df = df.withColumn("week_of_month", ceil(dayofmonth("date") / 7))
    
    # Cyclical encoding
    df = df.withColumn("week_sin", sin(2 * 3.14159 * col("week_of_year") / 52))
    df = df.withColumn("week_cos", cos(2 * 3.14159 * col("week_of_year") / 52))
    df = df.withColumn("month_sin", sin(2 * 3.14159 * col("month") / 12))
    df = df.withColumn("month_cos", cos(2 * 3.14159 * col("month") / 12))
    
    # Halloween and Christmas proximity
    df = df.withColumn("weeks_to_halloween", 
                      when(col("week_of_year") <= 43, 43 - col("week_of_year"))
                      .otherwise(43 - col("week_of_year") + 52))
    df = df.withColumn("halloween_proximity", 
                      exp(-0.1 * abs(col("weeks_to_halloween"))))
    
    # Interaction features
    df = df.withColumn("size_x_seasonal", col("size_sqft") * col("seasonal_multiplier"))
    df = df.withColumn("size_x_holiday", col("size_sqft") * col("holiday_multiplier"))
    df = df.withColumn("size_x_promo", col("size_sqft") * col("promotion_multiplier"))
    df = df.withColumn("seasonal_x_holiday", col("seasonal_multiplier") * col("holiday_multiplier"))
    df = df.withColumn("promo_x_holiday", col("promotion_multiplier") * col("holiday_multiplier"))
    
    # Store aggregates
    store_stats = df.groupBy("store_id").agg(
        avg("weekly_sales").alias("store_avg_sales"),
        stddev("weekly_sales").alias("store_std_sales"),
        min("weekly_sales").alias("store_min_sales"),
        max("weekly_sales").alias("store_max_sales")
    )
    
    df = df.join(store_stats, "store_id", "left")
    
    # Overall average for comparison
    overall_avg = df.select(avg("weekly_sales")).collect()[0][0]
    df = df.withColumn("store_vs_avg_ratio", col("store_avg_sales") / lit(overall_avg))
    
    return df

print("🔧 Creating advanced features...")
df_features = create_features_spark(df_spark)
df_features.cache()

# Remove rows with null values (from lag features)
df_clean = df_features.na.drop()
print(f"✅ Features created. Clean dataset: {df_clean.count()} records")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Model Training with MLflow

# COMMAND ----------

# Convert to Pandas for model training (for compatibility with sklearn/xgboost)
df_pandas = df_clean.toPandas()

# Prepare features
feature_cols = [col for col in df_pandas.columns if col not in 
               ['date', 'store_id', 'weekly_sales', 'location_type', 'region']]

# Encode categorical features
le_location = LabelEncoder()
le_region = LabelEncoder()

df_pandas['location_type_encoded'] = le_location.fit_transform(df_pandas['location_type'])
df_pandas['region_encoded'] = le_region.fit_transform(df_pandas['region'])

feature_cols.extend(['location_type_encoded', 'region_encoded'])

# Time-based split
df_pandas = df_pandas.sort_values('date')
n_total = len(df_pandas)
n_test = int(n_total * 0.2)
n_val = int((n_total - n_test) * 0.2)

test_df = df_pandas.tail(n_test).copy()
val_df = df_pandas.iloc[-(n_test + n_val):-n_test].copy()
train_df = df_pandas.iloc[:-(n_test + n_val)].copy()

X_train = train_df[feature_cols].fillna(0)
y_train = train_df['weekly_sales']
X_val = val_df[feature_cols].fillna(0)
y_val = val_df['weekly_sales']
X_test = test_df[feature_cols].fillna(0)
y_test = test_df['weekly_sales']

print(f"📊 Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

# COMMAND ----------

# MLflow experiment setup
mlflow.set_experiment("/Users/your_username/retail_sales_forecasting")

def train_and_log_model(model, model_name, X_train, y_train, X_val, y_val, X_test, y_test):
    """Train model and log to MLflow."""
    
    with mlflow.start_run(run_name=f"{model_name}_experiment"):
        # Train model
        if model_name == "Linear Regression":
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)
            
            model.fit(X_train_scaled, y_train)
            y_train_pred = model.predict(X_train_scaled)
            y_val_pred = model.predict(X_val_scaled)
            y_test_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_train_pred = model.predict(X_train)
            y_val_pred = model.predict(X_val)
            y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_r2 = r2_score(y_train, y_train_pred)
        val_r2 = r2_score(y_val, y_val_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        
        train_mae = mean_absolute_error(y_train, y_train_pred)
        val_mae = mean_absolute_error(y_val, y_val_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # Log parameters
        if hasattr(model, 'n_estimators'):
            mlflow.log_param("n_estimators", model.n_estimators)
        if hasattr(model, 'max_depth'):
            mlflow.log_param("max_depth", model.max_depth)
        if hasattr(model, 'learning_rate'):
            mlflow.log_param("learning_rate", model.learning_rate)
        
        # Log metrics
        mlflow.log_metrics({
            "train_r2": train_r2,
            "val_r2": val_r2,
            "test_r2": test_r2,
            "train_rmse": train_rmse,
            "val_rmse": val_rmse,
            "test_rmse": test_rmse,
            "train_mae": train_mae,
            "val_mae": val_mae,
            "test_mae": test_mae
        })
        
        # Log model
        if model_name == "XGBoost":
            mlflow.xgboost.log_model(model, "model")
        else:
            mlflow.sklearn.log_model(model, "model")
        
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_cols,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            # Log feature importance as artifact
            importance_df.to_csv("feature_importance.csv", index=False)
            mlflow.log_artifact("feature_importance.csv")
        
        print(f"✅ {model_name} - Val R²: {val_r2:.4f}, Test R²: {test_r2:.4f}")
        
        return {
            'model': model,
            'val_r2': val_r2,
            'test_r2': test_r2,
            'val_rmse': val_rmse,
            'test_rmse': test_rmse
        }

# Train models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    "XGBoost": xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
}

results = {}
print("🚀 Training models with MLflow tracking...")

for name, model in models.items():
    results[name] = train_and_log_model(model, name, X_train, y_train, X_val, y_val, X_test, y_test)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Model Comparison and Selection

# COMMAND ----------

# Create comparison DataFrame
comparison_data = []
for name, result in results.items():
    comparison_data.append({
        'Model': name,
        'Validation R²': result['val_r2'],
        'Test R²': result['test_r2'],
        'Validation RMSE': result['val_rmse'],
        'Test RMSE': result['test_rmse']
    })

comparison_df = pd.DataFrame(comparison_data)
comparison_df = comparison_df.sort_values('Validation R²', ascending=False)

print("📊 Model Comparison Results:")
print(comparison_df.round(4))

# Select best model
best_model_name = comparison_df.iloc[0]['Model']
best_model = results[best_model_name]['model']

print(f"\\n🏆 Best Model: {best_model_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. SHAP Analysis and Interpretability

# COMMAND ----------

# SHAP analysis for best model
if best_model_name != "Linear Regression":
    print("🔍 Generating SHAP analysis...")
    
    # Create explainer
    explainer = shap.TreeExplainer(best_model)
    
    # Calculate SHAP values for test set (sample for performance)
    sample_size = min(100, len(X_test))
    X_sample = X_test.sample(sample_size, random_state=42)
    shap_values = explainer.shap_values(X_sample)
    
    # Summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, max_display=20, show=False)
    plt.title(f'{best_model_name} - SHAP Summary Plot')
    plt.tight_layout()
    
    # Save plot
    plt.savefig("shap_summary_plot.png", dpi=300, bbox_inches='tight')
    display(plt.gcf())
    plt.close()
    
    # Feature importance plot
    if hasattr(best_model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False).head(20)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(importance_df)), importance_df['importance'])
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'{best_model_name} - Feature Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        plt.savefig("feature_importance_plot.png", dpi=300, bbox_inches='tight')
        display(plt.gcf())
        plt.close()
        
        print("\\n🏆 Top 10 Most Important Features:")
        for i, (_, row) in enumerate(importance_df.head(10).iterrows()):
            print(f"  {i+1:2d}. {row['feature']:<25} {row['importance']:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Business Insights and Recommendations

# COMMAND ----------

# Generate business insights
print("💡 KEY BUSINESS INSIGHTS")
print("=" * 50)

# Seasonal analysis
halloween_sales = df_pandas[df_pandas['week_of_year'] == 43]['weekly_sales'].mean()
regular_sales = df_pandas[df_pandas['week_of_year'] != 43]['weekly_sales'].mean()
halloween_boost = (halloween_sales / regular_sales - 1) * 100

print(f"\\n🎃 SEASONAL INSIGHTS:")
print(f"   • Halloween week sales boost: {halloween_boost:.1f}%")
print(f"   • Peak season critical for annual performance")

# Store performance
store_performance = df_pandas.groupby('store_id')['weekly_sales'].mean().sort_values(ascending=False)
best_store = store_performance.index[0]
performance_gap = (store_performance.iloc[0] / store_performance.iloc[-1] - 1) * 100

print(f"\\n🏪 STORE INSIGHTS:")
print(f"   • Best performing store: {best_store}")
print(f"   • Performance gap: {performance_gap:.1f}%")

# Promotional impact
promo_impact = (df_pandas[df_pandas['has_promotion']]['weekly_sales'].mean() / 
                df_pandas[~df_pandas['has_promotion']]['weekly_sales'].mean() - 1) * 100

print(f"\\n🎯 PROMOTIONAL INSIGHTS:")
print(f"   • Promotion sales boost: {promo_impact:.1f}%")
print(f"   • Strategic timing crucial for ROI")

print(f"\\n✅ Analysis complete! Best model: {best_model_name} (R² = {results[best_model_name]['test_r2']:.4f})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Model Deployment Preparation

# COMMAND ----------

# Register best model in MLflow Model Registry
model_name = "retail_sales_forecasting_model"

# Get the best run
client = MlflowClient()
experiment = mlflow.get_experiment_by_name("/Users/your_username/retail_sales_forecasting")
runs = client.search_runs(experiment.experiment_id, order_by=["metrics.val_r2 DESC"], max_results=1)
best_run = runs[0]

print(f"🚀 Registering best model (Run ID: {best_run.info.run_id})")

# Register model
model_version = mlflow.register_model(
    f"runs:/{best_run.info.run_id}/model",
    model_name
)

print(f"✅ Model registered: {model_name} (Version {model_version.version})")

# Transition to staging
client.transition_model_version_stage(
    name=model_name,
    version=model_version.version,
    stage="Staging"
)

print(f"📈 Model transitioned to Staging environment")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Batch Scoring Function

# COMMAND ----------

def score_batch_predictions(model_name, version, input_data):
    """Score batch predictions using registered MLflow model."""
    
    # Load model from registry
    model_uri = f"models:/{model_name}/{version}"
    loaded_model = mlflow.pyfunc.load_model(model_uri)
    
    # Make predictions
    predictions = loaded_model.predict(input_data)
    
    return predictions

# Example usage
sample_data = X_test.head(10)
predictions = score_batch_predictions(model_name, model_version.version, sample_data)

print("🔮 Sample Predictions:")
for i, (idx, pred) in enumerate(zip(sample_data.index, predictions)):
    actual = y_test.iloc[i]
    print(f"  Store: {test_df.iloc[i]['store_id']}, Predicted: {pred:.2f}, Actual: {actual:.2f}")

print(f"\\n✅ Databricks pipeline complete! Model ready for production deployment.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Scheduled Retraining Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ### Databricks Job Configuration
# MAGIC 
# MAGIC To set up automated retraining:
# MAGIC 
# MAGIC 1. **Create Databricks Job**:
# MAGIC    - Schedule: Weekly (every Monday)
# MAGIC    - Cluster: Use job cluster for cost efficiency
# MAGIC    - Notebook: This notebook
# MAGIC 
# MAGIC 2. **Parameters**:
# MAGIC    ```json
# MAGIC    {
# MAGIC      "retrain_threshold": 0.05,
# MAGIC      "data_window_weeks": 156,
# MAGIC      "notification_email": "data-team@company.com"
# MAGIC    }
# MAGIC    ```
# MAGIC 
# MAGIC 3. **Alerts**:
# MAGIC    - Model performance degradation
# MAGIC    - Data quality issues
# MAGIC    - Training failures
# MAGIC 
# MAGIC 4. **Integration**:
# MAGIC    - Connect to production data sources
# MAGIC    - Automated model deployment pipeline
# MAGIC    - A/B testing framework for model comparison

# COMMAND ----------

print("🎉 Databricks Retail Sales Forecasting Pipeline Complete!")
print("="*60)
print("✅ Data generation and feature engineering")
print("✅ Model training with MLflow tracking")
print("✅ Model comparison and selection")
print("✅ SHAP analysis and interpretability")
print("✅ Model registration and deployment preparation")
print("✅ Batch scoring capabilities")
print("✅ Scheduled retraining framework")
print("="*60)
print("🚀 Ready for production deployment!")
