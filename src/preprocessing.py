"""
Data preprocessing and feature engineering for retail sales forecasting.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')


class SalesDataPreprocessor:
    """Preprocess and engineer features for sales forecasting."""
    
    def __init__(self, target_col: str = 'weekly_sales'):
        """
        Initialize preprocessor.
        
        Args:
            target_col: Name of target column
        """
        self.target_col = target_col
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        
    def create_lag_features(self, df: pd.DataFrame, lags: List[int] = [1, 2, 4, 8, 12]) -> pd.DataFrame:
        """
        Create lag features for time series forecasting.
        
        Args:
            df: Input dataframe
            lags: List of lag periods to create
            
        Returns:
            DataFrame with lag features
        """
        df = df.copy()
        df = df.sort_values(['store_id', 'date'])
        
        for store_id in df['store_id'].unique():
            store_mask = df['store_id'] == store_id
            store_data = df[store_mask].copy()
            
            for lag in lags:
                lag_col = f'sales_lag_{lag}'
                df.loc[store_mask, lag_col] = store_data[self.target_col].shift(lag)
        
        return df
    
    def create_rolling_features(self, df: pd.DataFrame, 
                              windows: List[int] = [4, 8, 12, 24]) -> pd.DataFrame:
        """
        Create rolling window features.
        
        Args:
            df: Input dataframe
            windows: List of window sizes for rolling features
            
        Returns:
            DataFrame with rolling features
        """
        df = df.copy()
        df = df.sort_values(['store_id', 'date'])
        
        for store_id in df['store_id'].unique():
            store_mask = df['store_id'] == store_id
            store_data = df[store_mask].copy()
            
            for window in windows:
                # Rolling mean
                mean_col = f'sales_rolling_mean_{window}'
                df.loc[store_mask, mean_col] = (
                    store_data[self.target_col].rolling(window=window, min_periods=1).mean()
                )
                
                # Rolling std
                std_col = f'sales_rolling_std_{window}'
                df.loc[store_mask, std_col] = (
                    store_data[self.target_col].rolling(window=window, min_periods=1).std().fillna(0)
                )
                
                # Rolling max
                max_col = f'sales_rolling_max_{window}'
                df.loc[store_mask, max_col] = (
                    store_data[self.target_col].rolling(window=window, min_periods=1).max()
                )
        
        return df
    
    def create_date_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional date-based features.
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with date features
        """
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        
        # Basic date features
        df['year'] = df['date'].dt.year
        df['day_of_year'] = df['date'].dt.dayofyear
        df['week_of_month'] = df['date'].dt.day // 7 + 1
        
        # Cyclical encoding for seasonal patterns
        df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
        df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Halloween proximity (key for costume business)
        halloween_week = 43  # Typically week 43
        df['weeks_to_halloween'] = ((df['week_of_year'] - halloween_week) % 52)
        df['weeks_to_halloween'] = df['weeks_to_halloween'].apply(
            lambda x: x if x <= 26 else x - 52
        )
        df['halloween_proximity'] = np.exp(-0.1 * np.abs(df['weeks_to_halloween']))
        
        # Christmas proximity
        christmas_week = 51
        df['weeks_to_christmas'] = ((df['week_of_year'] - christmas_week) % 52)
        df['weeks_to_christmas'] = df['weeks_to_christmas'].apply(
            lambda x: x if x <= 26 else x - 52
        )
        df['christmas_proximity'] = np.exp(-0.1 * np.abs(df['weeks_to_christmas']))
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between important variables.
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with interaction features
        """
        df = df.copy()
        
        # Store size interactions
        df['size_x_seasonal'] = df['size_sqft'] * df['seasonal_multiplier']
        df['size_x_holiday'] = df['size_sqft'] * df['holiday_multiplier']
        df['size_x_promo'] = df['size_sqft'] * df['promotion_multiplier']
        
        # Seasonal interactions
        df['seasonal_x_holiday'] = df['seasonal_multiplier'] * df['holiday_multiplier']
        df['seasonal_x_weather'] = df['seasonal_multiplier'] * df['weather_multiplier']
        
        # Promotion interactions
        df['promo_x_holiday'] = df['promotion_multiplier'] * df['holiday_multiplier']
        df['promo_x_weather'] = df['promotion_multiplier'] * df['weather_multiplier']
        
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, 
                                  categorical_cols: List[str]) -> pd.DataFrame:
        """
        Encode categorical features.
        
        Args:
            df: Input dataframe
            categorical_cols: List of categorical columns to encode
            
        Returns:
            DataFrame with encoded categorical features
        """
        df = df.copy()
        
        for col in categorical_cols:
            if col in df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def create_store_aggregates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create store-level aggregate features.
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with store aggregate features
        """
        df = df.copy()
        
        # Historical store performance
        store_stats = df.groupby('store_id')[self.target_col].agg([
            'mean', 'std', 'min', 'max'
        ]).reset_index()
        
        store_stats.columns = ['store_id', 'store_avg_sales', 'store_std_sales', 
                              'store_min_sales', 'store_max_sales']
        
        df = df.merge(store_stats, on='store_id', how='left')
        
        # Store performance vs average
        overall_avg = df[self.target_col].mean()
        df['store_vs_avg_ratio'] = df['store_avg_sales'] / overall_avg
        
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Complete feature engineering pipeline.
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with all engineered features
        """
        print("Starting feature engineering...")
        
        # Create all features
        df = self.create_date_features(df)
        print("✓ Date features created")
        
        df = self.create_lag_features(df)
        print("✓ Lag features created")
        
        df = self.create_rolling_features(df)
        print("✓ Rolling features created")
        
        df = self.create_interaction_features(df)
        print("✓ Interaction features created")
        
        # Encode categorical features
        categorical_cols = ['location_type', 'region']
        df = self.encode_categorical_features(df, categorical_cols)
        print("✓ Categorical features encoded")
        
        df = self.create_store_aggregates(df)
        print("✓ Store aggregates created")
        
        # Remove rows with NaN values (from lag features)
        initial_rows = len(df)
        df = df.dropna()
        print(f"✓ Removed {initial_rows - len(df)} rows with missing values")
        
        return df
    
    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Get list of feature columns for modeling.
        
        Args:
            df: Processed dataframe
            
        Returns:
            List of feature column names
        """
        # Exclude non-feature columns
        exclude_cols = [
            'date', 'store_id', self.target_col, 
            'location_type', 'region'  # Keep encoded versions
        ]
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols
    
    def split_data(self, df: pd.DataFrame, 
                   test_size: float = 0.2, 
                   val_size: float = 0.2,
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets using time-based split.
        
        Args:
            df: Input dataframe
            test_size: Proportion for test set
            val_size: Proportion for validation set (from remaining data)
            random_state: Random state for reproducibility
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        df = df.sort_values('date')
        
        # Time-based split to avoid data leakage
        n_total = len(df)
        n_test = int(n_total * test_size)
        n_val = int((n_total - n_test) * val_size)
        
        test_df = df.tail(n_test).copy()
        val_df = df.iloc[-(n_test + n_val):-n_test].copy()
        train_df = df.iloc[:-(n_test + n_val)].copy()
        
        print(f"Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        
        return train_df, val_df, test_df


def main():
    """Main preprocessing pipeline."""
    # Load raw data
    print("Loading raw data...")
    df = pd.read_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/raw/retail_sales_raw.csv')
    
    # Initialize preprocessor
    preprocessor = SalesDataPreprocessor()
    
    # Prepare features
    df_processed = preprocessor.prepare_features(df)
    
    # Split data
    train_df, val_df, test_df = preprocessor.split_data(df_processed)
    
    # Get feature columns
    feature_cols = preprocessor.get_feature_columns(df_processed)
    print(f"Created {len(feature_cols)} features")
    
    # Save processed data
    df_processed.to_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/processed/sales_features.csv', index=False)
    train_df.to_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/processed/train.csv', index=False)
    val_df.to_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/processed/val.csv', index=False)
    test_df.to_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/processed/test.csv', index=False)
    
    # Save feature list
    pd.DataFrame({'feature': feature_cols}).to_csv(
        '/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/processed/feature_columns.csv', index=False
    )
    
    print("✓ Processed data saved")
    print(f"Feature columns: {len(feature_cols)}")
    print(f"Sample features: {feature_cols[:10]}")


if __name__ == "__main__":
    main()
