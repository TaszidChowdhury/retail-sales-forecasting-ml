"""
Synthetic retail sales data generator for seasonal business (Halloween costumes).
Generates 3+ years of weekly data with realistic patterns, holidays, promotions, and weather impact.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import holidays
from typing import Dict, List, Tuple


class RetailSalesDataGenerator:
    """Generate synthetic retail sales data with seasonal patterns."""
    
    def __init__(self, start_date: str = "2021-01-01", end_date: str = "2024-01-01", 
                 n_stores: int = 5, seed: int = 42):
        """
        Initialize the data generator.
        
        Args:
            start_date: Start date for data generation
            end_date: End date for data generation
            n_stores: Number of stores to simulate
            seed: Random seed for reproducibility
        """
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.n_stores = n_stores
        self.seed = seed
        np.random.seed(seed)
        
        # Store characteristics
        self.store_info = self._generate_store_info()
        
    def _generate_store_info(self) -> pd.DataFrame:
        """Generate store characteristics."""
        stores = []
        locations = ['Urban', 'Suburban', 'Rural']
        regions = ['Northeast', 'Southeast', 'Midwest', 'Southwest', 'West']
        
        for i in range(self.n_stores):
            stores.append({
                'store_id': f'STORE_{i+1:03d}',
                'location_type': np.random.choice(locations),
                'region': np.random.choice(regions),
                'size_sqft': np.random.randint(2000, 8000),
                'years_open': np.random.randint(1, 10)
            })
            
        return pd.DataFrame(stores)
    
    def _get_week_of_year(self, date: pd.Timestamp) -> int:
        """Get week of year for seasonal patterns."""
        return date.isocalendar().week
    
    def _get_seasonal_multiplier(self, date: pd.Timestamp) -> float:
        """
        Get seasonal multiplier for Halloween costume business.
        Peak season: September-November (weeks 35-48)
        """
        week = self._get_week_of_year(date)
        
        # Halloween season boost (weeks 35-48)
        if 35 <= week <= 48:
            # Peak in October (weeks 40-44)
            if 40 <= week <= 44:
                return 8.0 + np.random.normal(0, 0.5)  # Peak season
            elif 35 <= week <= 39 or 45 <= week <= 48:
                return 4.0 + np.random.normal(0, 0.3)  # Building up/winding down
        
        # Christmas/New Year boost (weeks 48-52, 1-2)
        elif week >= 48 or week <= 2:
            return 2.0 + np.random.normal(0, 0.2)
        
        # Summer boost (costume parties, theater) - weeks 20-35
        elif 20 <= week <= 35:
            return 1.5 + np.random.normal(0, 0.1)
        
        # Off-season
        else:
            return 0.8 + np.random.normal(0, 0.1)
    
    def _get_holiday_multiplier(self, date: pd.Timestamp) -> float:
        """Get holiday impact multiplier."""
        us_holidays = holidays.US(years=date.year)
        
        # Check if date is within 1 week of a major holiday
        for holiday_date in us_holidays.keys():
            days_diff = abs((date - pd.to_datetime(holiday_date)).days)
            
            if days_diff <= 7:  # Within a week of holiday
                holiday_name = us_holidays[holiday_date]
                
                # Halloween is our biggest boost
                if 'Halloween' in holiday_name:
                    return 12.0 + np.random.normal(0, 1.0)
                # Other costume-relevant holidays
                elif any(h in holiday_name for h in ['Christmas', 'New Year', 'Independence Day']):
                    return 2.5 + np.random.normal(0, 0.3)
                # General holidays
                else:
                    return 1.8 + np.random.normal(0, 0.2)
        
        return 1.0
    
    def _generate_weather_impact(self, date: pd.Timestamp, region: str) -> float:
        """Generate weather impact on sales."""
        # Simulate temperature effect - extreme weather reduces foot traffic
        base_temp = 65  # Ideal temperature
        
        # Seasonal temperature variation
        week = self._get_week_of_year(date)
        if week <= 12 or week >= 40:  # Winter/Fall
            temp = np.random.normal(45, 15)
        elif 13 <= week <= 25:  # Spring
            temp = np.random.normal(65, 10)
        else:  # Summer
            temp = np.random.normal(80, 12)
        
        # Regional adjustments
        region_temp_adj = {
            'Northeast': -5, 'Southeast': 10, 'Midwest': -8, 
            'Southwest': 15, 'West': 5
        }
        temp += region_temp_adj.get(region, 0)
        
        # Weather impact (extreme temps reduce sales)
        temp_diff = abs(temp - base_temp)
        weather_multiplier = max(0.7, 1.0 - (temp_diff / 100))
        
        # Add precipitation impact
        if np.random.random() < 0.3:  # 30% chance of precipitation
            weather_multiplier *= 0.85  # Rain/snow reduces foot traffic
            
        return weather_multiplier
    
    def _generate_promotion_impact(self, date: pd.Timestamp) -> Tuple[float, bool]:
        """Generate promotional impact and flag."""
        # Higher promotion probability during peak season
        week = self._get_week_of_year(date)
        
        if 35 <= week <= 48:  # Halloween season
            promo_prob = 0.4
        elif week >= 48 or week <= 2:  # Holiday season
            promo_prob = 0.3
        else:
            promo_prob = 0.15
        
        has_promotion = np.random.random() < promo_prob
        
        if has_promotion:
            # Promotion boost varies by season
            if 35 <= week <= 48:
                promo_multiplier = 1.5 + np.random.normal(0, 0.2)
            else:
                promo_multiplier = 1.3 + np.random.normal(0, 0.15)
        else:
            promo_multiplier = 1.0
            
        return promo_multiplier, has_promotion
    
    def generate_sales_data(self) -> pd.DataFrame:
        """Generate the complete sales dataset."""
        print("Generating synthetic retail sales data...")
        
        # Generate weekly date range
        date_range = pd.date_range(start=self.start_date, end=self.end_date, freq='W-MON')
        
        all_data = []
        
        for store_idx, store_row in self.store_info.iterrows():
            store_id = store_row['store_id']
            location_type = store_row['location_type']
            region = store_row['region']
            size_sqft = store_row['size_sqft']
            years_open = store_row['years_open']
            
            # Base sales influenced by store characteristics
            base_weekly_sales = (size_sqft / 100) * (1 + years_open * 0.1)
            
            # Location multiplier
            location_multipliers = {'Urban': 1.3, 'Suburban': 1.0, 'Rural': 0.7}
            base_weekly_sales *= location_multipliers[location_type]
            
            for date in date_range:
                # Get all multipliers
                seasonal_mult = self._get_seasonal_multiplier(date)
                holiday_mult = self._get_holiday_multiplier(date)
                weather_mult = self._generate_weather_impact(date, region)
                promo_mult, has_promo = self._generate_promotion_impact(date)
                
                # Calculate final sales
                weekly_sales = (base_weekly_sales * seasonal_mult * holiday_mult * 
                              weather_mult * promo_mult)
                
                # Add some random noise
                weekly_sales *= (1 + np.random.normal(0, 0.1))
                weekly_sales = max(0, weekly_sales)  # Ensure non-negative
                
                # Calculate derived metrics
                week_of_year = self._get_week_of_year(date)
                month = date.month
                quarter = (month - 1) // 3 + 1
                is_holiday_week = holiday_mult > 1.0
                
                all_data.append({
                    'date': date,
                    'store_id': store_id,
                    'weekly_sales': round(weekly_sales, 2),
                    'location_type': location_type,
                    'region': region,
                    'size_sqft': size_sqft,
                    'years_open': years_open,
                    'week_of_year': week_of_year,
                    'month': month,
                    'quarter': quarter,
                    'seasonal_multiplier': round(seasonal_mult, 3),
                    'holiday_multiplier': round(holiday_mult, 3),
                    'weather_multiplier': round(weather_mult, 3),
                    'promotion_multiplier': round(promo_mult, 3),
                    'has_promotion': has_promo,
                    'is_holiday_week': is_holiday_week
                })
        
        df = pd.DataFrame(all_data)
        df = df.sort_values(['store_id', 'date']).reset_index(drop=True)
        
        print(f"Generated {len(df)} records for {self.n_stores} stores from {self.start_date.date()} to {self.end_date.date()}")
        
        return df


def main():
    """Generate and save synthetic data."""
    generator = RetailSalesDataGenerator(
        start_date="2021-01-01", 
        end_date="2024-01-01",
        n_stores=5,
        seed=42
    )
    
    # Generate data
    df = generator.generate_sales_data()
    
    # Save raw data
    df.to_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/raw/retail_sales_raw.csv', index=False)
    print("Raw data saved to data/raw/retail_sales_raw.csv")
    
    # Save store info
    generator.store_info.to_csv('/Users/taszidc/Desktop/retail-sales-forecasting-ml/data/raw/store_info.csv', index=False)
    print("Store info saved to data/raw/store_info.csv")


if __name__ == "__main__":
    main()
