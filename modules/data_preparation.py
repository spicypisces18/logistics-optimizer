"""
data_preparation.py

Handles all data loading, merging, feature engineering, and preprocessing
for the NexGen Logistics Predictive Delivery Optimizer

Author: Kunjika Nagpal
Date: October 29, 2025
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class DataPreparation:
    """
    Comprehensive data preparation pipeline for logistics optimization
    """
    
    def __init__(self, data_folder='data'):
        """
        Initialize the data preparation class
        
        Args:
            data_folder (str): Path to folder containing CSV files
        """
        self.data_folder = data_folder
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
        # Will store dataframes
        self.orders_df = None
        self.delivery_df = None
        self.routes_df = None
        self.costs_df = None
        self.feedback_df = None
        self.vehicles_df = None
        self.warehouse_df = None
        self.merged_df = None
        
        # Training and prediction sets
        self.X_train = None
        self.y_train = None
        self.X_predict = None
        self.train_orders = None
        self.predict_orders = None
        
        # Feature names
        self.feature_names = []
        
        print("DataPreparation initialized")
    
    
    def load_data(self):
        """
        Load all CSV files from data folder
        """
        print("\n Loading datasets...")
        
        try:
            # Load each dataset
            self.orders_df = pd.read_csv(f'{self.data_folder}/orders.csv')
            print(f"  Orders: {len(self.orders_df)} records")
            
            self.delivery_df = pd.read_csv(f'{self.data_folder}/delivery_performance.csv')
            print(f"  Delivery Performance: {len(self.delivery_df)} records")
            
            self.routes_df = pd.read_csv(f'{self.data_folder}/routes_distance.csv')
            print(f"  Routes & Distance: {len(self.routes_df)} records")
            
            self.costs_df = pd.read_csv(f'{self.data_folder}/cost_breakdown.csv')
            print(f"  Cost Breakdown: {len(self.costs_df)} records")
            
            self.feedback_df = pd.read_csv(f'{self.data_folder}/customer_feedback.csv')
            print(f"  Customer Feedback: {len(self.feedback_df)} records")
            
            self.vehicles_df = pd.read_csv(f'{self.data_folder}/vehicle_fleet.csv')
            print(f"  Vehicle Fleet: {len(self.vehicles_df)} records")
            
            self.warehouse_df = pd.read_csv(f'{self.data_folder}/warehouse_inventory.csv')
            print(f"  Warehouse Inventory: {len(self.warehouse_df)} records")
            
            print("All datasets loaded successfully!\n")
            return True
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    
    def merge_datasets(self):
        """
        Merge all datasets on Order_ID
        Uses LEFT JOIN to keep all orders (including in-transit)
        """
        print("Merging datasets")
        
        # Start with orders as base
        df = self.orders_df.copy()
        
        # Merge delivery performance (LEFT JOIN - keep all orders)
        df = df.merge(self.delivery_df, on='Order_ID', how='left')
        print(f"  After delivery merge: {len(df)} records")
        
        # Merge routes data
        df = df.merge(self.routes_df, on='Order_ID', how='left')
        print(f"  After routes merge: {len(df)} records")
        
        # Merge costs data
        df = df.merge(self.costs_df, on='Order_ID', how='left')
        print(f"  After costs merge: {len(df)} records")
        
        # Merge feedback (optional - many missing)
        df = df.merge(self.feedback_df[['Order_ID', 'Rating', 'Would_Recommend']], 
                     on='Order_ID', how='left')
        print(f"  After feedback merge: {len(df)} records")
        
        # Calculate total cost
        cost_columns = ['Fuel_Cost', 'Labor_Cost', 'Vehicle_Maintenance', 
                       'Insurance', 'Packaging_Cost', 'Technology_Platform_Fee', 
                       'Other_Overhead']
        df['Total_Cost'] = df[cost_columns].sum(axis=1)
        
        self.merged_df = df
        print(f"Merge complete. Final dataset: {len(df)} records\n")
        
        return df
    
    
    def engineer_features(self, df):
        """
        Creating all engineered features
        """
        
        df = df.copy()
        
        # ===== BINARY FEATURES =====
        
        # 1. Is international shipment?
        international_destinations = ['Singapore', 'Dubai', 'Bangkok', 'Hong Kong']
        df['is_international'] = df['Destination'].isin(international_destinations).astype(int)
        print("  is_international")
        
        # 2. Has special handling?
        df['has_special_handling'] = (df['Special_Handling'] != 'None').astype(int)
        print("  has_special_handling")
        
        # 3. Has weather risk? (Heavy rain or fog)
        df['has_weather_risk'] = df['Weather_Impact'].isin(['Heavy_Rain', 'Fog']).fillna(False).astype(int)
        print("  has_weather_risk") 
        
        # 4. High traffic? (>60 minutes)
        df['high_traffic'] = (df['Traffic_Delay_Minutes'] > 60).fillna(False).astype(int)
        print("  high_traffic")     
        
        # 5. Is express priority?
        df['is_express'] = (df['Priority'] == 'Express').astype(int)
        print("  is_express")
        
        
        # ===== NUMERICAL FEATURES =====
        
        # 6. Value per kilometer (efficiency metric)
        df['value_per_km'] = df['Order_Value_INR'] / (df['Distance_KM'] + 1) 
        print("  value_per_km")
        
        # 7. Cost per kilometer
        df['cost_per_km'] = df['Total_Cost'] / (df['Distance_KM'] + 1)
        print("  cost_per_km")
        
        # 8. Days since order (for in-transit orders)
        df['Order_Date'] = pd.to_datetime(df['Order_Date'])
        current_date = pd.to_datetime('2025-10-29')  # Current date from context
        df['days_since_order'] = (current_date - df['Order_Date']).dt.days
        print("  days_since_order")
        
        
        # ===== CARRIER RELIABILITY SCORE =====
        
        # Calculate historical on-time rate per carrier
        carrier_performance = df[df['Delivery_Status'].notna()].groupby('Carrier').agg({
            'Delivery_Status': lambda x: (x == 'On-Time').sum() / len(x)
        }).to_dict()['Delivery_Status']
        
        # Map to all rows
        df['carrier_reliability_score'] = df['Carrier'].map(carrier_performance)
        
        # Fill NaN for in-transit orders with overall average
        df['carrier_reliability_score'].fillna(df['carrier_reliability_score'].mean(), inplace=True)
        print("  carrier_reliability_score")
        
        
        # ===== ROUTE DELAY HISTORY =====
        
        # Calculate historical delay rate per route
        route_performance = df[df['Delivery_Status'].notna()].groupby('Route').agg({
            'Delivery_Status': lambda x: (x != 'On-Time').sum() / len(x)
        }).to_dict()['Delivery_Status']
        
        df['route_delay_history'] = df['Route'].map(route_performance)
        df['route_delay_history'].fillna(df['route_delay_history'].mean(), inplace=True)
        print("  route_delay_history")
        
        
        # ===== WEATHER IMPACT SEVERITY =====
        
        weather_severity = {
            'None': 0,
            np.nan: 0,
            'Light_Rain': 1,
            'Fog': 2,
            'Heavy_Rain': 3
        }
        df['weather_severity'] = df['Weather_Impact'].map(weather_severity).fillna(0)
        print("  weather_severity")
        
        
        # ===== PRIORITY ENCODING =====
        
        priority_encoding = {
            'Economy': 1,
            'Standard': 2,
            'Express': 3
        }
        df['priority_encoded'] = df['Priority'].map(priority_encoding)
        print("  priority_encoded")
        
        
        # ===== CUSTOMER SEGMENT ENCODING =====
        
        segment_encoding = {
            'Individual': 1,
            'SMB': 2,
            'Enterprise': 3
        }
        df['customer_segment_encoded'] = df['Customer_Segment'].map(segment_encoding)
        print("  customer_segment_encoded")
        
        
        # ===== HANDLE MISSING VALUES =====
        
        # Fill numerical columns with median
        numerical_cols = ['Distance_KM', 'Traffic_Delay_Minutes', 'Fuel_Consumption_L', 
                         'Toll_Charges_INR', 'Promised_Delivery_Days']
        for col in numerical_cols:
            if col in df.columns:
                df[col].fillna(df[col].median(), inplace=True)
        
        # Fill Total_Cost with 0 for in-transit orders
        df['Total_Cost'].fillna(0, inplace=True)
        
        print("Feature engineering complete!\n")
        
        return df
    
    
    def encode_categorical(self, df):
        """
        Encode categorical variables using Label Encoding
        """
        
        df = df.copy()
        
        # Carrier
        if 'Carrier' in df.columns:
            le_carrier = LabelEncoder()
            df['carrier_encoded'] = le_carrier.fit_transform(df['Carrier'].fillna('Unknown'))
            self.label_encoders['Carrier'] = le_carrier
            print("Carrier encoded")
        
        # Product Category
        if 'Product_Category' in df.columns:
            le_product = LabelEncoder()
            df['product_category_encoded'] = le_product.fit_transform(df['Product_Category'])
            self.label_encoders['Product_Category'] = le_product
            print("Product_Category encoded")
        
        # Origin
        if 'Origin' in df.columns:
            le_origin = LabelEncoder()
            df['origin_encoded'] = le_origin.fit_transform(df['Origin'])
            self.label_encoders['Origin'] = le_origin
            print("Origin encoded")
        
        print("Categorical encoding complete!\n")
        
        return df
    
    
    def create_targets(self, df):
        """
        Create target variables for ML models
        """
        
        df = df.copy()
        
        # TARGET 1: Binary classification (Delayed or Not)
        df['is_delayed'] = (df['Delivery_Status'] != 'On-Time').astype(int)
        
        # TARGET 2: Multi-class classification
        status_encoding = {
            'On-Time': 0,
            'Slightly-Delayed': 1,
            'Severely-Delayed': 2
        }
        df['delivery_status_encoded'] = df['Delivery_Status'].map(status_encoding)
        
        # TARGET 3: Delay days (for regression)
        df['delay_days'] = df['Actual_Delivery_Days'] - df['Promised_Delivery_Days']
        
        # TARGET 4: Delay severity score (percentage)
        df['delay_severity_score'] = ((df['Actual_Delivery_Days'] - df['Promised_Delivery_Days']) / 
                                       df['Promised_Delivery_Days'] * 100).fillna(0)
        
        print("Target variables created!\n")
        
        return df
    
    
    def get_feature_columns(self):
        """
        Define which columns to use as features for ML models
        """
        feature_cols = [
            # Encoded categorical
            'carrier_encoded',
            'product_category_encoded',
            'origin_encoded',
            'customer_segment_encoded',
            'priority_encoded',
            
            # Numerical features
            'Distance_KM',
            'Traffic_Delay_Minutes',
            'Fuel_Consumption_L',
            'Promised_Delivery_Days',
            'Order_Value_INR',
            'Toll_Charges_INR',
            
            # Engineered features
            'is_international',
            'has_special_handling',
            'has_weather_risk',
            'high_traffic',
            'is_express',
            'value_per_km',
            'cost_per_km',
            'days_since_order',
            'carrier_reliability_score', 
            'route_delay_history',        
            'weather_severity'
        ]
        
        self.feature_names = feature_cols
        return feature_cols
    
    
    def split_train_predict(self, df):
        """
        Split data into:
        - Training set: Orders with delivery outcomes (150 records)
        - Prediction set: In-transit orders (50 records)
        """
        
        # Orders with delivery data = training set
        train_df = df[df['Delivery_Status'].notna()].copy()
        
        # Orders without delivery data = prediction set (in-transit)
        predict_df = df[df['Delivery_Status'].isna()].copy()
        
        print(f"Training set: {len(train_df)} orders (with delivery outcomes)")
        print(f"Prediction set: {len(predict_df)} orders (in-transit)\n")
        
        # Get feature columns
        feature_cols = self.get_feature_columns()
        
        # Prepare training data
        self.X_train = train_df[feature_cols].copy()
        self.y_train = train_df['is_delayed'].copy()  # Binary target
        self.y_train_multi = train_df['delivery_status_encoded'].copy()  # Multi-class target
        self.y_train_regression = train_df['delay_days'].copy()  # Regression target
        
        self.train_orders = train_df.copy()
        
        # Prepare prediction data (for in-transit orders)
        self.X_predict = predict_df[feature_cols].copy()
        self.predict_orders = predict_df.copy()
        
        # Handle any remaining NaN values in features
        self.X_train.fillna(0, inplace=True)
        self.X_predict.fillna(0, inplace=True)
        
        print("Data split complete!\n")
        
        return self.X_train, self.y_train, self.X_predict
    
    
    def scale_features(self, X_train, X_predict):
        """
        Scale numerical features using StandardScaler
        """
        print("Scaling features...")
        
        # Fit scaler on training data
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Transform prediction data using same scaler
        X_predict_scaled = self.scaler.transform(X_predict)
        
        # Convert back to DataFrames
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_predict_scaled = pd.DataFrame(X_predict_scaled, columns=X_predict.columns, index=X_predict.index)
        
        print("Scaling complete!\n")
        
        return X_train_scaled, X_predict_scaled
    
    
    def prepare_all_data(self):
        """
        Master function: Run entire pipeline
        """
        print("="*60)
        print("STARTING DATA PREPARATION PIPELINE")
        print("="*60 + "\n")
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: Merge datasets
        df = self.merge_datasets()
        
        # Step 3: Engineer features
        df = self.engineer_features(df)
        
        # Step 4: Encode categorical
        df = self.encode_categorical(df)
        
        # Step 5: Create targets
        df = self.create_targets(df)
        
        # Store processed dataframe
        self.merged_df = df
        
        # Step 6: Split train/predict
        X_train, y_train, X_predict = self.split_train_predict(df)
        
        # Step 7: Scale features
        X_train_scaled, X_predict_scaled = self.scale_features(X_train, X_predict)
        
        # Update with scaled versions
        self.X_train = X_train_scaled
        self.X_predict = X_predict_scaled
        
        print("="*60)
        print("DATA PREPARATION COMPLETE!")
        print("="*60)
        print(f"\n Summary:")
        print(f"  • Total orders: {len(df)}")
        print(f"  • Training samples: {len(self.X_train)}")
        print(f"  • Prediction samples: {len(self.X_predict)}")
        print(f"  • Number of features: {len(self.feature_names)}")
        print(f"  • Features: {', '.join(self.feature_names[:5])}... (and {len(self.feature_names)-5} more)")
        print("\n")
        
        return True
    
    
    def get_summary_stats(self):
        """
        Get summary statistics for analysis
        """
        if self.merged_df is None:
            print("No data available. Run prepare_all_data() first.")
            return None
        
        df = self.train_orders  # Only use training data for stats
        
        stats = {
            'total_orders': len(df),
            'on_time_rate': (df['Delivery_Status'] == 'On-Time').sum() / len(df) * 100,
            'delay_rate': (df['Delivery_Status'] != 'On-Time').sum() / len(df) * 100,
            'avg_delay_days': df['delay_days'].mean(),
            'avg_order_value': df['Order_Value_INR'].mean(),
            'avg_delivery_cost': df['Delivery_Cost_INR'].mean(),
            'carrier_performance': df.groupby('Carrier')['is_delayed'].mean().to_dict(),
            'priority_delay_rate': df.groupby('Priority')['is_delayed'].mean().to_dict(),
        }
        
        return stats


# ===== TESTING FUNCTION =====

def test_data_preparation():
    """
    Test function to verify everything works
    """
    print("\nTESTING DATA PREPARATION MODULE\n")
    
    # Initialize
    dp = DataPreparation(data_folder='data')
    
    # Run pipeline
    success = dp.prepare_all_data()
    
    if success:
        print("All tests passed!")
        
        # Show summary
        stats = dp.get_summary_stats()
        if stats:
            print("\n Stats:")
            print(f"  • On-time rate: {stats['on_time_rate']:.1f}%")
            print(f"  • Delay rate: {stats['delay_rate']:.1f}%")
            print(f"  • Avg delay: {stats['avg_delay_days']:.1f} days")
        
        return dp
    else:
        print("Tests failed!")
        return None


# ===== MAIN =====

if __name__ == "__main__":
    # Run tests
    dp = test_data_preparation()