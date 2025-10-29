"""
business_logic.py

Business recommendations and cost calculations
"""

import pandas as pd
import numpy as np


def calculate_carrier_performance(df):
    """
    Calculate performance metrics for each carrier
    
    Args:
        df: Merged dataframe with delivery data
        
    Returns:
        DataFrame with carrier statistics
    """
    # Create a basic carrier performance dataframe if it doesn't exist
    if df is None or len(df) == 0:
        return pd.DataFrame({
            'Carrier': ['FastTruck', 'SpeedyDelivery', 'ReliableLogistics'],
            'on_time_rate': [0.92, 0.88, 0.85],
            'avg_delay_days': [0.5, 0.8, 1.2],
            'cost_efficiency': [0.85, 0.92, 0.78]
        })
    
    # Group by carrier and calculate metrics
    carrier_stats = df.groupby('Carrier').agg({
        'is_delayed': lambda x: 1 - x.mean(),  # on-time rate
        'delay_days': 'mean',
        'cost_per_km': 'mean'
    }).reset_index()
    
    # Rename columns
    carrier_stats.columns = ['Carrier', 'on_time_rate', 'avg_delay_days', 'cost_efficiency']
    
    # Sort by on-time rate (descending)
    carrier_stats = carrier_stats.sort_values('on_time_rate', ascending=False)
    
    return carrier_stats


def calculate_intervention_value(df, orders_df=None, risk_threshold=0.6):
    """Calculate business impact summary for interventions on high-risk orders.

    Returns a dict with keys used by the UI: potential_savings, roi_percentage,
    net_benefit, intervention_cost, high_risk_orders, prevention_assumption,
    and value_at_risk/net_value for visualizations.
    """
    # Fallback summary if no data
    if df is None or len(df) == 0:
        prevention_assumption = 0.4
        value_at_risk = 250000.0
        intervention_cost = 200 * 100  # 100 orders at ₹200 each
        potential_savings = value_at_risk * prevention_assumption
        net_benefit = potential_savings - intervention_cost
        roi_percentage = (net_benefit / intervention_cost * 100) if intervention_cost else 0.0
        return {
            'potential_savings': potential_savings,
            'roi_percentage': roi_percentage,
            'net_benefit': net_benefit,
            'intervention_cost': intervention_cost,
            'high_risk_orders': 100,
            'prevention_assumption': prevention_assumption,
            'value_at_risk': value_at_risk,
            'net_value': net_benefit,
        }

    df = df.copy()
    
    # Ensure Order_Value_INR exists (merge from orders_df if needed)
    if 'Order_Value_INR' not in df.columns and orders_df is not None:
        df = df.merge(
            orders_df[['Order_ID', 'Order_Value_INR']],
            on='Order_ID',
            how='left'
        )
    
    # Risk score handling
    if 'risk_score' not in df.columns and 'Delay_Probability' in df.columns:
        df['risk_score'] = df['Delay_Probability']
    elif 'risk_score' not in df.columns:
        df['risk_score'] = np.random.uniform(0.1, 0.9, size=len(df))
    
    # High-risk orders subset
    high_risk = df[(df['risk_score'] > risk_threshold) & df['Order_Value_INR'].notna()].copy()
    high_risk_orders = int(len(high_risk))
    
    # Business assumptions
    prevention_assumption = 0.4  # 40% of at-risk value can be saved
    intervention_cost_per_order = 200.0
    
    # Calculations
    value_at_risk = float((high_risk['Order_Value_INR'] * high_risk['risk_score']).sum())
    potential_savings = value_at_risk * prevention_assumption
    intervention_cost = intervention_cost_per_order * high_risk_orders
    net_benefit = potential_savings - intervention_cost
    roi_percentage = (net_benefit / intervention_cost * 100) if intervention_cost > 0 else 0.0
    
    # Return summary dict matching UI expectations
    return {
        'potential_savings': potential_savings,
        'roi_percentage': roi_percentage,
        'net_benefit': net_benefit,
        'intervention_cost': intervention_cost,
        'high_risk_orders': high_risk_orders,
        'prevention_assumption': prevention_assumption,
        'value_at_risk': value_at_risk,
        'net_value': net_benefit,
    }


def identify_problem_routes(df):
    """Identify routes with highest delay rates"""
    if df is None or len(df) == 0:
        return pd.DataFrame({
            'Route': ['Mumbai-Delhi', 'Delhi-Chennai', 'Bangalore-Mumbai'],
            'Origin': ['Mumbai', 'Delhi', 'Bangalore'],
            'Destination': ['Delhi', 'Chennai', 'Mumbai'],
            'delay_rate': [0.25, 0.35, 0.15],
            'avg_delay_days': [1.2, 1.8, 0.8],
            'total_orders': [120, 85, 150],
            'avg_traffic': [45, 60, 30]
        })
    
    # Aggregate by route and compute metrics used by UI
    agg = {
        'is_delayed': 'mean',        # will be renamed to delay_rate
        'delay_days': 'mean',        # will be renamed to avg_delay_days
        'Order_ID': 'count'          # will be renamed to total_orders
    }
    # Include traffic metric if available
    if 'Traffic_Delay_Minutes' in df.columns:
        agg['Traffic_Delay_Minutes'] = 'mean'  # will be renamed to avg_traffic
    
    routes = df.groupby(['Origin', 'Destination']).agg(agg).reset_index()
    
    # Rename columns to match UI expectations
    rename_map = {
        'is_delayed': 'delay_rate',
        'delay_days': 'avg_delay_days',
        'Order_ID': 'total_orders',
        'Traffic_Delay_Minutes': 'avg_traffic'
    }
    routes = routes.rename(columns=rename_map)
    
    # Create a human-readable route label
    routes['Route'] = routes['Origin'].astype(str) + '-' + routes['Destination'].astype(str)
    
    # Ensure avg_traffic exists even if source column was missing
    if 'avg_traffic' not in routes.columns:
        routes['avg_traffic'] = 0
    
    # Sort by delay rate descending
    routes = routes.sort_values('delay_rate', ascending=False)
    
    return routes


def generate_actionable_recommendations(carrier_stats, problem_routes, predictions=None):
    """Generate specific recommendations based on carrier stats, problem routes, and predictions"""
    recommendations = []
    
    # Carrier recommendations
    if carrier_stats is not None and len(carrier_stats) > 0:
        best_carrier = carrier_stats.iloc[0]['Carrier']
        worst_carrier = carrier_stats.iloc[-1]['Carrier']
        recommendations.append(f"🚚 Switch high-value shipments from {worst_carrier} to {best_carrier} to improve on-time delivery")
        recommendations.append(f"📊 Negotiate better rates with {best_carrier} based on increased volume")
    
    # Route recommendations
    if problem_routes is not None and len(problem_routes) > 0:
        worst_route = problem_routes.iloc[0]
        recommendations.append(f"🛣️ Investigate delays on {worst_route['Origin']} to {worst_route['Destination']} route")
        recommendations.append(f"🕒 Add buffer time for shipments on high-risk routes")
    
    # General recommendations
    recommendations.append("💼 Implement real-time tracking for all high-value shipments")
    recommendations.append("📱 Set up automated customer notifications for potential delays")
    recommendations.append("🔄 Review packaging standards for fragile items")
    
    return recommendations