"""
visualizations.py

Chart creation functions using Plotly
"""

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


def plot_carrier_performance(carrier_stats):
    """
    Bar chart comparing carrier on-time rates
    """
    fig = px.bar(
        carrier_stats,
        x='Carrier',
        y='on_time_rate',
        title='🚚 Carrier On-Time Performance',
        labels={'on_time_rate': 'On-Time Rate (%)', 'Carrier': 'Carrier'},
        color='on_time_rate',
        color_continuous_scale='RdYlGn',
        text='on_time_rate'
    )
    
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(
        showlegend=False,
        height=400,
        yaxis_range=[0, 100]
    )
    
    return fig


def plot_cost_vs_performance(carrier_stats):
    """
    Scatter plot: Cost vs Performance
    """
    # Choose available columns dynamically
    x_col = 'avg_cost' if 'avg_cost' in carrier_stats.columns else 'cost_efficiency'
    size_col = 'total_orders' if 'total_orders' in carrier_stats.columns else None
    
    labels = {
        x_col: 'Average Cost (₹)' if x_col == 'avg_cost' else 'Cost per KM (₹)',
        'on_time_rate': 'On-Time Rate (%)'
    }
    
    scatter_kwargs = {
        'data_frame': carrier_stats,
        'x': x_col,
        'y': 'on_time_rate',
        'text': 'Carrier',
        'title': '💰 Cost vs Performance Analysis',
        'labels': labels,
        'color': 'on_time_rate',
        'color_continuous_scale': 'RdYlGn'
    }
    if size_col:
        scatter_kwargs['size'] = size_col
    
    fig = px.scatter(**scatter_kwargs)
    
    fig.update_traces(textposition='top center')
    fig.update_layout(height=400)
    
    return fig


def plot_risk_distribution(predictions_df):
    """
    Histogram of delay risk scores
    """
    fig = px.histogram(
        predictions_df,
        x='Risk_Score',
        nbins=20,
        title='📊 Risk Score Distribution',
        labels={'Risk_Score': 'Delay Risk Score (0-100)', 'count': 'Number of Orders'},
        color_discrete_sequence=['#FF6B6B']
    )
    
    fig.update_layout(
        showlegend=False,
        height=350
    )
    
    return fig


def plot_confusion_matrix(cm, labels=['On-Time', 'Delayed']):
    """
    Heatmap confusion matrix
    """
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 16}
    ))
    
    fig.update_layout(
        title='🎯 Model Confusion Matrix',
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=400
    )
    
    return fig


def plot_feature_importance(feature_importance_df, top_n=10):
    """
    Horizontal bar chart of feature importance
    """
    top_features = feature_importance_df.head(top_n)
    
    fig = px.bar(
        top_features,
        x='importance',
        y='feature',
        orientation='h',
        title=f'🔍 Top {top_n} Most Important Features',
        labels={'importance': 'Importance Score', 'feature': 'Feature'},
        color='importance',
        color_continuous_scale='Viridis'
    )
    
    fig.update_layout(
        showlegend=False,
        height=400,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    return fig


def plot_roc_curve(fpr, tpr, auc_score):
    """
    ROC curve
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {auc_score:.3f})',
        line=dict(color='darkorange', width=2)
    ))
    
    # Diagonal line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='navy', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title='📈 ROC Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        height=400,
        showlegend=True
    )
    
    return fig


def plot_feature_importance_story(feature_importance_df, top_n=5):
    """
    Create a visual story explaining feature importance
    """
    # Get top features
    top_features = feature_importance_df.head(top_n).copy()
    
    # Create subplot with 1 row and 1 column
    fig = make_subplots(rows=1, cols=1)
    
    # Add horizontal bar chart
    fig.add_trace(
        go.Bar(
            y=top_features['feature'],
            x=top_features['importance'],
            orientation='h',
            marker=dict(
                color=top_features['importance'],
                colorscale='Viridis',
                colorbar=dict(title='Importance')
            ),
            name='Feature Importance'
        )
    )
    
    # Update layout
    fig.update_layout(
        title='📊 Feature Importance Story',
        xaxis_title='Importance Score',
        yaxis_title='Feature',
        height=500,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    return fig


def plot_roi_analysis(business_impact=None):
    """
    Create ROI analysis visualization
    """
    # Create default values if business_impact is None or missing keys
    if business_impact is None:
        business_impact = {}
    
    # Create a figure with secondary y-axis
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add bar chart for costs and savings
    categories = ['Intervention Cost', 'Potential Savings', 'Net Benefit']
    values = [
        business_impact.get('intervention_cost', 10000),
        business_impact.get('value_at_risk', 25000),  # Changed from potential_savings
        business_impact.get('net_value', 15000)       # Changed from net_benefit
    ]
    
    fig.add_trace(
        go.Bar(
            x=categories,
            y=values,
            marker_color=['#FF9999', '#66B2FF', '#99CC99'],
            name='Amount (₹)'
        ),
        secondary_y=False
    )
    
    # Add line for ROI percentage
    roi_percentage = 150
    if 'intervention_cost' in business_impact and business_impact['intervention_cost'] > 0:
        if 'net_value' in business_impact:
            roi_percentage = (business_impact['net_value'] / business_impact['intervention_cost']) * 100
        elif 'value_at_risk' in business_impact and 'intervention_cost' in business_impact:
            roi_percentage = ((business_impact['value_at_risk'] - business_impact['intervention_cost']) / 
                             business_impact['intervention_cost']) * 100
    
    fig.add_trace(
        go.Scatter(
            x=categories,
            y=[0, 0, roi_percentage],
            mode='markers',
            marker=dict(size=15, symbol='star', color='gold'),
            name='ROI (%)'
        ),
        secondary_y=True
    )
    
    # Update layout
    fig.update_layout(
        title='💰 ROI Analysis',
        height=400
    )
    
    # Update axes
    fig.update_yaxes(title_text="Amount (₹)", secondary_y=False)
    fig.update_yaxes(title_text="ROI (%)", secondary_y=True)
    
    return fig


def create_metric_card(title, value, delta=None, prefix="", suffix=""):
    """
    Helper function for Streamlit metrics
    """
    return {
        'title': title,
        'value': f"{prefix}{value}{suffix}",
        'delta': delta
    }


# Quick test
if __name__ == "__main__":
    print("visualizations.py loaded successfully!")