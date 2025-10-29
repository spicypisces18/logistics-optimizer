"""
ml_models.py

Machine Learning models for predicting delivery delays
Includes Random Forest, Logistic Regression, and Linear Regression

Author: Kunjika Nagpal
Date: October 29, 2025
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report,
    mean_squared_error, r2_score
)
import joblib
import warnings
warnings.filterwarnings('ignore')


class DelayPredictor:
    """
    ML models for predicting delivery delays
    """
    
    def __init__(self):
        """
        Initialize the predictor with three models
        """
        # Classification models
        self.random_forest = None
        self.logistic_regression = None
        
        # Regression model (for predicting exact days)
        self.linear_regression = None
        
        # Model performance metrics
        self.metrics = {}
        
        # Feature importance
        self.feature_importance = None
        
        # ROC curve data
        self.roc_data = {}
        
        print("DelayPredictor initialized")
    
    
    def train_random_forest(self, X_train, y_train, n_estimators=100, random_state=42):
        """
        Train Random Forest Classifier
        
        Args:
            X_train: Training features
            y_train: Training labels (binary: 0=On-Time, 1=Delayed)
            n_estimators: Number of trees
            random_state: Random seed for reproducibility
        """
        print("\n Training Random Forest Classifier...")
        
        # Initialize model
        self.random_forest = RandomForestClassifier(
            n_estimators=200,          
            max_depth=15,              
            min_samples_split=3,       
            min_samples_leaf=1,        
            max_features='sqrt',       
           class_weight='balanced',   
           random_state=random_state,
            n_jobs=-1
    )

        # Train model
        self.random_forest.fit(X_train, y_train)
        
        # Get feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.random_forest.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("Random Forest trained successfully!")
        print(f"  • Number of trees: {n_estimators}")
        print(f"  • Max depth: 10")
        
        # Show top 5 most important features
        print("\n🔝 Top 5 Most Important Features:")
        for idx, row in self.feature_importance.head(5).iterrows():
            print(f"  {idx+1}. {row['feature']}: {row['importance']:.4f}")
        
        return self.random_forest

    def train_adaboost(self, X_train, y_train, n_estimators=100, random_state=42):
        """
        Train AdaBoost Classifier
        """
        from sklearn.ensemble import AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier
        
        print("\n Training AdaBoost Classifier...")
        
        # AdaBoost with decision tree base
        self.adaboost = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3),
            n_estimators=n_estimators,
            learning_rate=1.0,
            random_state=random_state
        )
        
        self.adaboost.fit(X_train, y_train)
        
        print("AdaBoost trained successfully!")
        
        return self.adaboost
    
    
    def train_logistic_regression(self, X_train, y_train, random_state=42):
        """
        Train Logistic Regression (baseline comparison)
        
        Args:
            X_train: Training features
            y_train: Training labels
            random_state: Random seed
        """
        print("\n Training Logistic Regression...")
        
        # Initialize model
        self.logistic_regression = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            solver='lbfgs'
        )
        
        # Train model
        self.logistic_regression.fit(X_train, y_train)
        
        print("Logistic Regression trained successfully!")
        
        return self.logistic_regression
    
    
    def train_linear_regression(self, X_train, y_train_days):
        """
        Train Linear Regression to predict actual delay days
        
        Args:
            X_train: Training features
            y_train_days: Actual delay days (continuous variable)
        """
        print("\nTraining Linear Regression (for delay days prediction)")
        
        # Initialize model
        self.linear_regression = LinearRegression()
        
        # Train model
        self.linear_regression.fit(X_train, y_train_days)
        
        print("Linear Regression trained successfully!")
        
        return self.linear_regression
    
    
    def evaluate_models(self, X_test, y_test, y_test_days=None):
        """
        Evaluate all models and store metrics
        
        Args:
            X_test: Test features
            y_test: Test labels (binary)
            y_test_days: Test delay days (for regression)
        """
        print("\nEVALUATING MODELS")
        print("="*60)
        
        # ===== RANDOM FOREST EVALUATION =====
        if self.random_forest is not None:
            print("\n Random Forest Performance:")
            
            # Predictions
            y_pred_rf = self.random_forest.predict(X_test)
            y_pred_proba_rf = self.random_forest.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            rf_metrics = {
                'accuracy': accuracy_score(y_test, y_pred_rf),
                'precision': precision_score(y_test, y_pred_rf, zero_division=0),
                'recall': recall_score(y_test, y_pred_rf, zero_division=0),
                'f1_score': f1_score(y_test, y_pred_rf, zero_division=0)
            }
            
            self.metrics['random_forest'] = rf_metrics
            
            print(f"  • Accuracy:  {rf_metrics['accuracy']:.2%}")
            print(f"  • Precision: {rf_metrics['precision']:.2%}")
            print(f"  • Recall:    {rf_metrics['recall']:.2%}")
            print(f"  • F1-Score:  {rf_metrics['f1_score']:.2%}")
            
            # Confusion Matrix
            cm_rf = confusion_matrix(y_test, y_pred_rf)
            self.metrics['random_forest']['confusion_matrix'] = cm_rf
            
            print(f"\n  Confusion Matrix:")
            print(f"    TN: {cm_rf[0,0]:3d}  |  FP: {cm_rf[0,1]:3d}")
            print(f"    FN: {cm_rf[1,0]:3d}  |  TP: {cm_rf[1,1]:3d}")
            
            # ROC Curve
            fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
            roc_auc_rf = auc(fpr_rf, tpr_rf)
            self.roc_data['random_forest'] = {
                'fpr': fpr_rf,
                'tpr': tpr_rf,
                'auc': roc_auc_rf
            }
            print(f"  • ROC AUC:   {roc_auc_rf:.2%}")
        
        
        # ===== LOGISTIC REGRESSION EVALUATION =====
        if self.logistic_regression is not None:
            print("\n Logistic Regression Performance:")
            
            # Predictions
            y_pred_lr = self.logistic_regression.predict(X_test)
            y_pred_proba_lr = self.logistic_regression.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            lr_metrics = {
                'accuracy': accuracy_score(y_test, y_pred_lr),
                'precision': precision_score(y_test, y_pred_lr, zero_division=0),
                'recall': recall_score(y_test, y_pred_lr, zero_division=0),
                'f1_score': f1_score(y_test, y_pred_lr, zero_division=0)
            }
            
            self.metrics['logistic_regression'] = lr_metrics
            
            print(f"  • Accuracy:  {lr_metrics['accuracy']:.2%}")
            print(f"  • Precision: {lr_metrics['precision']:.2%}")
            print(f"  • Recall:    {lr_metrics['recall']:.2%}")
            print(f"  • F1-Score:  {lr_metrics['f1_score']:.2%}")
            
            # Confusion Matrix
            cm_lr = confusion_matrix(y_test, y_pred_lr)
            self.metrics['logistic_regression']['confusion_matrix'] = cm_lr
            
            # ROC Curve
            fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
            roc_auc_lr = auc(fpr_lr, tpr_lr)
            self.roc_data['logistic_regression'] = {
                'fpr': fpr_lr,
                'tpr': tpr_lr,
                'auc': roc_auc_lr
            }
            print(f"  • ROC AUC:   {roc_auc_lr:.2%}")
        
            # ===== ADABOOST EVALUATION ===== (ADD THIS BLOCK)
        if self.adaboost is not None:
            print("\n AdaBoost Performance:")
            
            # Predictions
            y_pred_ada = self.adaboost.predict(X_test)
            y_pred_proba_ada = self.adaboost.predict_proba(X_test)[:, 1]
        
            # Calculate metrics
            ada_metrics = {
                'accuracy': accuracy_score(y_test, y_pred_ada),
                'precision': precision_score(y_test, y_pred_ada, zero_division=0),
                'recall': recall_score(y_test, y_pred_ada, zero_division=0),
                'f1_score': f1_score(y_test, y_pred_ada, zero_division=0)
            }
            
            self.metrics['adaboost'] = ada_metrics
            
            print(f"  • Accuracy:  {ada_metrics['accuracy']:.2%}")
            print(f"  • Precision: {ada_metrics['precision']:.2%}")
            print(f"  • Recall:    {ada_metrics['recall']:.2%}")
            print(f"  • F1-Score:  {ada_metrics['f1_score']:.2%}")
            
            # Confusion Matrix
            cm_ada = confusion_matrix(y_test, y_pred_ada)
            self.metrics['adaboost']['confusion_matrix'] = cm_ada
            
            print(f"\n  Confusion Matrix:")
            print(f"    TN: {cm_ada[0,0]:3d}  |  FP: {cm_ada[0,1]:3d}")
            print(f"    FN: {cm_ada[1,0]:3d}  |  TP: {cm_ada[1,1]:3d}")
            
            # ROC Curve
            fpr_ada, tpr_ada, _ = roc_curve(y_test, y_pred_proba_ada)
            roc_auc_ada = auc(fpr_ada, tpr_ada)
            self.roc_data['adaboost'] = {
                'fpr': fpr_ada,
                'tpr': tpr_ada,
                'auc': roc_auc_ada
            }
            print(f"  • ROC AUC:   {roc_auc_ada:.2%}")
    
        # ===== LINEAR REGRESSION EVALUATION =====
        if self.linear_regression is not None and y_test_days is not None:
            print("\n Linear Regression Performance (Delay Days):")
            
            # Predictions
            y_pred_days = self.linear_regression.predict(X_test)
            
            # Calculate metrics
            reg_metrics = {
                'mse': mean_squared_error(y_test_days, y_pred_days),
                'rmse': np.sqrt(mean_squared_error(y_test_days, y_pred_days)),
                'r2_score': r2_score(y_test_days, y_pred_days),
                'mae': np.mean(np.abs(y_test_days - y_pred_days))
            }
            
            self.metrics['linear_regression'] = reg_metrics
            
            print(f"  • R² Score:  {reg_metrics['r2_score']:.4f}")
            print(f"  • RMSE:      {reg_metrics['rmse']:.2f} days")
            print(f"  • MAE:       {reg_metrics['mae']:.2f} days")
        
        print("\n" + "="*60)
        print("MODEL EVALUATION COMPLETE.\n")
        
        return self.metrics
    
    
    def predict_delay_probability(self, X):
        """
        Predict probability of delay using Random Forest
        
        Args:
            X: Features for prediction
            
        Returns:
            Array of delay probabilities (0 to 1)
        """
        if self.random_forest is None:
            raise ValueError("Random Forest not trained yet!")
        
        # Get probability of class 1 (Delayed)
        probabilities = self.random_forest.predict_proba(X)[:, 1]
        
        return probabilities
    
    
    def predict_delay_class(self, X):
        """
        Predict delay class (0=On-Time, 1=Delayed)
        
        Args:
            X: Features for prediction
            
        Returns:
            Array of predictions (0 or 1)
        """
        if self.random_forest is None:
            raise ValueError("Random Forest not trained yet!")
        
        predictions = self.random_forest.predict(X)
        
        return predictions
    
    
    def predict_delay_days(self, X):
        """
        Predict number of delay days using Linear Regression
        
        Args:
            X: Features for prediction
            
        Returns:
            Array of predicted delay days
        """
        if self.linear_regression is None:
            raise ValueError("Linear Regression not trained yet!")
        
        delay_days = self.linear_regression.predict(X)
        
        return delay_days
    
    
    def predict_with_confidence(self, X, order_ids=None):
        """
        Comprehensive prediction with all metrics
        
        Args:
            X: Features for prediction
            order_ids: Optional list of order IDs
            
        Returns:
            DataFrame with predictions and confidence scores
        """
        print("Making predictions...")
        
        # Get predictions from all models
        delay_probability = self.predict_delay_probability(X)
        delay_class = self.predict_delay_class(X)
        
        # Try to get delay days prediction
        try:
            delay_days = self.predict_delay_days(X)
        except:
            delay_days = np.zeros(len(X))
        
        # Create results dataframe
        results = pd.DataFrame({
            'Order_ID': order_ids if order_ids is not None else range(len(X)),
            'Delay_Probability': delay_probability,
            'Will_Be_Delayed': delay_class,
            'Predicted_Delay_Days': delay_days,
            'Risk_Level': pd.cut(delay_probability, 
                                bins=[0, 0.3, 0.7, 1.0],
                                labels=['Low', 'Medium', 'High'])
        })
        
        # Add risk score (0-100)
        results['Risk_Score'] = (results['Delay_Probability'] * 100).round(0)
        
        print(f"Predictions complete for {len(results)} orders")
        
        return results
    
    
    def get_feature_importance(self, top_n=10):
        """
        Get top N most important features
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        if self.feature_importance is None:
            raise ValueError("Model not trained yet!")
        
        return self.feature_importance.head(top_n)
    
    
    def save_models(self, folder='models/'):
        """
        Save all trained models to disk
        
        Args:
            folder: Folder to save models
        """
        print(f"\nSaving models to {folder}")
        
        import os
        os.makedirs(folder, exist_ok=True)
        
        if self.random_forest is not None:
            joblib.dump(self.random_forest, f'{folder}random_forest_model.pkl')
        
        if self.logistic_regression is not None:
            joblib.dump(self.logistic_regression, f'{folder}logistic_model.pkl')
        
        if self.linear_regression is not None:
            joblib.dump(self.linear_regression, f'{folder}linear_regression_model.pkl')
        
        if self.adaboost is not None:
            joblib.dump(self.adaboost, f'{folder}adaboost_model.pkl')
            
        # Save feature importance
        if self.feature_importance is not None:
            self.feature_importance.to_csv(f'{folder}feature_importance.csv', index=False)
        
        # Save metrics
        if self.metrics:
            import json
            # Convert numpy arrays to lists for JSON serialization
            metrics_serializable = {}
            for model, model_metrics in self.metrics.items():
                metrics_serializable[model] = {}
                for key, value in model_metrics.items():
                    if isinstance(value, np.ndarray):
                        metrics_serializable[model][key] = value.tolist()
                    else:
                        metrics_serializable[model][key] = value
            
            with open(f'{folder}model_metrics.json', 'w') as f:
                json.dump(metrics_serializable, f, indent=2)
            print("Model metrics saved")
        
        print("All models saved successfully!\n")
    
    
    def load_models(self, folder='models/'):
        """
        Load trained models from disk
        
        Args:
            folder: Folder containing saved models
        """
        print(f"\n Loading models from {folder}...")
        
        try:
            self.random_forest = joblib.load(f'{folder}random_forest_model.pkl')
            print("Random Forest loaded")
        except:
            print("Random Forest not found")
        
        try:
            self.logistic_regression = joblib.load(f'{folder}logistic_model.pkl')
            print("Logistic Regression loaded")
        except:
            print("Logistic Regression not found")
        
        try:
            self.linear_regression = joblib.load(f'{folder}linear_regression_model.pkl')
            print("Linear Regression loaded")
        except:
            print("Linear Regression not found")
        
        try:
            self.feature_importance = pd.read_csv(f'{folder}feature_importance.csv')
            print("Feature importance loaded")
        except:
            print("Feature importance not found")
        
        print("Models loaded!\n")


# ===== TESTING FUNCTION =====


def test_ml_models():
    """
    Test function with AdaBoost included
    """
    print("\n🧪 TESTING ML MODELS MODULE (WITH ADABOOST)\n")
    print("="*60)
    
    from data_preparation import DataPreparation
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    
    # Prepare data
    dp = DataPreparation(data_folder='data')
    dp.prepare_all_data()
    # prepare_all_data already calls split_train_predict internally
    
    # Get training data
    X_train_full = dp.X_train
    y_train = dp.y_train
    y_train_days = dp.y_train_regression
    
    print(f"\n Using ALL {len(X_train_full)} samples for training")
    print(f"   (Cross-validation for robust evaluation)")
    
    # Initialize predictor
    predictor = DelayPredictor()
    
    # TRAIN ALL MODELS
    print("\n" + "="*60)
    print("TRAINING ALL MODELS")
    print("="*60)
    
    predictor.train_random_forest(X_train_full, y_train, n_estimators=200)
    predictor.train_logistic_regression(X_train_full, y_train)
    predictor.train_adaboost(X_train_full, y_train, n_estimators=100)
    predictor.train_linear_regression(X_train_full, y_train_days)
    
    # CROSS-VALIDATION EVALUATION
    print("\n" + "="*60)
    print("CROSS-VALIDATION EVALUATION (5-Fold)")
    print("="*60)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Random Forest CV
    print("\nRandom Forest:")
    rf_scores = cross_val_score(predictor.random_forest, X_train_full, y_train, 
                                 cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"   Accuracy: {rf_scores.mean():.2%} (+/- {rf_scores.std() * 2:.2%})")
    print(f"   Individual folds: {[f'{s:.2%}' for s in rf_scores]}")
    
    # Logistic Regression CV
    print("\nLogistic Regression:")
    lr_scores = cross_val_score(predictor.logistic_regression, X_train_full, y_train,
                                cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"   Accuracy: {lr_scores.mean():.2%} (+/- {lr_scores.std() * 2:.2%})")
    print(f"   Individual folds: {[f'{s:.2%}' for s in lr_scores]}")
    
    # AdaBoost CV
    print("\nAdaBoost:")
    ada_scores = cross_val_score(predictor.adaboost, X_train_full, y_train,
                                 cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"   Accuracy: {ada_scores.mean():.2%} (+/- {ada_scores.std() * 2:.2%})")
    print(f"   Individual folds: {[f'{s:.2%}' for s in ada_scores]}")
    
    # MODEL COMPARISON
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    results = [
        ('Random Forest', rf_scores.mean(), rf_scores.std()),
        ('Logistic Regression', lr_scores.mean(), lr_scores.std()),
        ('AdaBoost', ada_scores.mean(), ada_scores.std())
    ]
    
    # Sort by accuracy
    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    
    for i, (name, acc, std) in enumerate(results_sorted, 1):
        print(f"{i}. {name:20s} {acc:.2%} (+/- {std*2:.2%})")
    
    # Store metrics
    predictor.metrics = {
        'random_forest': {
            'accuracy': rf_scores.mean(),
            'std': rf_scores.std(),
            'cv_scores': rf_scores
        },
        'logistic_regression': {
            'accuracy': lr_scores.mean(),
            'std': lr_scores.std(),
            'cv_scores': lr_scores
        },
        'adaboost': {
            'accuracy': ada_scores.mean(),
            'std': ada_scores.std(),
            'cv_scores': ada_scores
        }
    }
    
    # PREDICTIONS ON IN-TRANSIT ORDERS
    print("\n" + "="*60)
    print("PREDICTIONS ON IN-TRANSIT ORDERS")
    print("="*60)
    
    X_predict = dp.X_predict
    predictions = predictor.predict_with_confidence(
        X_predict, 
        order_ids=dp.predict_orders['Order_ID'].values
    )
    
    print("\nSample Predictions (first 10):")
    print(predictions.head(10).to_string())
    
    print(f"\nRisk Distribution:")
    print(predictions['Risk_Level'].value_counts())
    
    # FEATURE IMPORTANCE
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    top_features = predictor.get_feature_importance(top_n=10)
    print("\nTop 10 Most Important Features:")
    for idx, row in top_features.iterrows():
        bar = '█' * int(row['importance'] * 100)
        print(f"  {row['feature']:25s} {row['importance']:.4f} {bar}")
    
    # SAVE MODELS
    predictor.save_models()
    
    # FINAL SUMMARY
    print("\n" + "="*60)
    print("ALL TESTS COMPLETE")
    print("="*60)
    
    best_model = results_sorted[0]
    print(f"\nBest Model: {best_model[0]}")
    print(f"   Accuracy: {best_model[1]:.2%}")
    print(f"   Confidence Interval: {best_model[1] - best_model[2]*2:.2%} to {best_model[1] + best_model[2]*2:.2%}")
    
    improvement = best_model[1] - results_sorted[-1][1]
    print(f"\nImprovement over worst model: +{improvement:.2%}")
    

    
    return predictor


# MAIN
if __name__ == "__main__":
    # Run tests
    predictor = test_ml_models()