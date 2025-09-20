import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc, 
    precision_recall_curve, f1_score, accuracy_score, precision_score, recall_score
)
from sklearn.preprocessing import LabelBinarizer
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
import json
import os
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

class ModelVisualizer:
    def __init__(self, exports_path="exports", data_path="data"):
        self.exports_path = exports_path
        self.data_path = data_path
        self.models = {}
        self.test_data = None
        self.test_labels = None
        
    def load_models(self):
        """Load all models and preprocessors from exports folder"""
        try:
            print("Loading models from exports folder...")
            
            # Load Random Forest components
            self.models['rf_model'] = joblib.load(os.path.join(self.exports_path, 'random_forest.joblib'))
            self.models['rf_scaler'] = joblib.load(os.path.join(self.exports_path, 'rf_scaler.joblib'))
            self.models['rf_label_encoder'] = joblib.load(os.path.join(self.exports_path, 'rf_label_encoder.joblib'))
            
            # Load Autoencoder components
            self.models['autoencoder'] = load_model(os.path.join(self.exports_path, 'autoencoder.h5'), compile=False)
            self.models['ae_scaler'] = joblib.load(os.path.join(self.exports_path, 'ae_scaler.joblib'))
            
            # Load thresholds
            with open(os.path.join(self.exports_path, 'thresholds.json'), 'r') as f:
                self.models['thresholds'] = json.load(f)
            
            print("✓ All models loaded successfully!")
            return True
            
        except FileNotFoundError as e:
            print(f"Error loading models: {e}")
            return False
            
    def load_test_data(self):
        """Load test data for evaluation"""
        try:
            # Try to load from splits first
            test_file = os.path.join(self.data_path, 'splits', 'test.csv')
            if os.path.exists(test_file):
                data = pd.read_csv(test_file)
                print(f"✓ Loaded test data from splits: {data.shape}")
            else:
                # Fallback to network_log.csv
                data = pd.read_csv(os.path.join(self.data_path, 'network_log.csv'))
                print(f"✓ Loaded test data from network_log: {data.shape}")
            
            # Clean column names
            data.columns = data.columns.str.strip()
            
            # Separate features and labels
            if 'Label' in data.columns:
                self.test_labels = data['Label']
                self.test_data = data.drop('Label', axis=1)
            else:
                print("Warning: No 'Label' column found. Using dummy labels.")
                self.test_labels = pd.Series(['BENIGN'] * len(data))
                self.test_data = data
            
            # Ensure feature order matches training
            train_features = self.models['rf_scaler'].feature_names_in_
            self.test_data = self.test_data[train_features]
            
            print(f"✓ Test data prepared: {self.test_data.shape[0]} samples, {self.test_data.shape[1]} features")
            return True
            
        except Exception as e:
            print(f"Error loading test data: {e}")
            return False
    
    def evaluate_random_forest(self):
        """Evaluate Random Forest model and create visualizations"""
        print("\n" + "="*60)
        print("RANDOM FOREST EVALUATION")
        print("="*60)
        
        # Prepare data
        X_test_scaled = self.models['rf_scaler'].transform(self.test_data)
        y_test_encoded = self.models['rf_label_encoder'].transform(self.test_labels)
        
        # Make predictions
        y_pred = self.models['rf_model'].predict(X_test_scaled)
        y_pred_proba = self.models['rf_model'].predict_proba(X_test_scaled)
        
        # Convert predictions back to labels
        y_pred_labels = self.models['rf_label_encoder'].inverse_transform(y_pred)
        
        # Calculate metrics
        accuracy = accuracy_score(self.test_labels, y_pred_labels)
        f1 = f1_score(self.test_labels, y_pred_labels, average='weighted')
        precision = precision_score(self.test_labels, y_pred_labels, average='weighted')
        recall = recall_score(self.test_labels, y_pred_labels, average='weighted')
        
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Random Forest Model Performance', fontsize=16, fontweight='bold')
        
        # 1. Confusion Matrix
        cm = confusion_matrix(self.test_labels, y_pred_labels)
        labels = self.models['rf_label_encoder'].classes_
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels, ax=axes[0,0])
        axes[0,0].set_title('Confusion Matrix')
        axes[0,0].set_xlabel('Predicted Label')
        axes[0,0].set_ylabel('True Label')
        
        # 2. ROC Curve (for binary classification)
        if len(labels) == 2:
            fpr, tpr, _ = roc_curve(y_test_encoded, y_pred_proba[:, 1])
            roc_auc = auc(fpr, tpr)
            
            axes[0,1].plot(fpr, tpr, color='darkorange', lw=2, 
                          label=f'ROC curve (AUC = {roc_auc:.2f})')
            axes[0,1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            axes[0,1].set_xlim([0.0, 1.0])
            axes[0,1].set_ylim([0.0, 1.05])
            axes[0,1].set_xlabel('False Positive Rate')
            axes[0,1].set_ylabel('True Positive Rate')
            axes[0,1].set_title('ROC Curve')
            axes[0,1].legend(loc="lower right")
        else:
            # Multi-class ROC
            lb = LabelBinarizer()
            y_test_bin = lb.fit_transform(self.test_labels)
            
            for i, label in enumerate(labels):
                if i < y_pred_proba.shape[1]:
                    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
                    roc_auc = auc(fpr, tpr)
                    axes[0,1].plot(fpr, tpr, lw=2, 
                                  label=f'{label} (AUC = {roc_auc:.2f})')
            
            axes[0,1].plot([0, 1], [0, 1], 'k--', lw=2)
            axes[0,1].set_xlabel('False Positive Rate')
            axes[0,1].set_ylabel('True Positive Rate')
            axes[0,1].set_title('Multi-class ROC Curves')
            axes[0,1].legend(loc="lower right")
        
        # 3. Feature Importance
        if hasattr(self.models['rf_model'], 'feature_importances_'):
            importances = self.models['rf_model'].feature_importances_
            feature_names = self.models['rf_scaler'].feature_names_in_
            
            # Get top 10 features
            indices = np.argsort(importances)[::-1][:10]
            
            axes[1,0].bar(range(len(indices)), importances[indices])
            axes[1,0].set_title('Top 10 Feature Importances')
            axes[1,0].set_xlabel('Features')
            axes[1,0].set_ylabel('Importance')
            axes[1,0].set_xticks(range(len(indices)))
            axes[1,0].set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
        
        # 4. Classification Report as heatmap
        report = classification_report(self.test_labels, y_pred_labels, output_dict=True)
        report_df = pd.DataFrame(report).iloc[:-1, :].T
        
        sns.heatmap(report_df.iloc[:-3], annot=True, fmt='.3f', cmap='YlOrRd', ax=axes[1,1])
        axes[1,1].set_title('Classification Report')
        axes[1,1].set_xlabel('Metrics')
        axes[1,1].set_ylabel('Classes')
        
        plt.tight_layout()
        plt.savefig('rf_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'precision': precision,
            'recall': recall
        }
    
    def evaluate_autoencoder(self):
        """Evaluate Autoencoder model for anomaly detection"""
        print("\n" + "="*60)
        print("AUTOENCODER EVALUATION")
        print("="*60)
        
        # Prepare data
        X_test_scaled = self.models['ae_scaler'].transform(self.test_data)
        
        # Get reconstruction errors
        reconstructed = self.models['autoencoder'].predict(X_test_scaled, verbose=0)
        reconstruction_errors = np.mean(np.square(X_test_scaled - reconstructed), axis=1)
        
        # Get threshold
        threshold = self.models['thresholds'].get('autoencoder', 0.9)
        
        # Create binary predictions (anomaly vs normal)
        y_pred_ae = (reconstruction_errors > threshold).astype(int)
        y_true_ae = (self.test_labels != 'BENIGN').astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_true_ae, y_pred_ae)
        f1 = f1_score(y_true_ae, y_pred_ae)
        precision = precision_score(y_true_ae, y_pred_ae)
        recall = recall_score(y_true_ae, y_pred_ae)
        
        print(f"Threshold: {threshold:.4f}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Autoencoder Anomaly Detection Performance', fontsize=16, fontweight='bold')
        
        # 1. Reconstruction Error Distribution
        benign_errors = reconstruction_errors[self.test_labels == 'BENIGN']
        anomaly_errors = reconstruction_errors[self.test_labels != 'BENIGN']
        
        axes[0,0].hist(benign_errors, bins=50, alpha=0.7, label='Benign', color='blue')
        axes[0,0].hist(anomaly_errors, bins=50, alpha=0.7, label='Anomaly', color='red')
        axes[0,0].axvline(threshold, color='black', linestyle='--', label=f'Threshold: {threshold:.4f}')
        axes[0,0].set_xlabel('Reconstruction Error')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].set_title('Reconstruction Error Distribution')
        axes[0,0].legend()
        axes[0,0].set_yscale('log')
        
        # 2. ROC Curve
        fpr, tpr, thresholds_roc = roc_curve(y_true_ae, reconstruction_errors)
        roc_auc = auc(fpr, tpr)
        
        axes[0,1].plot(fpr, tpr, color='darkorange', lw=2, 
                      label=f'ROC curve (AUC = {roc_auc:.3f})')
        axes[0,1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[0,1].set_xlim([0.0, 1.0])
        axes[0,1].set_ylim([0.0, 1.05])
        axes[0,1].set_xlabel('False Positive Rate')
        axes[0,1].set_ylabel('True Positive Rate')
        axes[0,1].set_title('ROC Curve')
        axes[0,1].legend(loc="lower right")
        
        # 3. Precision-Recall Curve
        precision_curve, recall_curve, thresholds_pr = precision_recall_curve(y_true_ae, reconstruction_errors)
        pr_auc = auc(recall_curve, precision_curve)
        
        axes[1,0].plot(recall_curve, precision_curve, color='blue', lw=2,
                      label=f'PR curve (AUC = {pr_auc:.3f})')
        axes[1,0].set_xlabel('Recall')
        axes[1,0].set_ylabel('Precision')
        axes[1,0].set_title('Precision-Recall Curve')
        axes[1,0].legend(loc="lower left")
        
        # 4. Confusion Matrix
        cm = confusion_matrix(y_true_ae, y_pred_ae)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Anomaly'], 
                   yticklabels=['Normal', 'Anomaly'], ax=axes[1,1])
        axes[1,1].set_title('Confusion Matrix')
        axes[1,1].set_xlabel('Predicted')
        axes[1,1].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('autoencoder_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'precision': precision,
            'recall': recall,
            'auc_roc': roc_auc,
            'auc_pr': pr_auc
        }
    
    def create_comparison_plot(self, rf_metrics, ae_metrics):
        """Create a comparison plot of both models"""
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        # Prepare data for comparison
        metrics = ['accuracy', 'f1_score', 'precision', 'recall']
        rf_values = [rf_metrics[metric] for metric in metrics]
        ae_values = [ae_metrics[metric] for metric in metrics]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, rf_values, width, label='Random Forest', color='skyblue')
        bars2 = ax.bar(x + width/2, ae_values, width, label='Autoencoder', color='lightcoral')
        
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
        ax.legend()
        ax.set_ylim(0, 1.1)
        
        # Add value labels on bars
        def autolabel(bars):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom')
        
        autolabel(bars1)
        autolabel(bars2)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print comparison table
        comparison_df = pd.DataFrame({
            'Random Forest': rf_values,
            'Autoencoder': ae_values
        }, index=[m.replace('_', ' ').title() for m in metrics])
        
        print("\nPerformance Comparison Table:")
        print(comparison_df.round(4))
    
    def run_full_evaluation(self):
        """Run complete evaluation pipeline"""
        print("🚀 Starting MIL-SHIELD Model Evaluation")
        print("="*60)
        
        # Load models and data
        if not self.load_models():
            return
        if not self.load_test_data():
            return
        
        # Evaluate both models
        rf_metrics = self.evaluate_random_forest()
        ae_metrics = self.evaluate_autoencoder()
        
        # Create comparison
        self.create_comparison_plot(rf_metrics, ae_metrics)
        
        print("\n✅ Evaluation complete!")
        print(f"📊 Plots saved: rf_evaluation.png, autoencoder_evaluation.png, model_comparison.png")
        
        return rf_metrics, ae_metrics

if __name__ == "__main__":
    # Create visualizer instance
    visualizer = ModelVisualizer()
    
    # Run full evaluation
    try:
        rf_results, ae_results = visualizer.run_full_evaluation()
    except Exception as e:
        print(f"Error during evaluation: {e}")
        print("Please ensure all required files are present in the exports and data directories.")