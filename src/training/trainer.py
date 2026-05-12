import mlflow
import mlflow.sklearn
import mlflow.lightgbm
import mlflow.xgboost
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve
)
from dataclasses import dataclass
from typing import Dict, Any, Optional
from pathlib import Path
import tempfile

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


@dataclass
class ExperimentResult:
    best_model_name: str
    best_run_id: str
    best_roc_auc: float
    all_results: dict[str, dict]
    experiment_id: str


class ModelTrainer:
    MODELS_TO_TRY = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "lightgbm": LGBMClassifier(n_estimators=500, learning_rate=0.05, random_state=42, verbose=-1),
        "xgboost": XGBClassifier(n_estimators=500, learning_rate=0.05,
                                 use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    def __init__(self, feature_names: Optional[list[str]] = None):
        self.feature_names = feature_names

    def run_experiment(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        experiment_name: str
    ) -> ExperimentResult:
        mlflow.set_experiment(experiment_name)
        experiment = mlflow.get_experiment_by_name(experiment_name)
        experiment_id = experiment.experiment_id

        all_results = {}
        best_roc_auc = -1.0
        best_model_name = None
        best_run_id = None

        for model_name, model in self.MODELS_TO_TRY.items():
            with mlflow.start_run(run_name=model_name) as run:
                run_id = run.info.run_id

                model.fit(X_train, y_train)

                y_pred = model.predict(X_val)
                y_pred_proba = model.predict_proba(X_val)[:, 1]

                metrics = {
                    "accuracy": accuracy_score(y_val, y_pred),
                    "precision": precision_score(y_val, y_pred),
                    "recall": recall_score(y_val, y_pred),
                    "f1": f1_score(y_val, y_pred),
                    "roc_auc": roc_auc_score(y_val, y_pred_proba),
                    "average_precision": average_precision_score(y_val, y_pred_proba)
                }

                mlflow.log_metrics(metrics)
                mlflow.log_params(model.get_params())

                if "lightgbm" in model_name:
                    mlflow.lightgbm.log_model(model, "model")
                elif "xgboost" in model_name:
                    mlflow.xgboost.log_model(model, "model")
                else:
                    mlflow.sklearn.log_model(model, "model")

                self._log_feature_importance(model, model_name)
                self._log_confusion_matrix(y_val, y_pred, model_name)
                self._log_roc_curve(y_val, y_pred_proba, model_name)

                all_results[model_name] = metrics

                if metrics["roc_auc"] > best_roc_auc:
                    best_roc_auc = metrics["roc_auc"]
                    best_model_name = model_name
                    best_run_id = run_id

        return ExperimentResult(
            best_model_name=best_model_name,
            best_run_id=best_run_id,
            best_roc_auc=best_roc_auc,
            all_results=all_results,
            experiment_id=experiment_id
        )

    def register_model(
        self,
        run_id: str,
        model_name: str,
        alias: str
    ):
        model_uri = f"runs:/{run_id}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=model_name)
        
        client = mlflow.tracking.MlflowClient()
        client.set_registered_model_alias(
            name=model_name,
            alias=alias,
            version=mv.version
        )
        
        run = mlflow.get_run(run_id)
        metrics_summary = ", ".join([f"{k}={v:.4f}" for k, v in run.data.metrics.items()])
        client.update_model_version(
            name=model_name,
            version=mv.version,
            description=f"Model trained with metrics: {metrics_summary}"
        )
        
        return mv

    def _log_feature_importance(self, model, model_name: str):
        if hasattr(model, "feature_importances_"):
            plt.figure(figsize=(10, 8))
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            if self.feature_names:
                features = [self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}" for i in indices]
            else:
                features = [f"feature_{i}" for i in indices]
            
            plt.title(f"Feature Importances ({model_name})")
            plt.bar(range(min(20, len(importances))), importances[indices[:20]], align="center")
            plt.xticks(range(min(20, len(importances))), features[:20], rotation=45, ha="right")
            plt.tight_layout()
            
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                plt.savefig(tmp.name)
                tmp_path = tmp.name
            
            mlflow.log_artifact(tmp_path, "plots")
            plt.close()
            Path(tmp_path).unlink()

    def _log_confusion_matrix(self, y_true, y_pred, model_name: str):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                    xticklabels=["No Churn", "Churn"],
                    yticklabels=["No Churn", "Churn"])
        plt.title(f"Confusion Matrix ({model_name})")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            plt.savefig(tmp.name)
            tmp_path = tmp.name
        
        mlflow.log_artifact(tmp_path, "plots")
        plt.close()
        Path(tmp_path).unlink()

    def _log_roc_curve(self, y_true, y_pred_proba, model_name: str):
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc_score(y_true, y_pred_proba):.4f})")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve ({model_name})")
        plt.legend()
        
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            plt.savefig(tmp.name)
            tmp_path = tmp.name
        
        mlflow.log_artifact(tmp_path, "plots")
        plt.close()
        Path(tmp_path).unlink()
