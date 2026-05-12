import pandas as pd
import numpy as np
import joblib
import json
import structlog
from pathlib import Path
from typing import Tuple, List
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split


logger = structlog.get_logger()


NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges",
    "SeniorCitizen"
]

CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

TARGET = "Churn"


class FeaturePipeline:
    def __init__(self):
        self.pipeline = None
        self.numeric_features = NUMERIC_FEATURES
        self.categorical_features = CATEGORICAL_FEATURES
        self.target = TARGET
        self._feature_names_out = None

    def build_pipeline(self) -> Pipeline:
        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        column_transformer = ColumnTransformer([
            ('num', numerical_pipeline, self.numeric_features),
            ('cat', categorical_pipeline, self.categorical_features)
        ])

        self.pipeline = Pipeline(steps=[("preprocessor", column_transformer)])
        return self.pipeline

    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        return df

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        logger.info("Fitting and transforming feature pipeline")
        
        df = self._preprocess_data(df)
        
        X = df[self.numeric_features + self.categorical_features]
        y = (df[self.target] == "Yes").astype(int).values
        
        if self.pipeline is None:
            self.build_pipeline()
        
        X_transformed = self.pipeline.fit_transform(X)
        
        self._feature_names_out = self.get_feature_names()
        logger.info("Feature pipeline fitted and transformed", 
                    n_features=X_transformed.shape[1])
        
        return X_transformed, y

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise ValueError("Pipeline not fitted. Call fit_transform first.")
        
        logger.info("Transforming data with feature pipeline")
        
        df = self._preprocess_data(df)
        X = df[self.numeric_features + self.categorical_features]
        X_transformed = self.pipeline.transform(X)
        
        return X_transformed

    def get_feature_names(self) -> List[str]:
        if self.pipeline is None:
            raise ValueError("Pipeline not built or fitted.")
        
        if self._feature_names_out is not None:
            return self._feature_names_out
        
        preprocessor = self.pipeline.named_steps['preprocessor']
        return preprocessor.get_feature_names_out().tolist()

    def save(self, path: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info("Saving feature pipeline", path=path)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> 'FeaturePipeline':
        logger.info("Loading feature pipeline", path=path)
        return joblib.load(path)


class DataSplitter:
    @staticmethod
    def split(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, 
              random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        logger.info("Splitting dataset", test_size=test_size, val_size=val_size)
        
        indices = np.arange(len(df))
        y = df[TARGET].values
        
        train_val_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=random_state, stratify=y
        )
        
        val_ratio = val_size / (1 - test_size)
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=val_ratio, random_state=random_state, 
            stratify=y[train_val_idx]
        )
        
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        
        split_indices = {
            'train': train_idx.tolist(),
            'val': val_idx.tolist(),
            'test': test_idx.tolist(),
            'random_state': random_state
        }
        
        split_path = Path("data/processed/split_indices.json")
        split_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(split_path, 'w') as f:
            json.dump(split_indices, f)
        
        logger.info("Dataset split complete", 
                    train_size=len(train_df), 
                    val_size=len(val_df), 
                    test_size=len(test_df),
                    indices_path=split_path)
        
        return train_df, val_df, test_df
