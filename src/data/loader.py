import pandas as pd
import numpy as np
import structlog
from pathlib import Path
from typing import Optional, Tuple
from dataclasses import dataclass
import httpx


logger = structlog.get_logger()


@dataclass
class DataSummary:
    shape: Tuple[int, int]
    target_column: str = "Churn"
    churn_rate: float = 0.0
    missing_values: dict = None
    numeric_columns: list = None
    categorical_columns: list = None
    class_distribution: dict = None


def download_telco_churn(output_path: str = "data/raw/telco_churn.csv") -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    
    logger.info("Downloading Telco churn dataset", url=url, output_path=output_path)
    
    response = httpx.get(url, follow_redirects=True)
    response.raise_for_status()
    
    with open(output_path, 'wb') as f:
        f.write(response.content)
    
    logger.info("Dataset downloaded successfully", output_path=output_path)


class DataLoader:
    EXPECTED_COLUMNS = [
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
    ]

    def load(self, path: str) -> pd.DataFrame:
        path = Path(path)
        logger.info("Loading data", path=path)
        
        df = pd.read_csv(path)
        
        for col in self.EXPECTED_COLUMNS:
            assert col in df.columns, f"Expected column {col} not found in dataset"
        
        logger.info("Data loaded successfully", shape=df.shape, dtypes=df.dtypes.to_dict())
        
        return df

    def get_data_summary(self, df: pd.DataFrame) -> DataSummary:
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        missing_values = df.isnull().sum().to_dict()
        
        if 'Churn' in df.columns:
            class_distribution = df['Churn'].value_counts().to_dict()
            churn_rate = class_distribution.get('Yes', 0) / len(df) if len(df) > 0 else 0.0
        else:
            class_distribution = {}
            churn_rate = 0.0
        
        summary = DataSummary(
            shape=df.shape,
            target_column="Churn",
            churn_rate=churn_rate,
            missing_values=missing_values,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
            class_distribution=class_distribution
        )
        
        logger.info("Generated data summary", summary=summary)
        return summary


class DataSimulator:
    def simulate_production_data(
        self,
        reference_df: pd.DataFrame,
        n_samples: int = 500,
        drift_strength: float = 0.0
    ) -> pd.DataFrame:
        logger.info("Simulating production data", n_samples=n_samples, drift_strength=drift_strength)
        
        synthetic_df = reference_df.sample(n=n_samples, replace=True).copy()
        synthetic_df.reset_index(drop=True, inplace=True)
        synthetic_df['customerID'] = [f'sim_{i:06d}' for i in range(n_samples)]
        
        if drift_strength > 0:
            numeric_cols = reference_df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                std = reference_df[col].std()
                shift = drift_strength * std
                synthetic_df[col] = synthetic_df[col] + np.random.normal(shift, std * 0.1, size=n_samples)
        
        logger.info("Production data simulated successfully", shape=synthetic_df.shape)
        return synthetic_df


def load_data(data_path: Path) -> pd.DataFrame:
    return pd.read_csv(data_path)


def split_features_target(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y
