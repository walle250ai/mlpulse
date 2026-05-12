#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import DataLoader, download_telco_churn
from src.data.feature_pipeline import FeaturePipeline, DataSplitter
from rich.console import Console


def main():
    console = Console()
    
    data_path = "data/raw/telco_churn.csv"
    
    if not Path(data_path).exists():
        console.print("[yellow]Dataset not found, downloading...[/yellow]")
        download_telco_churn(data_path)
    
    console.print("[bold blue]Loading data...[/bold blue]")
    loader = DataLoader()
    df = loader.load(data_path)
    
    console.print("[bold blue]Splitting dataset...[/bold blue]")
    splitter = DataSplitter()
    train_df, val_df, test_df = splitter.split(df)
    
    console.print(f"  Train: {len(train_df)} samples")
    console.print(f"  Val: {len(val_df)} samples")
    console.print(f"  Test: {len(test_df)} samples")
    
    console.print("\n[bold blue]Fitting feature pipeline...[/bold blue]")
    pipeline = FeaturePipeline()
    X_train, y_train = pipeline.fit_transform(train_df)
    
    console.print(f"  Number of features after processing: {X_train.shape[1]}")
    console.print(f"  Feature names: {pipeline.get_feature_names()[:10]}...")
    
    console.print("\n[bold blue]Saving feature pipeline...[/bold blue]")
    pipeline.save("data/processed/feature_pipeline.pkl")
    console.print("[green]Pipeline saved to data/processed/feature_pipeline.pkl[/green]")
    
    console.print("\n[bold blue]Transforming validation and test data...[/bold blue]")
    X_val = pipeline.transform(val_df)
    X_test = pipeline.transform(test_df)
    
    console.print(f"  Val data shape: {X_val.shape}")
    console.print(f"  Test data shape: {X_test.shape}")
    
    console.print("\n[bold green]Feature engineering complete![/bold green]")


if __name__ == "__main__":
    main()
