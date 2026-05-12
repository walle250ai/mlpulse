#!/usr/bin/env python3
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.data.loader import DataLoader, DataSplitter
from src.data.feature_pipeline import FeaturePipeline
from src.training.trainer import ModelTrainer


def main():
    parser = argparse.ArgumentParser(description="Train ML models with MLflow tracking")
    parser.add_argument("--data", type=str, default="data/raw/telco_churn.csv", help="Path to raw data or processed directory")
    parser.add_argument("--experiment", type=str, default="churn-v1", help="MLflow experiment name")
    parser.add_argument("--model-name", type=str, default="churn-model", help="Model registry name")
    parser.add_argument("--register-as", type=str, default="champion", choices=["champion", "challenger"], help="Alias to register the model as")
    args = parser.parse_args()

    console = Console()

    console.print("[bold blue]Loading data...[/bold blue]")
    data_loader = DataLoader()
    data_path = Path(args.data)
    
    # Check if data is a directory or file
    if data_path.is_dir():
        # Try to find raw data in the directory or download
        raw_file = data_path / "telco_churn.csv"
        if not raw_file.exists():
            raw_file = Path("data/raw/telco_churn.csv")
            if not raw_file.exists():
                DataLoader().download_telco_churn(str(raw_file))
        df = data_loader.load(str(raw_file))
    else:
        df = data_loader.load(str(data_path))

    console.print("[bold blue]Splitting data...[/bold blue]")
    splitter = DataSplitter()
    train_df, val_df, test_df = splitter.split(df)

    console.print("[bold blue]Creating feature pipeline...[/bold blue]")
    feature_pipeline = FeaturePipeline()
    X_train, y_train = feature_pipeline.fit_transform(train_df)
    X_val, y_val = feature_pipeline.transform(val_df), (val_df["Churn"] == "Yes").astype(int).values

    feature_names = feature_pipeline.get_feature_names()
    
    # Save feature pipeline
    processed_dir = Path("data/processed/")
    processed_dir.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(feature_pipeline, processed_dir / "feature_pipeline.pkl")

    console.print("[bold blue]Running MLflow experiment...[/bold blue]")
    trainer = ModelTrainer(feature_names=feature_names)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        progress.add_task("Training models...", total=None)
        result = trainer.run_experiment(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            experiment_name=args.experiment
        )

    console.print("\n[bold green]Experiment complete! Results:[/bold green]\n")
    table = Table(title="Model Performance (sorted by ROC-AUC)")
    table.add_column("Model", style="cyan")
    table.add_column("Accuracy", style="magenta")
    table.add_column("Precision", style="magenta")
    table.add_column("Recall", style="magenta")
    table.add_column("F1", style="magenta")
    table.add_column("ROC-AUC", style="green")
    table.add_column("Avg Precision", style="magenta")

    sorted_results = sorted(
        result.all_results.items(),
        key=lambda x: x[1]["roc_auc"],
        reverse=True
    )

    for model_name, metrics in sorted_results:
        is_best = model_name == result.best_model_name
        table.add_row(
            f"[bold]{model_name}[/bold]" if is_best else model_name,
            f"{metrics['accuracy']:.4f}",
            f"{metrics['precision']:.4f}",
            f"{metrics['recall']:.4f}",
            f"{metrics['f1']:.4f}",
            f"[bold green]{metrics['roc_auc']:.4f}[/bold green]" if is_best else f"{metrics['roc_auc']:.4f}",
            f"{metrics['average_precision']:.4f}"
        )

    console.print(table)

    console.print(f"\n[bold]Best model: {result.best_model_name} (ROC-AUC: {result.best_roc_auc:.4f})[/bold]")
    console.print(f"Best run ID: {result.best_run_id}")

    console.print(f"\n[bold blue]Registering best model as {args.register_as}...[/bold blue]")
    trainer.register_model(
        run_id=result.best_run_id,
        model_name=args.model_name,
        alias=args.register_as
    )
    console.print("[bold green]Model registered successfully![/bold green]")
    
    # Save retrain summary for GitHub Actions
    retrain_summary = {
        "best_model": result.best_model_name,
        "best_run_id": result.best_run_id,
        "roc_auc": result.best_roc_auc,
        "accuracy": result.all_results[result.best_model_name]["accuracy"],
        "precision": result.all_results[result.best_model_name]["precision"],
        "recall": result.all_results[result.best_model_name]["recall"],
        "f1": result.all_results[result.best_model_name]["f1"]
    }
    import json
    with open("data/retrain_summary.json", "w") as f:
        json.dump(retrain_summary, f, indent=2)


if __name__ == "__main__":
    main()
