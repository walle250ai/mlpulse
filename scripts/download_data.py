#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import download_telco_churn, DataLoader
from rich.console import Console
from rich.table import Table


def main():
    parser = argparse.ArgumentParser(description="Download Telco Customer Churn dataset")
    parser.add_argument("--output", type=str, default="data/raw/telco_churn.csv", 
                        help="Output file path")
    args = parser.parse_args()
    
    console = Console()
    
    console.print("[bold blue]Downloading Telco Customer Churn dataset...[/bold blue]")
    download_telco_churn(output_path=args.output)
    
    console.print("[bold green]Dataset downloaded successfully![/bold green]")
    
    console.print("\n[bold blue]Loading and analyzing dataset...[/bold blue]")
    loader = DataLoader()
    df = loader.load(args.output)
    summary = loader.get_data_summary(df)
    
    console.print("\n[bold]Data Summary:[/bold]")
    
    table = Table()
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    
    table.add_row("Shape", f"{summary.shape[0]} rows, {summary.shape[1]} columns")
    table.add_row("Churn Rate", f"{summary.churn_rate:.2%}")
    table.add_row("Numeric Columns", ", ".join(summary.numeric_columns)[:50] + "..." if len(summary.numeric_columns) > 5 else ", ".join(summary.numeric_columns))
    table.add_row("Categorical Columns", ", ".join(summary.categorical_columns)[:50] + "..." if len(summary.categorical_columns) > 5 else ", ".join(summary.categorical_columns))
    
    if summary.class_distribution:
        table.add_row("Class Distribution", str(summary.class_distribution))
    
    console.print(table)


if __name__ == "__main__":
    main()
