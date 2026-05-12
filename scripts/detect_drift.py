#!/usr/bin/env python3
import sys
import argparse
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.data.loader import DataLoader, DataSimulator
from src.monitoring.drift_detector import DriftDetector
import structlog

logger = structlog.get_logger()


def main():
    parser = argparse.ArgumentParser(description="Detect data drift and generate alerts")
    parser.add_argument("--output", type=str, default="drift_result.json", help="Output JSON file for GitHub Actions")
    parser.add_argument("--drift-strength", type=float, default=0.1, help="Drift strength for simulated data")
    args = parser.parse_args()

    processed_dir = Path("data/processed/")
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Load reference data
    reference_path = processed_dir / "reference.csv"
    if not reference_path.exists():
        logger.info("Reference data not found, downloading and creating")
        DataLoader().download_telco_churn("data/raw/telco_churn.csv")
        df = DataLoader().load("data/raw/telco_churn.csv")
        df.to_csv(reference_path, index=False)

    reference_df = pd.read_csv(reference_path)

    # Simulate production data
    simulator = DataSimulator()
    current_df = simulator.simulate_production_data(
        reference_df,
        n_samples=500,
        drift_strength=args.drift_strength
    )

    # Run drift detection
    detector = DriftDetector()
    drift_report = detector.compute_drift_report(reference_df, current_df)
    alert = detector.check_threshold(drift_report)

    # Save alert to output file for GitHub Actions
    result = {
        "triggered": alert.triggered,
        "severity": alert.severity,
        "share_drifted": alert.share_drifted,
        "top_drifted_features": alert.top_drifted_features,
        "recommendation": alert.recommendation
    }
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    logger.info("Drift detection complete", result=result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
