from evidently.report import Report
from evidently.pipeline.column_mapping import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset, TargetDriftPreset
import pandas as pd
from typing import Optional, Dict, Any
import structlog
from pathlib import Path
from datetime import datetime
from pydantic import BaseModel
from pydantic_settings import BaseSettings
import httpx

logger = structlog.get_logger()


class Settings(BaseSettings):
    DRIFT_THRESHOLD: float = 0.2
    ALERT_WEBHOOK_URL: Optional[str] = None

    class Config:
        env_file = ".env"


settings = Settings()


class DriftReport(BaseModel):
    computed_at: datetime
    reference_size: int
    current_size: int
    dataset_drift: bool
    n_drifted_features: int
    share_drifted_features: float
    per_feature_drift: Dict[str, str]
    report_html_path: str


class DriftAlert(BaseModel):
    triggered: bool
    severity: str
    share_drifted: float
    top_drifted_features: list[str]
    recommendation: str


class DriftDetector:
    def __init__(self):
        pass

    def compute_drift_report(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        output_dir: str = "data/drift_reports"
    ) -> DriftReport:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        html_path = output_path / f"{timestamp}_drift_report.html"

        column_mapping = ColumnMapping()

        metrics = [DataDriftPreset(), DataQualityPreset()]

        if "Churn" in reference_df.columns and "Churn" in current_df.columns:
            metrics.append(TargetDriftPreset())
            column_mapping.target = "Churn"

        report = Report(metrics=metrics)
        report.run(reference_data=reference_df, current_data=current_df, column_mapping=column_mapping)

        report.save_html(str(html_path))

        results = report.as_dict()

        dataset_drift = results['metrics'][0]['result']['dataset_drift']
        drift_share = results['metrics'][0]['result']['drift_share']
        n_features = len(results['metrics'][1]['result']['drift_by_columns'])
        n_drifted = int(drift_share * n_features)

        per_feature_drift = {}
        for feature, data in results['metrics'][1]['result']['drift_by_columns'].items():
            drifted = data.get('drift_detected', False)
            per_feature_drift[feature] = "drifted" if drifted else "not drifted"

        drift_report = DriftReport(
            computed_at=datetime.now(),
            reference_size=len(reference_df),
            current_size=len(current_df),
            dataset_drift=dataset_drift,
            n_drifted_features=n_drifted,
            share_drifted_features=drift_share,
            per_feature_drift=per_feature_drift,
            report_html_path=str(html_path)
        )

        json_path = html_path.with_suffix(".json")
        with open(json_path, "w") as f:
            import json
            json.dump(drift_report.model_dump(mode="json"), f, indent=2)

        logger.info(
            "Drift report computed",
            dataset_drift=dataset_drift,
            drift_share=drift_share,
            n_drifted=n_drifted,
            report_path=str(html_path)
        )

        return drift_report

    def check_threshold(self, report: DriftReport) -> DriftAlert:
        share = report.share_drifted_features
        threshold = settings.DRIFT_THRESHOLD

        drifted_features_sorted = sorted(
            report.per_feature_drift.items(),
            key=lambda x: 0 if x[1] == "drifted" else 1
        )
        top_drifted = [f for f, status in drifted_features_sorted if status == "drifted"][:5]

        if share > threshold:
            return DriftAlert(
                triggered=True,
                severity="high",
                share_drifted=share,
                top_drifted_features=top_drifted,
                recommendation="Trigger retraining"
            )
        elif share > threshold * 0.7:
            return DriftAlert(
                triggered=True,
                severity="medium",
                share_drifted=share,
                top_drifted_features=top_drifted,
                recommendation="Monitor closely"
            )
        else:
            return DriftAlert(
                triggered=False,
                severity="none",
                share_drifted=share,
                top_drifted_features=top_drifted,
                recommendation="No action needed"
            )

    def send_alert(self, alert: DriftAlert) -> None:
        if not alert.triggered or not settings.ALERT_WEBHOOK_URL:
            return

        try:
            if "slack" in settings.ALERT_WEBHOOK_URL.lower():
                payload = {
                    "text": f"⚠️ Data Drift Alert ({alert.severity.upper()})",
                    "blocks": [
                        {
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": f"⚠️ *Data Drift Alert ({alert.severity.upper()})*"
                            }
                        },
                        {
                            "type": "section",
                            "fields": [
                                {"type": "mrkdwn", "text": f"*Share of drifted features:* {alert.share_drifted:.2%}"},
                                {"type": "mrkdwn", "text": f"*Recommendation:* {alert.recommendation}"}
                            ]
                        }
                    ]
                }
                if alert.top_drifted_features:
                    payload["blocks"].append({
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": f"*Top drifted features:* {', '.join(alert.top_drifted_features)}"
                        }
                    })
            else:
                payload = alert.model_dump()

            response = httpx.post(
                settings.ALERT_WEBHOOK_URL,
                json=payload,
                timeout=10
            )
            response.raise_for_status()
            logger.info("Alert sent successfully", severity=alert.severity)
        except Exception as e:
            logger.error("Failed to send alert", error=str(e))
