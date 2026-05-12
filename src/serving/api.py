from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
import mlflow.pyfunc
import mlflow
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
import structlog
from typing import List, Optional, Dict, Any
from pathlib import Path
import uuid
import time
import hashlib
from datetime import datetime
from pydantic_settings import BaseSettings
import pandas as pd
import joblib
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy import Column, String, Float, Boolean, DateTime, Integer
from sqlalchemy.orm import declarative_base
from contextlib import asynccontextmanager

from .metrics import (
    http_requests_total,
    http_request_duration_seconds,
    churn_predictions_total,
    churn_probability_histogram,
    model_prediction_latency_seconds,
    model_loaded_info,
    ab_traffic_ratio
)
from src.monitoring.drift_detector import DriftReport
import json

logger = structlog.get_logger()


class Settings(BaseSettings):
    AB_SPLIT_RATIO: float = 0.1
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_REGISTERED_MODEL_NAME: str = "churn_model"
    FEATURE_PIPELINE_PATH: str = "data/processed/feature_pipeline.pkl"
    DATABASE_URL: str = "postgresql+asyncpg://user:password@localhost:5432/mlpulse"
    MODEL_RELOAD_INTERVAL_SECONDS: int = 300
    DRIFT_REPORTS_DIR: str = "data/drift_reports"

    class Config:
        env_file = ".env"


settings = Settings()

Base = declarative_base()


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String, nullable=False, index=True)
    churn_probability = Column(Float, nullable=False)
    churn_prediction = Column(Boolean, nullable=False)
    model_alias = Column(String, nullable=False, index=True)
    model_version = Column(String, nullable=False)
    request_id = Column(String, nullable=False, unique=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


engine = create_async_engine(settings.DATABASE_URL, echo=False)
async_session_maker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


@asynccontextmanager
async def get_db_session():
    async with async_session_maker() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


class PredictionRequest(BaseModel):
    customer_id: str
    tenure: int
    monthly_charges: float
    total_charges: float
    contract: str
    internet_service: str
    payment_method: str
    gender: str
    senior_citizen: int = Field(alias="SeniorCitizen")
    partner: str
    dependents: str
    phone_service: str
    multiple_lines: str
    online_security: str
    online_backup: str
    device_protection: str
    tech_support: str
    streaming_tv: str
    streaming_movies: str
    paperless_billing: str


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    churn_prediction: bool
    model_version: str
    model_alias: str
    latency_ms: int
    request_id: str


class ModelInfo(BaseModel):
    alias: str
    version: str
    loaded_at: Optional[datetime] = None


class ABStatsResponse(BaseModel):
    champion: Dict[str, Any]
    challenger: Optional[Dict[str, Any]]


class ModelLoader:
    _instance: Optional['ModelLoader'] = None
    _lock = asyncio.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.models = {}
            cls._instance.feature_pipeline = None
            cls._instance.loaded_at = {}
        return cls._instance

    async def load(self):
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        client = mlflow.tracking.MlflowClient()
        ab_traffic_ratio.set(settings.AB_SPLIT_RATIO)
        model_loaded_info.clear()

        for alias in ["champion", "challenger"]:
            try:
                model_version = client.get_model_version_by_alias(
                    name=settings.MLFLOW_REGISTERED_MODEL_NAME,
                    alias=alias
                )
                model_uri = f"models:/{settings.MLFLOW_REGISTERED_MODEL_NAME}@{alias}"
                self.models[alias] = mlflow.pyfunc.load_model(model_uri)
                self.loaded_at[alias] = {"version": model_version.version, "loaded_at": datetime.utcnow(), "run_id": model_version.run_id}
                model_loaded_info.labels(
                    alias=alias,
                    version=model_version.version,
                    run_id=model_version.run_id
                ).set(1)
                logger.info(f"Loaded {alias} model", version=model_version.version, alias=alias)
            except Exception as e:
                logger.warning(f"Failed to load {alias} model", error=str(e))
                if alias == "challenger":
                    logger.info("Challenger model not available")

        feature_path = Path(settings.FEATURE_PIPELINE_PATH)
        if feature_path.exists():
            self.feature_pipeline = joblib.load(feature_path)
            logger.info("Loaded feature pipeline", path=feature_path)

    async def reload_models_periodically(self):
        while True:
            await asyncio.sleep(settings.MODEL_RELOAD_INTERVAL_SECONDS)
            await self.load()


model_loader = ModelLoader()


def get_model_alias(customer_id: str) -> str:
    hash_val = int(hashlib.md5(customer_id.encode()).hexdigest(), 16)
    if hash_val % 100 < settings.AB_SPLIT_RATIO * 100:
        return "challenger"
    else:
        return "champion"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await model_loader.load()
    asyncio.create_task(model_loader.reload_models_periodically())
    yield


app = FastAPI(title="MLPulse Churn Prediction API", lifespan=lifespan)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    
    method = request.method
    endpoint = request.url.path
    status_code = str(response.status_code)
    model_alias = request.state.model_alias if hasattr(request.state, "model_alias") else "unknown"
    
    http_requests_total.labels(
        method=method,
        endpoint=endpoint,
        status_code=status_code,
        model_alias=model_alias
    ).inc()
    
    http_request_duration_seconds.labels(
        endpoint=endpoint,
        model_alias=model_alias
    ).observe(duration)
    
    return response


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/models", response_model=List[ModelInfo])
async def list_models():
    model_info = []
    for alias, info in model_loader.loaded_at.items():
        model_info.append(ModelInfo(
            alias=alias,
            version=info["version"],
            loaded_at=info["loaded_at"]
        ))
    return model_info


@app.get("/ab-stats", response_model=ABStatsResponse)
async def get_ab_stats():
    async with get_db_session() as session:
        from sqlalchemy import select, func
        result = await session.execute(
            select(
                PredictionLog.model_alias,
                func.count(PredictionLog.id).label("n_requests"),
                func.avg(PredictionLog.churn_probability).label("avg_churn_probability"),
                func.avg(PredictionLog.churn_prediction.cast(Integer)).label("avg_churn_prediction")
            ).group_by(PredictionLog.model_alias)
        )
        
        stats = {}
        for row in result:
            stats[row[0]] = {
                "n_requests": row[1],
                "avg_churn_probability": float(row[2]),
                "avg_churn_prediction": float(row[3])
            }

        return ABStatsResponse(
            champion=stats.get("champion", {"n_requests": 0, "avg_churn_probability": 0.0, "avg_churn_prediction": 0.0}),
            challenger=stats.get("challenger")
        )


def request_to_dataframe(request: PredictionRequest) -> pd.DataFrame:
    data = {
        "customerID": request.customer_id,
        "tenure": request.tenure,
        "MonthlyCharges": request.monthly_charges,
        "TotalCharges": request.total_charges,
        "Contract": request.contract,
        "InternetService": request.internet_service,
        "PaymentMethod": request.payment_method,
        "gender": request.gender,
        "SeniorCitizen": request.senior_citizen,
        "Partner": request.partner,
        "Dependents": request.dependents,
        "PhoneService": request.phone_service,
        "MultipleLines": request.multiple_lines,
        "OnlineSecurity": request.online_security,
        "OnlineBackup": request.online_backup,
        "DeviceProtection": request.device_protection,
        "TechSupport": request.tech_support,
        "StreamingTV": request.streaming_tv,
        "StreamingMovies": request.streaming_movies,
        "PaperlessBilling": request.paperless_billing
    }
    return pd.DataFrame([data])


async def predict_single(request: PredictionRequest, request_obj: Request = None) -> PredictionResponse:
    start_time = time.time()
    request_id = str(uuid.uuid4())

    if not model_loader.models:
        raise HTTPException(status_code=503, detail="No models loaded")

    model_alias = get_model_alias(request.customer_id)
    if model_alias not in model_loader.models:
        model_alias = "champion"
    
    if request_obj:
        request_obj.state.model_alias = model_alias

    model = model_loader.models[model_alias]
    model_version = model_loader.loaded_at[model_alias]["version"]

    try:
        df = request_to_dataframe(request)
        
        if model_loader.feature_pipeline:
            X = model_loader.feature_pipeline.transform(df)
        else:
            X = df
        
        y_pred_proba = model.predict_proba(X)[:, 1]
        churn_probability = float(y_pred_proba[0])
        churn_prediction = churn_probability > 0.5

        prediction_label = "churn" if churn_prediction else "no_churn"
        
        latency = time.time() - start_time
        latency_ms = int(latency * 1000)

        churn_predictions_total.labels(
            prediction=prediction_label,
            model_alias=model_alias
        ).inc()
        
        churn_probability_histogram.labels(
            model_alias=model_alias
        ).observe(churn_probability)
        
        model_prediction_latency_seconds.labels(
            model_alias=model_alias
        ).observe(latency)

        async with get_db_session() as session:
            log_entry = PredictionLog(
                customer_id=request.customer_id,
                churn_probability=churn_probability,
                churn_prediction=churn_prediction,
                model_alias=model_alias,
                model_version=model_version,
                request_id=request_id
            )
            session.add(log_entry)

        logger.info(
            "Prediction made",
            customer_id=request.customer_id,
            model_alias=model_alias,
            model_version=model_version,
            request_id=request_id,
            latency_ms=latency_ms
        )

        return PredictionResponse(
            customer_id=request.customer_id,
            churn_probability=churn_probability,
            churn_prediction=churn_prediction,
            model_version=model_version,
            model_alias=model_alias,
            latency_ms=latency_ms,
            request_id=request_id
        )

    except Exception as e:
        logger.error("Prediction error", error=str(e), request_id=request_id)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, request_obj: Request):
    return await predict_single(request, request_obj)


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(requests: List[PredictionRequest], request_obj: Request):
    if len(requests) > 1000:
        raise HTTPException(status_code=400, detail="Batch size cannot exceed 1000")

    responses = []
    for req in requests:
        resp = await predict_single(req, request_obj)
        responses.append(resp)

    return responses


@app.get("/drift/latest", response_model=Optional[DriftReport])
async def get_latest_drift_report():
    drift_dir = Path(settings.DRIFT_REPORTS_DIR)
    if not drift_dir.exists():
        raise HTTPException(status_code=404, detail="No drift reports found")

    report_files = list(drift_dir.glob("*_drift_report.html"))
    if not report_files:
        raise HTTPException(status_code=404, detail="No drift reports found")

    latest_html = max(report_files, key=lambda p: p.stat().st_mtime)
    json_path = latest_html.with_suffix(".json")

    if json_path.exists():
        with open(json_path, "r") as f:
            try:
                data = json.load(f)
                return DriftReport(**data)
            except Exception as e:
                logger.warning("Failed to load drift report JSON", error=str(e), path=str(json_path))

    raise HTTPException(status_code=404, detail="Latest drift report not found (JSON file missing)")
