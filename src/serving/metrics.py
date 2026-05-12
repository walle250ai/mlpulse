from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST
)


http_requests_total = Counter(
    'http_requests_total',
    'Total number of HTTP requests',
    ['method', 'endpoint', 'status_code', 'model_alias']
)


http_request_duration_seconds = Histogram(
    'http_request_duration_seconds',
    'HTTP request duration in seconds',
    ['endpoint', 'model_alias'],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
)


churn_predictions_total = Counter(
    'churn_predictions_total',
    'Total number of churn predictions',
    ['prediction', 'model_alias']
)


churn_probability_histogram = Histogram(
    'churn_probability_histogram',
    'Histogram of churn probabilities',
    ['model_alias'],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
)


model_prediction_latency_seconds = Histogram(
    'model_prediction_latency_seconds',
    'Model prediction latency in seconds',
    ['model_alias']
)


model_loaded_info = Gauge(
    'model_loaded_info',
    'Information about loaded models',
    ['alias', 'version', 'run_id']
)


ab_traffic_ratio = Gauge(
    'ab_traffic_ratio',
    'Current challenger traffic ratio'
)
