from flask import Flask, request, jsonify, Response
import requests
import time
import psutil
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

app = Flask(__name__)

# =========================
# CONFIG
# =========================
MODEL_API_URL = "http://127.0.0.1:5006/invocations"
  # MLflow model server
EXPORTER_HOST = "127.0.0.1"
EXPORTER_PORT = 8000

# =========================
# METRICS (HARUS SAMA DENGAN PROMETHEUS+GRAFANA)
# =========================

# Total request masuk ke exporter (by endpoint/method/status)
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests received",
    ["endpoint", "method", "status"]
)

# Latency request ke exporter (histogram)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Request latency in seconds",
    ["endpoint"]
)

# Total error request (timeout / exception / upstream_4xx/5xx)
ERROR_COUNT = Counter(
    "http_requests_errors_total",
    "Total request errors",
    ["endpoint", "error_type"]
)

# RPS (requests per second) kalkulasi realtime di exporter
RPS = Gauge(
    "http_requests_rps",
    "Requests per second (calculated in exporter)"
)

# System metrics
CPU_USAGE = Gauge("system_cpu_usage_percent", "CPU usage percent")
RAM_USAGE = Gauge("system_ram_usage_percent", "RAM usage percent")
DISK_USAGE = Gauge("system_disk_usage_percent", "Disk usage percent (root)")
PROC_RSS_MB = Gauge("process_rss_mb", "Exporter process RSS memory in MB")
NET_BYTES_SENT = Gauge("system_net_bytes_sent_total", "Total bytes sent (since boot)")
NET_BYTES_RECV = Gauge("system_net_bytes_recv_total", "Total bytes recv (since boot)")

# Internal state for RPS calc
_last_ts = time.time()
_req_since_last = 0


def _update_system_metrics():
    # cpu_percent interval=0 => non-blocking
    CPU_USAGE.set(psutil.cpu_percent(interval=0))
    RAM_USAGE.set(psutil.virtual_memory().percent)

    # disk (pakai root path yang aman cross-platform)
    root_path = "C:\\" if psutil.WINDOWS else "/"
    DISK_USAGE.set(psutil.disk_usage(root_path).percent)

    # process memory
    p = psutil.Process()
    PROC_RSS_MB.set(p.memory_info().rss / (1024 * 1024))

    # network total (since boot)
    net = psutil.net_io_counters()
    NET_BYTES_SENT.set(net.bytes_sent)
    NET_BYTES_RECV.set(net.bytes_recv)


def _update_rps():
    global _last_ts, _req_since_last
    now = time.time()
    dt = now - _last_ts
    if dt >= 1.0:
        RPS.set(_req_since_last / dt)
        _req_since_last = 0
        _last_ts = now


@app.route("/metrics", methods=["GET"])
def metrics():
    global _req_since_last
    _req_since_last += 1
    REQUEST_COUNT.labels(endpoint="/metrics", method="GET", status="200").inc()

    _update_system_metrics()
    _update_rps()
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.route("/predict", methods=["POST"])
def predict():
    global _req_since_last
    endpoint = "/predict"
    start_time = time.time()

    _req_since_last += 1

    try:
        payload = request.get_json(force=True)

        # forward to MLflow model server
        resp = requests.post(MODEL_API_URL, json=payload, timeout=30)

        duration = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)

        status = str(resp.status_code)
        REQUEST_COUNT.labels(endpoint=endpoint, method="POST", status=status).inc()

        if resp.status_code >= 400:
            ERROR_COUNT.labels(endpoint=endpoint, error_type=f"upstream_{resp.status_code}").inc()
            return jsonify({"error": "Upstream model error", "detail": resp.text}), resp.status_code

        return jsonify(resp.json())

    except requests.exceptions.Timeout:
        duration = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
        REQUEST_COUNT.labels(endpoint=endpoint, method="POST", status="500").inc()
        ERROR_COUNT.labels(endpoint=endpoint, error_type="timeout").inc()
        return jsonify({"error": "timeout calling model server"}), 500

    except Exception as e:
        duration = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
        REQUEST_COUNT.labels(endpoint=endpoint, method="POST", status="500").inc()
        ERROR_COUNT.labels(endpoint=endpoint, error_type="exception").inc()
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    REQUEST_COUNT.labels(endpoint="/health", method="GET", status="200").inc()
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    app.run(host=EXPORTER_HOST, port=EXPORTER_PORT)
