"""Flask web server for the AI-Based Classroom Attention Monitoring System."""

from __future__ import annotations

import atexit
import os
import time
from datetime import datetime

from flask import Flask, Response, jsonify, render_template, send_file

from attention_engine import AttentionMonitor, TARGET_FPS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

app = Flask(__name__)
monitor = AttentionMonitor(camera_index=0)
monitor.start()

atexit.register(monitor.stop)


def generate_mjpeg():
    """Yield annotated frames as a continuous MJPEG HTTP stream."""
    interval = 1.0 / TARGET_FPS
    while True:
        frame_bytes = monitor.get_latest_jpeg()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )
        time.sleep(interval)


@app.route("/")
def index():
    """Render the real-time classroom attention monitoring dashboard."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """Stream processed webcam frames in MJPEG format."""
    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/stats")
def stats():
    """Return latest aggregate classroom attention metrics as JSON."""
    return jsonify(monitor.get_stats())


@app.route("/export_report")
def export_report():
    """Export timestamped anonymous engagement logs as a downloadable CSV."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    df = monitor.get_logs_dataframe()

    filename = f"attention_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    filepath = os.path.join(REPORTS_DIR, filename)
    df.to_csv(filepath, index=False)

    return send_file(
        filepath,
        mimetype="text/csv",
        as_attachment=True,
        download_name=filename,
    )


if __name__ == "__main__":
    # use_reloader=False ensures only one process opens webcam index 0
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True, use_reloader=False)
