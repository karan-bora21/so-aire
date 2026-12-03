import sys
import json
import asyncio
import logging
from pathlib import Path

# Allow imports from src/
sys.path.append(str(Path(__file__).parent.parent))

from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel

from src.config import GCSConfig, MonitoringConfig
from src.downloader import GCSDownloader
from src.monitor import JSONMonitor

# ------------------------------------------------------------------
# FastAPI app
# ------------------------------------------------------------------

app = FastAPI()

# ------------------------------------------------------------------
# SIMPLE IN-MEMORY LOG STORAGE (for n8n visibility)
# ------------------------------------------------------------------

LOGS: list[str] = []

def add_log(message: str):
    LOGS.append(message)
    if len(LOGS) > 300:
        LOGS.pop(0)

# ------------------------------------------------------------------
# GCS CONFIG (UNCHANGED – using JSON credentials)
# ------------------------------------------------------------------

credentials_path = "credentials/central-database-454408-370d93ab364e.json"

with open(credentials_path, "r") as f:
    creds = json.load(f)

gcs_config = GCSConfig(
    bucket_name=GCSConfig.model_fields["bucket_name"].default,
    project_id=creds.get(
        "project_id",
        GCSConfig.model_fields["project_id"].default,
    ),
    credentials_path=credentials_path,
)

monitor_config = MonitoringConfig(
    input_directory=MonitoringConfig.model_fields["input_directory"].default
)

downloader = GCSDownloader(gcs_config)
monitor = JSONMonitor(monitor_config)

# ------------------------------------------------------------------
# Startup
# ------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    add_log("Service started")
    await downloader.initialize()
    await monitor.initialize()
    add_log("Downloader and monitor initialized")

# ------------------------------------------------------------------
# Background processing loop
# ------------------------------------------------------------------

async def process_queue():
    add_log("Queue processor started")

    while True:
        item = await monitor.get_next_item()

        if item:
            add_log(f"New batch detected with {len(item.images)} images")

            for image in item.images:
                try:
                    await downloader.download_images_batch([image])
                    add_log(f"SUCCESS: {image}")
                except Exception as e:
                    add_log(f"FAILED: {image} | {str(e)}")

        await asyncio.sleep(0.1)

# ------------------------------------------------------------------
# API Endpoints
# ------------------------------------------------------------------

@app.post("/start-processing")
async def start_processing():
    """
    Called by n8n to start monitoring and processing.
    """
    asyncio.create_task(monitor.start_monitoring())
    asyncio.create_task(process_queue())
    add_log("Processing triggered via API")
    return {"status": "Processing started"}

@app.get("/logs")
async def get_logs():
    """
    n8n polls this endpoint to see progress.
    """
    return {
        "count": len(LOGS),
        "logs": LOGS,
    }

# ------------------------------------------------------------------
# Run locally / on VM
# ------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8080,
        reload=True,
    )
