"""Pure HTTP client for communicating with the FastAPI MemoryMesh backend."""

import json
import os
from typing import Any, Iterator

import httpx

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


def get_api_base_url() -> str:
    """Return the configured backend API base URL."""
    return os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL).rstrip("/")


def api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    """Execute a GET request against the FastAPI backend."""
    base_url = get_api_base_url()
    with httpx.Client(timeout=30.0) as client:
        response = client.get(f"{base_url}{path}", params=params)
        response.raise_for_status()
        return response.json()


def api_post(path: str, payload: dict[str, Any]) -> Any:
    """Execute a POST request against the FastAPI backend."""
    base_url = get_api_base_url()
    with httpx.Client(timeout=60.0) as client:
        response = client.post(f"{base_url}{path}", json=payload)
        response.raise_for_status()
        return response.json()


def api_stream_post(path: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Stream Server-Sent Events (SSE) from a FastAPI POST endpoint."""
    base_url = get_api_base_url()
    with httpx.Client(timeout=90.0) as client:
        with client.stream("POST", f"{base_url}{path}", json=payload) as response:
            response.raise_for_status()
            current_event = "message"
            data_lines: list[str] = []
            for raw_line in response.iter_lines():
                line = raw_line.strip("\r")
                if line == "":
                    if data_lines:
                        raw_data = "\n".join(data_lines)
                        yield {"event": current_event, "data": json.loads(raw_data)}
                        current_event = "message"
                        data_lines = []
                    continue
                if line.startswith("event:"):
                    current_event = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:"):].strip())
            if data_lines:
                yield {"event": current_event, "data": json.loads("\n".join(data_lines))}
