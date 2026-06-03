"""Client wrapper for multimodal reasoning services with mock fallback."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from level_c_app.api.schemas import LlavaResult


@dataclass
class LlavaClientConfig:
    """Runtime settings for the local multimodal triage client."""

    endpoint_url: Optional[str] = None
    timeout_seconds: float = 30.0
    mock_mode: bool = True
    request_format: str = "openai_chat"
    model_name: Optional[str] = None
    api_key_env: str = "LLAVA_API_KEY"


class LlavaClient:
    """Thin client for calling a multimodal reasoning service."""

    def __init__(self, config: LlavaClientConfig | None = None) -> None:
        self.config = config or LlavaClientConfig()

    def analyze_region(self, image_path: str, prompt: str) -> LlavaResult:
        """Run the local VLM or return a mock fallback result."""

        if self.config.mock_mode or not self.config.endpoint_url:
            return LlavaResult(
                called=True,
                visual_summary="Mock summary: visible leaf region with possible stress markers.",
                issue_categories=["possible_stress", "needs_review"],
                raw_json={
                    "mode": "mock",
                    "image_path": image_path,
                    "prompt": prompt,
                },
            )

        try:
            if self.config.request_format == "openai_chat":
                payload = self._call_openai_compatible_chat(image_path, prompt)
            elif self.config.request_format == "ollama_generate":
                payload = self._call_ollama_generate(image_path, prompt)
            else:
                payload = self._call_basic_json(image_path, prompt)
            return LlavaResult(
                called=True,
                visual_summary=payload.get("visual_summary"),
                issue_categories=list(payload.get("issue_categories", [])),
                raw_json=payload,
            )
        except (requests.RequestException, ValueError, json.JSONDecodeError, RuntimeError) as exc:
            return LlavaResult(
                called=False,
                visual_summary=None,
                issue_categories=[],
                raw_json={"error": str(exc)},
            )

    def _call_openai_compatible_chat(self, image_path: str, prompt: str) -> Dict[str, Any]:
        if not self.config.model_name:
            raise RuntimeError("local VLM model_name must be configured for openai_chat format.")
        image_data_uri = self._image_to_data_uri(image_path)
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv(self.config.api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        response = requests.post(
            self.config.endpoint_url,
            json={
                "model": self.config.model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_data_uri}},
                        ],
                    }
                ],
                "response_format": {"type": "json_object"},
            },
            headers=headers,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(item.get("text", "") for item in content if isinstance(item, dict))
        if isinstance(content, dict):
            return content
        return self._coerce_payload(content)

    def _call_ollama_generate(self, image_path: str, prompt: str) -> Dict[str, Any]:
        if not self.config.model_name:
            raise RuntimeError("local VLM model_name must be configured for ollama_generate format.")

        response = requests.post(
            self.config.endpoint_url,
            json={
                "model": self.config.model_name,
                "prompt": prompt,
                "images": [self._image_to_base64(image_path)],
                "format": "json",
                "stream": False,
            },
            headers={"Content-Type": "application/json"},
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        parsed = self._coerce_payload(payload.get("response", payload))
        parsed.setdefault("mode", "ollama_generate")
        parsed.setdefault("model", self.config.model_name)
        return parsed

    def _call_basic_json(self, image_path: str, prompt: str) -> Dict[str, Any]:
        response = requests.post(
            self.config.endpoint_url,
            json={"image_path": image_path, "prompt": prompt},
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        return self._coerce_payload(response.json())

    def _coerce_payload(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, str):
            stripped = payload.strip()
            return json.loads(stripped)
        raise RuntimeError("Unsupported local VLM response payload.")

    def _image_to_base64(self, image_path: str) -> str:
        return base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")

    def _image_to_data_uri(self, image_path: str) -> str:
        path = Path(image_path)
        suffix = path.suffix.lower().lstrip(".") or "png"
        mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
        encoded = self._image_to_base64(image_path)
        return f"data:image/{mime};base64,{encoded}"


def _setting(settings: Dict[str, Any], primary: str, legacy: str, default: Any) -> Any:
    if primary in settings:
        return settings.get(primary)
    if legacy in settings:
        return settings.get(legacy)
    return default


def build_llava_client(settings: Dict[str, Any]) -> LlavaClient:
    """Create the configured local multimodal triage client."""

    config = LlavaClientConfig(
        endpoint_url=_setting(settings, "local_vlm_endpoint_url", "llava_endpoint_url", None),
        timeout_seconds=float(_setting(settings, "local_vlm_timeout_seconds", "llava_timeout_seconds", 30.0)),
        mock_mode=bool(_setting(settings, "local_vlm_mock_mode", "llava_mock_mode", True)),
        request_format=str(_setting(settings, "local_vlm_request_format", "llava_request_format", "openai_chat")),
        model_name=_setting(settings, "local_vlm_model_name", "llava_model_name", None),
        api_key_env=str(_setting(settings, "local_vlm_api_key_env", "llava_api_key_env", "LLAVA_API_KEY")),
    )
    return LlavaClient(config)
