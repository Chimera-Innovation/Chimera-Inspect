"""OpenAI Responses API client for selective GPT-5.4 leaf escalation."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests


@dataclass
class OpenAIResponsesClientConfig:
    endpoint_url: str = "https://api.openai.com/v1/responses"
    timeout_seconds: float = 60.0
    mock_mode: bool = False
    model_name: str = "gpt-5.5"
    api_key_env: str = "OPENAI_API_KEY"
    reasoning_effort: str = "medium"
    use_web_search: bool = False
    search_context_size: str = "medium"
    user_location_city: str = ""
    user_location_region: str = ""
    user_location_country: str = ""
    user_location_timezone: str = ""


class OpenAIResponsesClient:
    """Small wrapper around the OpenAI Responses API for structured vision calls."""

    def __init__(self, config: OpenAIResponsesClientConfig | None = None) -> None:
        self.config = config or OpenAIResponsesClientConfig()

    def analyze_leaf_case(
        self,
        *,
        prompt: str,
        image_paths: Iterable[str],
        json_schema: Dict[str, Any],
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        image_paths = [path for path in image_paths if path]
        if self.config.mock_mode:
            return {
                "called": True,
                "response": {
                    "image_id": "mock",
                    "overall_risk": "review_recommended",
                    "diagnostic_summary": "Mock GPT-5.4 escalation response.",
                    "candidate_stressors": ["insufficient_evidence"],
                    "internet_lookup_used": False,
                    "roi_assessments": [],
                    "recommended_action": "Review recommended.",
                    "uncertainty_notes": ["Mock mode is enabled."],
                },
                "raw_json": {"mode": "mock", "image_paths": image_paths, "prompt": prompt},
                "sources": [],
            }

        api_key = os.getenv(self.config.api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing API key in env var {self.config.api_key_env}.")

        content: List[Dict[str, Any]] = []
        if system_prompt:
            content.append({"type": "input_text", "text": f"System guidance:\n{system_prompt}"})
        content.append({"type": "input_text", "text": prompt})
        for image_path in image_paths:
            content.append({"type": "input_image", "image_url": self._image_to_data_uri(image_path)})

        payload: Dict[str, Any] = {
            "model": self.config.model_name,
            "input": [{"role": "user", "content": content}],
            "reasoning": {"effort": self.config.reasoning_effort},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "visual_inspection_response",
                    "schema": json_schema,
                    "strict": True,
                }
            },
        }
        tools = self._build_tools()
        if tools:
            payload["tools"] = tools

        response = requests.post(
            self.config.endpoint_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        raw_json = response.json()
        output_text = self._extract_output_text(raw_json)
        parsed = json.loads(output_text)
        return {
            "called": True,
            "response": parsed,
            "raw_json": raw_json,
            "sources": self._extract_sources(raw_json),
        }

    def _build_tools(self) -> List[Dict[str, Any]]:
        if not self.config.use_web_search:
            return []
        tool: Dict[str, Any] = {
            "type": "web_search",
            "search_context_size": self.config.search_context_size,
        }
        user_location = {
            "city": self.config.user_location_city,
            "region": self.config.user_location_region,
            "country": self.config.user_location_country,
            "timezone": self.config.user_location_timezone,
        }
        user_location = {key: value for key, value in user_location.items() if value}
        if user_location:
            tool["user_location"] = {"type": "approximate", **user_location}
        return [tool]

    def _extract_output_text(self, payload: Dict[str, Any]) -> str:
        output_text = payload.get("output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()
        parts: List[str] = []
        for output in payload.get("output", []):
            if not isinstance(output, dict):
                continue
            if output.get("type") != "message":
                continue
            for item in output.get("content", []):
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text)
        if parts:
            return "\n".join(parts).strip()
        raise RuntimeError("Responses API returned no parsable output text.")

    def _extract_sources(self, payload: Dict[str, Any]) -> List[str]:
        urls: List[str] = []
        for output in payload.get("output", []):
            if not isinstance(output, dict):
                continue
            for item in output.get("content", []):
                if not isinstance(item, dict):
                    continue
                annotations = item.get("annotations") or []
                if not isinstance(annotations, list):
                    continue
                for annotation in annotations:
                    if not isinstance(annotation, dict):
                        continue
                    url = annotation.get("url") or annotation.get("source")
                    if isinstance(url, str) and url and url not in urls:
                        urls.append(url)
        return urls

    def _image_to_data_uri(self, image_path: str) -> str:
        path = Path(image_path)
        suffix = path.suffix.lower().lstrip(".") or "png"
        mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:image/{mime};base64,{encoded}"


def build_openai_responses_client(settings: Dict[str, Any]) -> OpenAIResponsesClient:
    return OpenAIResponsesClient(
        OpenAIResponsesClientConfig(
            endpoint_url=str(settings.get("gpt54_endpoint_url", "https://api.openai.com/v1/responses")),
            timeout_seconds=float(settings.get("gpt54_timeout_seconds", 60.0)),
            mock_mode=bool(settings.get("gpt54_mock_mode", False)),
            model_name=str(settings.get("gpt54_model_name", "gpt-5.5")),
            api_key_env=str(settings.get("gpt54_api_key_env", "OPENAI_API_KEY")),
            reasoning_effort=str(settings.get("gpt54_reasoning_effort", "medium")),
            use_web_search=bool(settings.get("gpt54_use_web_search", False)),
            search_context_size=str(settings.get("gpt54_search_context_size", "medium")),
            user_location_city=str(settings.get("gpt54_user_location_city", "")),
            user_location_region=str(settings.get("gpt54_user_location_region", "")),
            user_location_country=str(settings.get("gpt54_user_location_country", "")),
            user_location_timezone=str(settings.get("gpt54_user_location_timezone", "")),
        )
    )
