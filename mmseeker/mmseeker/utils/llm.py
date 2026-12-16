"""Multimodal client for OpenAI-compatible APIs."""

from __future__ import annotations

import base64
import mimetypes
import time

from mmseeker.config import config


class LLMClient:
    def __init__(
        self,
        model_name=None,
        base_url=None,
        api_key=None,
        client=None,
        sleep_fn=None,
    ):
        self.model_name = model_name or config.MODEL_NAME
        self.sleep_fn = sleep_fn or time.sleep
        self.last_request_attempts = 0
        self.last_retry_delays = []
        self.client = client
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(
                base_url=base_url or config.OPENAI_BASE_URL,
                api_key=api_key or config.OPENAI_API_KEY,
                timeout=config.MODEL_REQUEST_TIMEOUT_SECONDS,
                max_retries=0,
            )

    @staticmethod
    def encode_image(image_path):
        mime_type, _ = mimetypes.guess_type(image_path)
        with open(image_path, "rb") as handle:
            encoded = base64.b64encode(handle.read()).decode("ascii")
        return f"data:{mime_type or 'image/jpeg'};base64,{encoded}"

    def _messages(self, system_prompt, user_prompt, image_paths, image_labels):
        content = [{"type": "text", "text": user_prompt}]
        labels = image_labels or []
        for index, image_path in enumerate(image_paths or []):
            if index < len(labels):
                content.append({"type": "text", "text": str(labels[index])})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self.encode_image(image_path)},
                }
            )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

    @staticmethod
    def _response_text(response):
        content = response.choices[0].message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(item.get("text") or "")
                for item in content
                if isinstance(item, dict)
            )
        return str(content or "")

    def generate(
        self,
        system_prompt,
        user_prompt,
        image_paths=None,
        image_labels=None,
        temperature=0.7,
        max_tokens=2048,
    ):
        messages = self._messages(
            system_prompt, user_prompt, image_paths, image_labels
        )
        last_error = None
        self.last_retry_delays = []
        for attempt in range(1, max(1, config.MODEL_RETRIES) + 1):
            self.last_request_attempts = attempt
            try:
                request = {
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                response = self.client.chat.completions.create(**request)
                content = self._response_text(response)
                if not content:
                    raise ValueError("model returned an empty response")
                return content
            except Exception as exc:
                last_error = exc
                if attempt >= max(1, config.MODEL_RETRIES):
                    break
                delay = config.MODEL_RETRY_BACKOFF_SECONDS * attempt
                self.last_retry_delays.append(delay)
                self.sleep_fn(delay)
        raise RuntimeError(
            f"model request failed after {self.last_request_attempts} "
            f"attempt(s): {type(last_error).__name__}"
        ) from None
