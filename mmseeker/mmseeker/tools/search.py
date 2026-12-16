import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests

from mmseeker.config import config
from mmseeker.utils.publish import ImagePublicationError, build_crop_publisher

_AUTO_PUBLISHER = object()
_SERPER_KEY_LOCK = threading.Lock()
_EXHAUSTED_SERPER_KEYS = set()
_CREDIT_EXHAUSTED_MARKERS = (
    "not enough credits",
    "insufficient credits",
    "insufficient balance",
    "credit balance",
    "credits exhausted",
)


class SearchEngine:
    """Serper Web, Google Images, and Google Lens with cache-first lookup."""

    engine_name = "serper-google"
    ENDPOINTS = {
        "web": "https://google.serper.dev/search",
        "images": "https://google.serper.dev/images",
        "lens": "https://google.serper.dev/lens",
    }

    def __init__(
        self,
        api_key=None,
        session=None,
        image_publisher=_AUTO_PUBLISHER,
    ):
        if api_key is None:
            self.api_keys = config.SERPER_API_KEYS
        elif isinstance(api_key, str):
            self.api_keys = (api_key,) if api_key else ()
        else:
            self.api_keys = tuple(key for key in api_key if key)
        # Keep this attribute for callers that inspect the configured key.
        self.api_key = self.api_keys[0] if self.api_keys else ""
        self.session = session or requests.Session()
        self.image_publisher = (
            build_crop_publisher(config)
            if image_publisher is _AUTO_PUBLISHER
            else image_publisher
        )

    @staticmethod
    def _normalize_query(query):
        return " ".join(query.split()).casefold()

    def _cache_path(self, identifier, search_type):
        material = json.dumps(
            {
                "identifier": identifier,
                "engine": self.engine_name,
                "search_type": search_type,
                "cache_version": 3,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(material.encode()).hexdigest()
        return os.path.join(config.SEARCH_CACHE_DIR, f"{digest}.json")

    def _read_cache(self, path, top_k, started):
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                cached = json.load(handle)
            captured_at = datetime.fromisoformat(
                cached["captured_at"].replace("Z", "+00:00")
            )
            age = max(
                0.0,
                (datetime.now(timezone.utc) - captured_at).total_seconds(),
            )
            if age > config.SEARCH_CACHE_TTL_SECONDS:
                return None
            if int(cached.get("top_k", 0)) < top_k:
                return None
            cached["results"] = cached.get("results", [])[:top_k]
            cached["top_k"] = top_k
            cached["cache_hit"] = True
            cached["cache_age_seconds"] = round(age, 2)
            cached["latency_ms"] = round(
                (time.monotonic() - started) * 1000, 2
            )
            return cached
        except (
            OSError,
            KeyError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ):
            return None

    @staticmethod
    def _normalize_web(raw_results):
        results = []
        for raw in raw_results:
            url = raw.get("link") or raw.get("url")
            if not url:
                continue
            results.append(
                {
                    "result_id": len(results),
                    "title": raw.get("title", ""),
                    "snippet": raw.get("snippet", ""),
                    "url": url,
                    "domain": urlparse(url).netloc.lower(),
                }
            )
        return results

    @staticmethod
    def _normalize_images(raw_results):
        results = []
        for raw in raw_results:
            page_url = raw.get("link") or raw.get("url")
            image_url = raw.get("imageUrl") or raw.get("image_url")
            if not page_url and not image_url:
                continue
            page_url = page_url or image_url
            results.append(
                {
                    "result_id": len(results),
                    "title": raw.get("title", ""),
                    "snippet": raw.get("source", ""),
                    "url": page_url,
                    "domain": raw.get("domain")
                    or urlparse(page_url).netloc.lower(),
                    "image_url": image_url,
                    "thumbnail_url": raw.get("thumbnailUrl")
                    or raw.get("thumbnail_url"),
                    "image_width": raw.get("imageWidth"),
                    "image_height": raw.get("imageHeight"),
                }
            )
        return results

    def _error(self, code, message, started, search_type, **extra):
        return {
            "ok": False,
            "error": {"code": code, "message": message},
            "search_type": search_type,
            "engine": self.engine_name,
            "latency_ms": round((time.monotonic() - started) * 1000, 2),
            "cache_hit": False,
            **extra,
        }

    @staticmethod
    def _credit_exhausted(message):
        normalized = str(message or "").casefold()
        return any(
            marker in normalized for marker in _CREDIT_EXHAUSTED_MARKERS
        )

    def _next_api_key(self, attempted):
        with _SERPER_KEY_LOCK:
            return next(
                (
                    key
                    for key in self.api_keys
                    if key not in attempted
                    and key not in _EXHAUSTED_SERPER_KEYS
                ),
                None,
            )

    @staticmethod
    def _mark_api_key_exhausted(api_key):
        with _SERPER_KEY_LOCK:
            _EXHAUSTED_SERPER_KEYS.add(api_key)

    def _post(self, search_type, payload):
        last_error = None
        response = None
        attempted_keys = set()
        while True:
            api_key = self._next_api_key(attempted_keys)
            if api_key is None:
                if attempted_keys:
                    last_error = (
                        "credits exhausted for all configured Serper API keys"
                    )
                break
            attempted_keys.add(api_key)
            rotate_key = False
            for attempt in range(config.SEARCH_RETRIES + 1):
                try:
                    response = self.session.post(
                        self.ENDPOINTS[search_type],
                        json=payload,
                        headers={
                            "X-API-KEY": api_key,
                            "Content-Type": "application/json",
                        },
                        timeout=config.SEARCH_TIMEOUT_SECONDS,
                    )
                    if response.status_code == 200:
                        return response, None
                    try:
                        detail = response.json().get("message")
                    except (ValueError, AttributeError):
                        detail = None
                    last_error = detail or f"HTTP {response.status_code}"
                    if self._credit_exhausted(last_error):
                        self._mark_api_key_exhausted(api_key)
                        rotate_key = True
                        break
                    # Check quota before dropping untrusted provider text.
                    last_error = f"HTTP {response.status_code}"
                    if response.status_code < 500:
                        return response, last_error
                except requests.RequestException as exc:
                    last_error = type(exc).__name__
                if attempt < config.SEARCH_RETRIES:
                    continue
            if not rotate_key:
                break
        return response, last_error or "unknown search error"

    def _text_search(self, query, top_k, search_type):
        started = time.monotonic()
        if not isinstance(query, str) or not query.strip():
            return self._error(
                "invalid_query",
                "query must be a non-empty string",
                started,
                search_type,
                query=query,
            )
        query = query.strip()
        identifier = self._normalize_query(query)
        path = self._cache_path(identifier, search_type)
        cached = self._read_cache(path, top_k, started)
        if cached is not None:
            return cached
        if not self.api_keys:
            return self._error(
                "missing_api_key",
                "SERPER_API_KEYS or SERPER_API_KEY is not configured",
                started,
                search_type,
                query=query,
            )

        response, request_error = self._post(
            search_type, {"q": query, "num": top_k}
        )
        if response is None or response.status_code != 200:
            return self._error(
                "search_failed",
                request_error,
                started,
                search_type,
                query=query,
            )
        try:
            payload = response.json()
            if search_type == "web":
                results = self._normalize_web(
                    payload.get("organic", [])[:top_k]
                )
            else:
                results = self._normalize_images(
                    payload.get("images", [])[:top_k]
                )
        except (ValueError, AttributeError) as exc:
            return self._error(
                "invalid_response", str(exc), started, search_type, query=query
            )
        observation = {
            "ok": True,
            "query": query,
            "search_type": search_type,
            "engine": self.engine_name,
            "top_k": top_k,
            "results": results,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "latency_ms": round((time.monotonic() - started) * 1000, 2),
            "cache_hit": False,
            "cache_age_seconds": 0,
        }
        self._write_cache(path, observation)
        return observation

    @staticmethod
    def _write_cache(path, observation):
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(observation, handle, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def search(self, query, top_k=None):
        return self._text_search(query, top_k or config.SEARCH_TOP_K, "web")

    def image_search(self, query, top_k=None):
        return self._text_search(query, top_k or config.SEARCH_TOP_K, "images")

    def _public_image_url(self, image_path, image_id):
        if self.image_publisher is not None:
            return self.image_publisher(image_path, image_id)
        if config.CROP_PUBLIC_BASE_URL:
            return (
                f"{config.CROP_PUBLIC_BASE_URL}/{os.path.basename(image_path)}"
            )
        return None

    def visual_search(self, image_path, image_id, image_sha256, top_k=None):
        """Run Lens for a registered crop. Serper requires a public image URL."""
        started = time.monotonic()
        top_k = top_k or config.SEARCH_TOP_K
        if not image_path or not os.path.exists(image_path):
            return self._error(
                "invalid_crop",
                "registered crop file does not exist",
                started,
                "lens",
                image=image_id,
            )
        path = self._cache_path(image_sha256, "lens")
        cached = self._read_cache(path, top_k, started)
        if cached is not None:
            return cached
        try:
            publish_id = (
                f"crop_{image_sha256[:20]}"
                if isinstance(image_sha256, str) and image_sha256.strip()
                else image_id
            )
            public_url = self._public_image_url(image_path, publish_id)
        except ImagePublicationError as exc:
            return self._error(
                exc.code,
                exc.message,
                started,
                "lens",
                image=image_id,
            )
        except (OSError, requests.RequestException, ValueError) as exc:
            return self._error(
                "crop_publish_failed",
                str(exc),
                started,
                "lens",
                image=image_id,
            )
        if not public_url:
            return self._error(
                "crop_not_public",
                "Lens requires a public crop URL; configure CROP_PUBLIC_BASE_URL "
                "or inject SearchEngine(image_publisher=...)",
                started,
                "lens",
                image=image_id,
            )
        if not self.api_keys:
            return self._error(
                "missing_api_key",
                "SERPER_API_KEYS or SERPER_API_KEY is not configured",
                started,
                "lens",
                image=image_id,
            )
        response, request_error = self._post("lens", {"url": public_url})
        if response is None or response.status_code != 200:
            return self._error(
                "visual_search_failed",
                request_error,
                started,
                "lens",
                image=image_id,
            )
        try:
            payload = response.json()
            raw_results = (
                payload.get("organic")
                or payload.get("visualMatches")
                or payload.get("images")
                or []
            )
            results = self._normalize_images(raw_results[:top_k])
        except (ValueError, AttributeError) as exc:
            return self._error(
                "invalid_response",
                str(exc),
                started,
                "lens",
                image=image_id,
            )
        observation = {
            "ok": True,
            "image": image_id,
            "public_url": public_url,
            "search_type": "lens",
            "engine": self.engine_name,
            "top_k": top_k,
            "results": results,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "latency_ms": round((time.monotonic() - started) * 1000, 2),
            "cache_hit": False,
            "cache_age_seconds": 0,
        }
        self._write_cache(path, observation)
        return observation
