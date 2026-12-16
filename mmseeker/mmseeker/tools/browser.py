"""MMSeeker browser with cleaned text and full-page tiling."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from PIL import Image, ImageChops

from mmseeker.config import config


class BrowserError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self):
        return {"code": self.code, "message": self.message}


def prepare_user_image(image_path):
    """Validate and archive one immutable user image as PNG."""
    if not isinstance(image_path, (str, os.PathLike)):
        raise ValueError("user_img must be a filesystem path")
    image_path = os.path.abspath(os.fspath(image_path))
    if not os.path.isfile(image_path):
        raise ValueError(f"user image does not exist: {image_path}")
    size_bytes = os.path.getsize(image_path)
    if size_bytes <= 0 or size_bytes > config.MAX_USER_IMAGE_BYTES:
        raise ValueError(
            f"user image must be between 1 and {config.MAX_USER_IMAGE_BYTES} bytes"
        )
    try:
        with Image.open(image_path) as candidate:
            candidate.verify()
        with open(image_path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        archived_path = os.path.join(
            config.USER_IMAGE_CACHE_DIR, f"user_{digest[:20]}.png"
        )
        with Image.open(image_path).convert("RGB") as image:
            width, height = image.size
            if not os.path.exists(archived_path):
                image.save(archived_path, "PNG")
    except (OSError, Image.UnidentifiedImageError) as exc:
        raise ValueError(f"invalid user image: {exc}") from exc
    return {
        "image_id": f"user_{digest[:20]}",
        "path": archived_path,
        "model_path": archived_path,
        "sha256": digest,
        "width": width,
        "height": height,
        "model_width": width,
        "model_height": height,
        "source_path": image_path,
    }


def prepare_user_images(image_paths):
    """Validate and archive an ordered collection of immutable user images."""
    if image_paths is None:
        return []
    if isinstance(image_paths, (str, os.PathLike)):
        image_paths = [image_paths]
    elif not isinstance(image_paths, (list, tuple)):
        raise ValueError(
            "user_img must be a filesystem path or a list/tuple of filesystem paths"
        )
    if len(image_paths) > config.MAX_USER_IMAGES:
        raise ValueError(
            f"user_img accepts at most {config.MAX_USER_IMAGES} images"
        )
    return [prepare_user_image(image_path) for image_path in image_paths]


def _expand_pixel_interval(start, end, limit, minimum_size):
    """Expand an interval in-bounds without resampling or synthetic pixels."""
    target_size = min(limit, minimum_size)
    missing = target_size - (end - start)
    if missing <= 0:
        return start, end
    start -= missing // 2
    end += missing - (missing // 2)
    if start < 0:
        end = min(limit, end - start)
        start = 0
    if end > limit:
        start = max(0, start - (end - limit))
        end = limit
    return start, end


def create_crop(image_path, source_image_id, region):
    """Create a deterministic crop from source pixels without resampling."""
    if not image_path or not os.path.isfile(image_path):
        raise BrowserError(
            "invalid_crop_target", "crop target file does not exist"
        )
    try:
        with open(image_path, "rb") as handle:
            source_sha256 = hashlib.sha256(handle.read()).hexdigest()
    except OSError as exc:
        raise BrowserError("invalid_crop_target", str(exc)) from exc
    material = json.dumps(
        {
            "crop_render_version": 3,
            "source_image_id": source_image_id,
            "source_sha256": source_sha256,
            "region": region,
            "minimum_side_pixels": config.MIN_MODEL_IMAGE_SIDE_PIXELS,
        },
        sort_keys=True,
    )
    key = hashlib.sha256(material.encode()).hexdigest()[:20]
    path = os.path.join(config.CROP_CACHE_DIR, f"crop_{key}.png")
    with Image.open(image_path) as source_image:
        width, height = source_image.size
    left, right = _expand_pixel_interval(
        round(region["x1"] * width),
        round(region["x2"] * width),
        width,
        config.MIN_MODEL_IMAGE_SIDE_PIXELS,
    )
    top, bottom = _expand_pixel_interval(
        round(region["y1"] * height),
        round(region["y2"] * height),
        height,
        config.MIN_MODEL_IMAGE_SIDE_PIXELS,
    )
    box = (left, top, right, bottom)
    crop_width = box[2] - box[0]
    crop_height = box[3] - box[1]
    if crop_width <= 0 or crop_height <= 0:
        raise BrowserError(
            "invalid_crop_region",
            "crop region contains no source pixels",
        )
    if not os.path.exists(path):
        with Image.open(image_path).convert("RGB") as image:
            crop = image.crop(box)
            crop.save(path, "PNG")
    with open(path, "rb") as handle:
        content_hash = hashlib.sha256(handle.read()).hexdigest()
    return {
        "crop_id": f"crop_{content_hash[:20]}",
        "path": path,
        "sha256": content_hash,
        "source_image_id": source_image_id,
        "source_sha256": source_sha256,
        "region": region,
        "effective_region": {
            "x1": box[0] / width,
            "y1": box[1] / height,
            "x2": box[2] / width,
            "y2": box[3] / height,
        },
        "resized_content_size": [crop_width, crop_height],
        "output_size": [crop_width, crop_height],
    }


class BaseBrowserRenderer:
    """One persistent page. Body content leaves this class only as PNG pixels."""

    def __init__(self):
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._executor = None
        self._executor_lock = threading.Lock()
        self.browser_version = None
        self.current_page_id = None
        self.current_screenshot_id = None
        self.current_screenshot_path = None
        self._view_index = 0
        self._opened_at = None

    @property
    def browser_config(self):
        result = dict(config.browser_fingerprint)
        result["chromium_version"] = self.browser_version
        return result

    def _submit(self, function, *args):
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="mmseeker-browser",
                )
            executor = self._executor
        return executor.submit(function, *args).result()

    def _start(self):
        if self._browser is not None:
            return
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=True,
            downloads_path=config.CACHE_DIR,
        )
        self.browser_version = self._browser.version
        self._context = self._browser.new_context(
            viewport={
                "width": config.VIEWPORT_WIDTH,
                "height": config.VIEWPORT_HEIGHT,
            },
            device_scale_factor=config.DEVICE_SCALE_FACTOR,
            user_agent=config.USER_AGENT,
            locale=config.LOCALE,
            timezone_id=config.TIMEZONE_ID,
            accept_downloads=False,
            permissions=[],
        )
        self._page = self._context.new_page()
        self._page.set_default_timeout(config.PAGE_LOAD_TIMEOUT_SECONDS * 1000)
        self._page.on("download", lambda download: download.cancel())

    def start(self):
        """Start Playwright on its dedicated thread."""
        return self._submit(self._start)

    def _close(self):
        for resource in (self._context, self._browser):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    pass
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
        self._playwright = self._browser = self._context = self._page = None

    def close(self):
        """Close Playwright on its owning thread and stop that thread."""
        with self._executor_lock:
            executor = self._executor
        if executor is None:
            return
        executor.submit(self._close).result()
        executor.shutdown(wait=True)
        with self._executor_lock:
            if self._executor is executor:
                self._executor = None

    def _snapshot_directory(self, url):
        material = json.dumps(
            {
                "url": url,
                "browser": self.browser_config,
                "snapshot_version": 1,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(material.encode()).hexdigest()[:20]
        path = os.path.join(config.SCREENSHOT_CACHE_DIR, digest)
        os.makedirs(path, exist_ok=True)
        return path

    def _capture_fullpage_tiles(self):
        self._view_index += 1
        self.current_screenshot_id = f"{self.current_page_id}_fullpage"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = self._snapshot_directory(self._page.url)
        full_path = os.path.join(
            directory, f"{timestamp}_{self.current_screenshot_id}.png"
        )
        self._page.screenshot(path=full_path, full_page=True, type="png")
        self._assert_nonblank(full_path)

        tile_height = config.FULL_PAGE_TILE_HEIGHT
        overlap = config.FULL_PAGE_TILE_OVERLAP
        max_tiles = config.MAX_FULL_PAGE_TILES
        if (
            tile_height < 1
            or (max_tiles is not None and max_tiles < 1)
            or not 0 <= overlap < tile_height
        ):
            raise BrowserError(
                "invalid_fullpage_tile_config",
                "full-page tiling requires positive height/count and "
                "0 <= overlap < tile height",
            )
        with Image.open(full_path).convert("RGB") as full_image:
            width, height = full_image.size
            stride = tile_height - overlap
            all_starts = list(
                range(0, max(1, height - tile_height + 1), stride)
            )
            final_start = max(0, height - tile_height)
            if not all_starts or all_starts[-1] != final_start:
                all_starts.append(final_start)
            all_starts = sorted(set(all_starts))
            sampled = max_tiles is not None and len(all_starts) > max_tiles
            if sampled:
                indices = [
                    round(index * (len(all_starts) - 1) / (max_tiles - 1))
                    if max_tiles > 1
                    else 0
                    for index in range(max_tiles)
                ]
                starts = [all_starts[index] for index in sorted(set(indices))]
            else:
                starts = all_starts
            tile_paths = []
            tile_regions = []
            for index, top in enumerate(starts, start=1):
                bottom = min(height, top + tile_height)
                tile_path = os.path.join(
                    directory,
                    f"{timestamp}_{self.current_screenshot_id}_tile_{index:02d}.png",
                )
                full_image.crop((0, top, width, bottom)).save(tile_path, "PNG")
                tile_paths.append(tile_path)
                tile_regions.append(
                    {
                        "index": index,
                        "top": top,
                        "bottom": bottom,
                        "height": bottom - top,
                    }
                )

        self.current_screenshot_path = full_path
        return {
            "full_page_path": full_path,
            "tile_paths": tile_paths,
            "tile_regions": tile_regions,
            "document_size": {"width": width, "height": height},
            "sampled": sampled,
        }

    def _prime_fullpage_lazy_content(self):
        """Sweep the page internally so below-fold lazy media loads before capture."""
        max_steps = config.FULL_PAGE_LAZY_LOAD_MAX_STEPS
        if max_steps < 0:
            raise BrowserError(
                "invalid_fullpage_lazy_load_config",
                "FULL_PAGE_LAZY_LOAD_MAX_STEPS must be non-negative",
            )
        initial = self._page.evaluate(
            """() => ({
                y: window.scrollY,
                innerHeight: window.innerHeight,
                scrollHeight: Math.max(
                  document.body ? document.body.scrollHeight : 0,
                  document.documentElement.scrollHeight
                )
            })"""
        )
        initial_height = initial["scrollHeight"]
        steps = 0
        reached_bottom = initial_height <= initial["innerHeight"]
        stalled = False
        while steps < max_steps and not reached_bottom:
            before = self._page.evaluate(
                """() => ({
                    y: window.scrollY,
                    innerHeight: window.innerHeight,
                    scrollHeight: Math.max(
                      document.body ? document.body.scrollHeight : 0,
                      document.documentElement.scrollHeight
                    )
                })"""
            )
            max_y = max(0, before["scrollHeight"] - before["innerHeight"])
            if before["y"] >= max_y - 1:
                reached_bottom = True
                break
            distance = max(
                1,
                round(before["innerHeight"] * config.LAZY_LOAD_VIEWPORT_RATIO),
            )
            target = min(max_y, before["y"] + distance)
            self._page.evaluate("(y) => window.scrollTo(0, y)", target)
            if config.LAZY_LOAD_WAIT_SECONDS:
                self._page.wait_for_timeout(
                    config.LAZY_LOAD_WAIT_SECONDS * 1000
                )
            steps += 1
            after = self._page.evaluate(
                """() => ({
                    y: window.scrollY,
                    innerHeight: window.innerHeight,
                    scrollHeight: Math.max(
                      document.body ? document.body.scrollHeight : 0,
                      document.documentElement.scrollHeight
                    )
                })"""
            )
            if after["y"] <= before["y"] + 1:
                stalled = True
                break
            reached_bottom = after["y"] >= (
                max(0, after["scrollHeight"] - after["innerHeight"]) - 1
            )

        final_height = self._page.evaluate(
            """() => Math.max(
                document.body ? document.body.scrollHeight : 0,
                document.documentElement.scrollHeight
            )"""
        )
        self._page.evaluate("window.scrollTo(0, 0)")
        if config.LAZY_LOAD_WAIT_SECONDS:
            self._page.wait_for_timeout(config.LAZY_LOAD_WAIT_SECONDS * 1000)
        return {
            "steps": steps,
            "initial_document_height": initial_height,
            "final_document_height": final_height,
            "reached_bottom": reached_bottom,
            "truncated": not reached_bottom and steps >= max_steps,
            "stalled": stalled,
        }

    @staticmethod
    def _assert_nonblank(path):
        with Image.open(path).convert("RGB") as image:
            extrema = ImageChops.difference(
                image, Image.new("RGB", image.size, image.getpixel((0, 0)))
            ).getbbox()
            if extrema is None:
                raise BrowserError(
                    "blank_screenshot", "rendered screenshot is blank"
                )

    def _assert_not_blocked_page(self):
        try:
            body_text = self._page.locator("body").inner_text(timeout=1000)
        except Exception:
            return
        normalized = " ".join(body_text.lower().split())
        block_markers = {
            "whaleguard block",
            "access denied",
            "request blocked",
        }
        if normalized in block_markers:
            raise BrowserError(
                "page_access_blocked",
                f"page rendered a block response: {normalized}",
            )

    def _dismiss_overlays(self):
        if not config.DISMISS_OVERLAYS:
            return
        script = """
        () => {
          const labels = ['accept', 'accept all', 'agree', 'allow all',
                          'close', 'continue without accepting'];
          for (const el of document.querySelectorAll('button,[role="button"]')) {
            const text = (el.innerText || el.getAttribute('aria-label') || '')
              .trim().toLowerCase();
            if (labels.includes(text)) { el.click(); return true; }
          }
          return false;
        }
        """
        try:
            self._page.evaluate(script)
        except Exception:
            pass

    def _metadata(self):
        values = self._page.evaluate(
            """() => ({
                x: window.scrollX,
                y: window.scrollY,
                innerHeight: window.innerHeight,
                innerWidth: window.innerWidth,
                scrollHeight: Math.max(
                  document.body ? document.body.scrollHeight : 0,
                  document.documentElement.scrollHeight
                )
            })"""
        )
        max_y = max(0, values["scrollHeight"] - values["innerHeight"])
        y = max(0, min(values["y"], max_y))
        return {
            "page_id": self.current_page_id,
            "url": self._page.url,
            "title": self._page.title(),
            "scroll_position": round(y / max_y, 6) if max_y else 0.0,
            "scroll_y": round(y, 2),
            "at_top": y <= 1,
            "at_bottom": y >= max_y - 1,
            "viewport": {
                "width": values["innerWidth"],
                "height": values["innerHeight"],
            },
            "screenshot_id": self.current_screenshot_id,
        }

    def _ensure_page_stay_budget(self):
        if (
            self._opened_at is not None
            and time.monotonic() - self._opened_at
            > config.MAX_PAGE_STAY_SECONDS
        ):
            raise BrowserError(
                "page_stay_timeout", "maximum time on the current page reached"
            )

    def _open(self, url, page_id):
        started = time.monotonic()
        try:
            self._start()
            self.current_page_id = page_id
            self._view_index = 0
            response = self._page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=config.PAGE_LOAD_TIMEOUT_SECONDS * 1000,
            )
            if response is not None and 400 <= response.status < 500:
                raise BrowserError(
                    f"http_{response.status}",
                    f"page returned HTTP {response.status}",
                )
            redirects = 0
            request = response.request if response is not None else None
            while request is not None and request.redirected_from is not None:
                redirects += 1
                request = request.redirected_from
            if redirects > config.MAX_REDIRECTS:
                raise BrowserError(
                    "too_many_redirects",
                    f"page exceeded maximum redirects ({config.MAX_REDIRECTS})",
                )
            try:
                self._page.wait_for_load_state(
                    "networkidle",
                    timeout=min(5000, config.PAGE_LOAD_TIMEOUT_SECONDS * 1000),
                )
            except Exception:
                pass
            if config.POST_LOAD_WAIT_SECONDS:
                self._page.wait_for_timeout(
                    config.POST_LOAD_WAIT_SECONDS * 1000
                )
            self._page.evaluate(
                f"document.documentElement.style.zoom = {config.PAGE_ZOOM!r}"
            )
            self._page.evaluate("window.scrollTo(0, 0)")
            self._dismiss_overlays()
            self._assert_not_blocked_page()
            self._opened_at = time.monotonic()
            lazy_load = self._prime_fullpage_lazy_content()
            fullpage = self._capture_fullpage_tiles()
            path = fullpage["full_page_path"]
            metadata = self._metadata()
            metadata["screenshot_id"] = self.current_screenshot_id
            metadata.update(
                {
                    "observation_mode": "fullpage_tiles",
                    "document_size": fullpage["document_size"],
                    "tile_count": len(fullpage["tile_paths"]),
                    "tile_regions": fullpage["tile_regions"],
                    "sampled": fullpage["sampled"],
                    "lazy_load": lazy_load,
                }
            )
            return {
                "ok": True,
                "metadata": metadata,
                "screenshot_path": path,
                "model_screenshot_paths": fullpage["tile_paths"],
                "captured_at": datetime.now(timezone.utc).isoformat(),
                "latency_ms": round((time.monotonic() - started) * 1000, 2),
            }
        except BrowserError:
            raise
        except Exception as exc:
            message = str(exc)
            code = (
                "page_load_timeout"
                if "Timeout" in type(exc).__name__
                else "page_load_failed"
            )
            raise BrowserError(code, message) from exc

    def open(self, url, page_id):
        """Render a page on the dedicated Playwright thread."""
        return self._submit(self._open, url, page_id)

    def _crop(self, region):
        if not self.current_screenshot_path or not self.current_screenshot_id:
            raise BrowserError(
                "no_current_screenshot",
                "CROP requires an open page screenshot",
            )
        self._ensure_page_stay_budget()
        started = time.monotonic()
        crop = create_crop(
            self.current_screenshot_path,
            self.current_screenshot_id,
            region,
        )
        return {
            "ok": True,
            "metadata": {
                "crop_id": crop["crop_id"],
                "source_page": self.current_page_id,
                "source_screenshot": self.current_screenshot_id,
                "region": region,
                "scroll_position": self._metadata()["scroll_position"],
                "output_size": crop["output_size"],
                "sha256": crop["sha256"],
            },
            "crop_path": crop["path"],
            "latency_ms": round((time.monotonic() - started) * 1000, 2),
        }

    def crop(self, region):
        """Read page state and crop on the dedicated Playwright thread."""
        return self._submit(self._crop, region)


def crop_image(image_path, region, force=False):
    """Compatibility helper using the new x1/y1/x2/y2 region schema."""
    return create_crop(image_path, os.path.abspath(image_path), region)["path"]


def clean_visible_text(text):
    """Apply conservative, deterministic cleanup without semantic summarization."""
    if not isinstance(text, str):
        return ""
    cleaned_lines = []
    previous = None
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = re.sub(r"[ \t\f\v]+", " ", raw_line).strip()
        if not line or not re.search(r"\w", line, flags=re.UNICODE):
            continue
        if line == previous:
            continue
        cleaned_lines.append(line)
        previous = line
    return "\n".join(cleaned_lines)


class BrowserRenderer(BaseBrowserRenderer):
    """Render bounded full-page tiles and expose cleaned visible page text."""

    def __init__(self, max_full_page_tiles=None):
        super().__init__()
        self.max_full_page_tiles = max_full_page_tiles

    @property
    def browser_config(self):
        result = dict(config.browser_fingerprint)
        result["chromium_version"] = self.browser_version
        result["max_full_page_tiles"] = self.max_full_page_tiles
        return result

    def _capture_fullpage_tiles(self):
        self._view_index += 1
        self.current_screenshot_id = f"{self.current_page_id}_fullpage"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = self._snapshot_directory(self._page.url)
        full_path = os.path.join(
            directory, f"{timestamp}_{self.current_screenshot_id}.png"
        )
        self._page.screenshot(path=full_path, full_page=True, type="png")
        self._assert_nonblank(full_path)

        tile_height = config.FULL_PAGE_TILE_HEIGHT
        overlap = config.FULL_PAGE_TILE_OVERLAP
        if tile_height < 1 or not 0 <= overlap < tile_height:
            raise BrowserError(
                "invalid_fullpage_tile_config",
                "full-page tiling requires positive height and "
                "0 <= overlap < tile height",
            )
        with Image.open(full_path).convert("RGB") as full_image:
            width, height = full_image.size
            stride = tile_height - overlap
            starts = list(range(0, max(1, height - tile_height + 1), stride))
            final_start = max(0, height - tile_height)
            if not starts or starts[-1] != final_start:
                starts.append(final_start)
            starts = sorted(set(starts))
            total_tile_count = len(starts)
            if self.max_full_page_tiles is not None:
                starts = starts[: max(1, int(self.max_full_page_tiles))]
            tile_paths = []
            tile_regions = []
            for index, top in enumerate(starts, start=1):
                bottom = min(height, top + tile_height)
                tile_path = os.path.join(
                    directory,
                    f"{timestamp}_{self.current_screenshot_id}_tile_{index:04d}.png",
                )
                full_image.crop((0, top, width, bottom)).save(tile_path, "PNG")
                tile_paths.append(tile_path)
                tile_regions.append(
                    {
                        "index": index,
                        "top": top,
                        "bottom": bottom,
                        "height": bottom - top,
                        "document_width": width,
                        "document_height": height,
                    }
                )
        self.current_screenshot_path = full_path
        return {
            "full_page_path": full_path,
            "tile_paths": tile_paths,
            "tile_regions": tile_regions,
            "document_size": {"width": width, "height": height},
            "sampled": len(starts) < total_tile_count,
            "total_tile_count": total_tile_count,
        }

    def _visible_text(self):
        self._ensure_page_stay_budget()
        try:
            raw_text = self._page.locator("body").inner_text()
        except Exception as exc:
            raise BrowserError("page_text_failed", str(exc)) from exc
        return clean_visible_text(raw_text)

    def visible_text(self):
        return self._submit(self._visible_text)

    def _open_resource(self, url, page_id, modalities):
        started = time.monotonic()
        try:
            self._start()
            self.current_page_id = page_id
            self._view_index = 0
            self.current_screenshot_id = None
            self.current_screenshot_path = None
            response = self._page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=config.PAGE_LOAD_TIMEOUT_SECONDS * 1000,
            )
            if response is not None and 400 <= response.status < 500:
                raise BrowserError(
                    f"http_{response.status}",
                    f"page returned HTTP {response.status}",
                )
            redirects = 0
            request = response.request if response is not None else None
            while request is not None and request.redirected_from is not None:
                redirects += 1
                request = request.redirected_from
            if redirects > config.MAX_REDIRECTS:
                raise BrowserError(
                    "too_many_redirects",
                    f"page exceeded maximum redirects ({config.MAX_REDIRECTS})",
                )
            try:
                self._page.wait_for_load_state(
                    "networkidle",
                    timeout=min(5000, config.PAGE_LOAD_TIMEOUT_SECONDS * 1000),
                )
            except Exception:
                pass
            if config.POST_LOAD_WAIT_SECONDS:
                self._page.wait_for_timeout(
                    config.POST_LOAD_WAIT_SECONDS * 1000
                )
            self._page.evaluate(
                f"document.documentElement.style.zoom = {config.PAGE_ZOOM!r}"
            )
            self._page.evaluate("window.scrollTo(0, 0)")
            self._dismiss_overlays()
            self._assert_not_blocked_page()
            self._opened_at = time.monotonic()
            lazy_load = self._prime_fullpage_lazy_content()
            materialized = {"ok": True}
            if "visual" in modalities:
                fullpage = self._capture_fullpage_tiles()
                materialized.update(
                    {
                        "screenshot_path": fullpage["full_page_path"],
                        "tile_paths": fullpage["tile_paths"],
                        "tile_regions": fullpage["tile_regions"],
                    }
                )
            if "text" in modalities:
                materialized["text"] = self._visible_text()
            metadata = self._metadata()
            metadata.update(
                {
                    "observation_mode": sorted(modalities),
                    "lazy_load": lazy_load,
                }
            )
            if "visual" in modalities:
                metadata.update(
                    {
                        "screenshot_id": self.current_screenshot_id,
                        "document_size": fullpage["document_size"],
                        "tile_count": len(fullpage["tile_paths"]),
                        "total_tile_count": fullpage["total_tile_count"],
                        "tile_regions": fullpage["tile_regions"],
                        "sampled": fullpage["sampled"],
                    }
                )
            materialized["metadata"] = metadata
            materialized["latency_ms"] = round(
                (time.monotonic() - started) * 1000, 2
            )
            return materialized
        except BrowserError:
            raise
        except Exception as exc:
            message = str(exc)
            code = (
                "page_load_timeout"
                if "Timeout" in type(exc).__name__
                else "page_load_failed"
            )
            raise BrowserError(code, message) from exc

    def open_resource(self, url, page_id, modalities):
        """Load a known URL and return only the requested materialized forms."""
        return self._submit(self._open_resource, url, page_id, set(modalities))


__all__ = [
    "BrowserError",
    "BrowserRenderer",
    "clean_visible_text",
    "create_crop",
    "prepare_user_images",
]
