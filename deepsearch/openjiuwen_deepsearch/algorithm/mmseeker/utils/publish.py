"""Explicit, opt-in publication backends for Lens-compatible crop URLs."""

import base64
import os
from urllib.parse import quote

import requests


class ImagePublicationError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class GitHubCropPublisher:
    """Publish content-addressed crops to a dedicated public GitHub repository.

    This backend is intended for non-sensitive development fixtures. Git history
    is durable, so deleting a file later is not a privacy erasure mechanism.
    """

    api_version = "2022-11-28"

    def __init__(
        self,
        token,
        repository,
        branch="main",
        path_prefix="mmseeker-crops",
        api_url="https://api.github.com",
        session=None,
        public_session=None,
        verify_public_url=True,
    ):
        if not token:
            raise ValueError("CROP_GITHUB_TOKEN is required")
        if (
            not repository
            or repository.count("/") != 1
            or any(not part for part in repository.split("/"))
        ):
            raise ValueError(
                "CROP_GITHUB_REPOSITORY must be 'owner/repository'"
            )
        self.token = token
        self.repository = repository
        self.branch = branch or "main"
        self.path_prefix = path_prefix.strip("/")
        self.api_url = api_url.rstrip("/")
        self.session = session or requests.Session()
        self.public_session = public_session or requests.Session()
        self.verify_public_url = verify_public_url
        self._validated_public_repo = False

    @property
    def _headers(self):
        return {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": self.api_version,
        }

    def _validate_public_repository(self):
        if self._validated_public_repo:
            return
        response = self.session.get(
            f"{self.api_url}/repos/{self.repository}",
            headers=self._headers,
            timeout=15,
        )
        if response.status_code != 200:
            raise ImagePublicationError(
                "github_repository_unavailable",
                f"GitHub repository check failed with HTTP {response.status_code}",
            )
        try:
            is_private = bool(response.json()["private"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ImagePublicationError(
                "github_invalid_response",
                f"invalid GitHub repository response: {exc}",
            ) from exc
        if is_private:
            raise ImagePublicationError(
                "github_repository_private",
                "Lens publication requires a dedicated public GitHub repository",
            )
        self._validated_public_repo = True

    def _contents_url(self, remote_path):
        encoded_path = quote(remote_path, safe="/")
        return (
            f"{self.api_url}/repos/{self.repository}/contents/{encoded_path}"
        )

    def _verify_public_image(self, url):
        response = self.public_session.get(url, timeout=15)
        content_type = response.headers.get("Content-Type", "").lower()
        if response.status_code != 200 or not content_type.startswith(
            "image/"
        ):
            raise ImagePublicationError(
                "published_crop_unreachable",
                "GitHub returned a URL that is not anonymously reachable as an image",
            )

    def __call__(self, image_path, image_id):
        self._validate_public_repository()
        if not os.path.isfile(image_path):
            raise ImagePublicationError(
                "invalid_crop",
                "crop file does not exist",
            )
        filename = f"{image_id}.png"
        remote_path = (
            f"{self.path_prefix}/{filename}" if self.path_prefix else filename
        )
        contents_url = self._contents_url(remote_path)
        existing = self.session.get(
            contents_url,
            headers=self._headers,
            params={"ref": self.branch},
            timeout=15,
        )
        if existing.status_code == 200:
            try:
                download_url = existing.json()["download_url"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ImagePublicationError(
                    "github_invalid_response",
                    f"invalid GitHub contents response: {exc}",
                ) from exc
            if self.verify_public_url:
                self._verify_public_image(download_url)
            return download_url
        if existing.status_code != 404:
            raise ImagePublicationError(
                "github_contents_unavailable",
                f"GitHub contents check failed with HTTP {existing.status_code}",
            )

        with open(image_path, "rb") as handle:
            content = base64.b64encode(handle.read()).decode("ascii")
        response = self.session.put(
            contents_url,
            headers=self._headers,
            json={
                "message": f"Publish MMSeeker crop {image_id}",
                "content": content,
                "branch": self.branch,
            },
            timeout=30,
        )
        if response.status_code not in (200, 201):
            raise ImagePublicationError(
                "github_publish_failed",
                f"GitHub crop upload failed with HTTP {response.status_code}",
            )
        try:
            download_url = response.json()["content"]["download_url"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ImagePublicationError(
                "github_invalid_response",
                f"invalid GitHub upload response: {exc}",
            ) from exc
        if self.verify_public_url:
            self._verify_public_image(download_url)
        return download_url


def build_crop_publisher(config):
    """Build the explicitly selected publication backend."""
    backend = config.CROP_PUBLISHER
    if not backend:
        return None
    if backend == "github":
        return GitHubCropPublisher(
            token=config.CROP_GITHUB_TOKEN,
            repository=config.CROP_GITHUB_REPOSITORY,
            branch=config.CROP_GITHUB_BRANCH,
            path_prefix=config.CROP_GITHUB_PATH_PREFIX,
            api_url=config.CROP_GITHUB_API_URL,
        )
    raise ValueError(f"unsupported CROP_PUBLISHER: {backend!r}")
