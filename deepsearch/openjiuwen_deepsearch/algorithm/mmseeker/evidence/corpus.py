"""Persistent, provenance-preserving MMSeeker evidence objects."""

from __future__ import annotations

from copy import deepcopy
from urllib.parse import urldefrag


class LocalEvidenceCorpus:
    """In-trajectory evidence corpus with stable parent/child identifiers."""

    def __init__(self, initial_objects=None):
        self.objects = deepcopy(initial_objects or {})
        self._next_numbers = {}
        self._page_by_url = {}
        for evidence_id, evidence in self.objects.items():
            if evidence.get("type") == "webpage" and evidence.get("url"):
                self._page_by_url[self._canonical_url(evidence["url"])] = (
                    evidence_id
                )

    @staticmethod
    def _canonical_url(url):
        return urldefrag(str(url).strip())[0]

    def next_id(self, kind):
        number = self._next_numbers.get(kind, 0) + 1
        self._next_numbers[kind] = number
        evidence_id = f"{kind}_{number:04d}"
        while evidence_id in self.objects:
            number += 1
            self._next_numbers[kind] = number
            evidence_id = f"{kind}_{number:04d}"
        return evidence_id

    def get(self, evidence_id):
        return self.objects.get(evidence_id)

    def require(self, evidence_id):
        evidence = self.get(evidence_id)
        if evidence is None:
            raise KeyError(evidence_id)
        return evidence

    def put(self, evidence):
        evidence_id = evidence.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id:
            raise ValueError("evidence object requires a stable evidence_id")
        if evidence_id in self.objects:
            raise ValueError(f"evidence_id already exists: {evidence_id}")
        self.objects[evidence_id] = deepcopy(evidence)
        return evidence_id

    def register_page(self, *, url, source_id, title=None):
        canonical_url = self._canonical_url(url)
        existing_id = self._page_by_url.get(canonical_url)
        if existing_id:
            return existing_id, False
        page_id = self.next_id("page")
        self.put(
            {
                "evidence_id": page_id,
                "type": "webpage",
                "url": canonical_url,
                "title": title,
                "source_id": source_id,
                "representations": {},
            }
        )
        self._page_by_url[canonical_url] = page_id
        return page_id, True

    def set_representation(self, page_id, modality, evidence_ids):
        page = self.require(page_id)
        if page.get("type") != "webpage":
            raise ValueError(f"{page_id!r} is not a webpage")
        page.setdefault("representations", {})[modality] = list(evidence_ids)

    def representation_ids(self, page_id, modality):
        page = self.require(page_id)
        return list((page.get("representations") or {}).get(modality) or [])

    def add_text(self, *, page_id, text, metadata=None):
        evidence_id = self.next_id("text")
        self.put(
            {
                "evidence_id": evidence_id,
                "type": "webpage_text",
                "parent_id": page_id,
                "text": text,
                "metadata": deepcopy(metadata or {}),
            }
        )
        self.set_representation(page_id, "text", [evidence_id])
        return evidence_id

    def add_render(self, *, page_id, images, metadata=None):
        render_id = self.next_id("render")
        image_ids = []
        for image in images:
            image_id = self.next_id("image")
            self.put(
                {
                    "evidence_id": image_id,
                    "type": "image",
                    "parent_id": render_id,
                    **deepcopy(image),
                }
            )
            image_ids.append(image_id)
        self.put(
            {
                "evidence_id": render_id,
                "type": "webpage_render",
                "parent_id": page_id,
                "image_ids": image_ids,
                "metadata": deepcopy(metadata or {}),
            }
        )
        self.set_representation(page_id, "visual", [render_id])
        return render_id, image_ids

    def add_span(self, *, source_text_id, text, start, end, query):
        evidence_id = self.next_id("span")
        self.put(
            {
                "evidence_id": evidence_id,
                "type": "text_span",
                "parent_id": source_text_id,
                "text": text,
                "position": {"start": start, "end": end},
                "query": query,
            }
        )
        return evidence_id

    def add_crop(self, *, parent_id, crop, query=None, batch_index=None):
        evidence_id = self.next_id("crop")
        self.put(
            {
                "evidence_id": evidence_id,
                "type": "crop",
                "parent_id": parent_id,
                "query": query,
                "batch_index": batch_index,
                **deepcopy(crop),
            }
        )
        return evidence_id

    def snapshot(self):
        return deepcopy(self.objects)
