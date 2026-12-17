"""Strict validation helpers for model-produced pipeline objects."""

from __future__ import annotations

from typing import Any

REWRITE_TYPES = {"image", "text"}


def _exact_keys(
    payload: dict[str, Any],
    *,
    required: set[str],
    optional: set[str] | None = None,
    label: str,
) -> None:
    optional = optional or set()
    missing = required - set(payload)
    unknown = set(payload) - required - optional
    if missing or unknown:
        raise ValueError(
            f"{label} fields invalid; missing={sorted(missing)}, unknown={sorted(unknown)}"
        )


def _source_ids(
    value: Any, available_sources: set[str], label: str
) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} requires non-empty source_ids")
    normalized = []
    for source_id in value:
        source_id = str(source_id).strip()
        if source_id not in available_sources:
            raise ValueError(
                f"{label} references unknown source_id: {source_id!r}"
            )
        if source_id not in normalized:
            normalized.append(source_id)
    return normalized


def validate_semantic_path(
    payload: Any, graph_input: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("semantic path must be an object")
    _exact_keys(
        payload,
        required={"declarative_statement", "nodes", "edges"},
        label="semantic path",
    )
    declarative_statement = str(payload["declarative_statement"]).strip()
    if not declarative_statement:
        raise ValueError("semantic path requires a declarative_statement")
    source_catalog = {
        source["source_id"]: source for source in graph_input["sources"]
    }
    available_sources = set(source_catalog)

    nodes = payload["nodes"]
    edges = payload["edges"]
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("semantic path requires at least one node")
    if not isinstance(edges, list) or not edges:
        raise ValueError("semantic path requires at least one edge")

    node_ids = set()
    normalized_nodes = []
    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError("semantic path node must be an object")
        _exact_keys(
            node,
            required={"id", "name", "type", "context", "source_ids"},
            label="semantic path node",
        )
        node_id = str(node["id"]).strip()
        name = str(node["name"]).strip()
        node_type = str(node["type"]).strip()
        context = str(node["context"]).strip()
        source_ids = _source_ids(
            node["source_ids"], available_sources, "semantic path node"
        )
        if not node_id or node_id in node_ids or not name or not node_type:
            raise ValueError(
                "semantic path node has empty or duplicate identity"
            )
        cited_source = "\n".join(
            part
            for source_id in source_ids
            for part in (
                str(source_catalog[source_id].get("title") or ""),
                str(source_catalog[source_id]["text"]),
            )
        )
        if name.casefold() not in cited_source.casefold():
            raise ValueError(
                f"semantic node is absent from its cited source: {name!r}"
            )
        node_ids.add(node_id)
        normalized_nodes.append(
            {
                "id": node_id,
                "name": name,
                "type": node_type,
                "context": context,
                "source_ids": source_ids,
            }
        )

    node_names: dict[str, list[str]] = {}
    for node in normalized_nodes:
        node_names.setdefault(node["name"].casefold(), []).append(node["id"])

    def resolve_node_reference(value: Any) -> str:
        reference = str(value).strip()
        if reference in node_ids:
            return reference
        matching_ids = node_names.get(reference.casefold(), [])
        if len(matching_ids) == 1:
            return matching_ids[0]
        raise ValueError(
            f"semantic path edge references unknown node: {reference!r}"
        )

    normalized_edges = []
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("semantic path edge must be an object")
        _exact_keys(
            edge,
            required={"head", "relation", "tail", "source_ids"},
            label="semantic path edge",
        )
        head = resolve_node_reference(edge["head"])
        tail = resolve_node_reference(edge["tail"])
        relation = str(edge["relation"]).strip()
        if not relation:
            raise ValueError("semantic path edge has an empty relation")
        source_ids = _source_ids(
            edge["source_ids"], available_sources, "semantic path edge"
        )
        normalized_edges.append(
            {
                "head": head,
                "relation": relation,
                "tail": tail,
                "source_ids": source_ids,
            }
        )
    neighbors = {node_id: set() for node_id in node_ids}
    for edge in normalized_edges:
        neighbors[edge["head"]].add(edge["tail"])
        neighbors[edge["tail"]].add(edge["head"])
    visited = set()
    frontier = [next(iter(node_ids))]
    while frontier:
        current = frontier.pop()
        if current in visited:
            continue
        visited.add(current)
        frontier.extend(neighbors[current] - visited)
    if visited != node_ids:
        raise ValueError("semantic path contains disconnected nodes")

    used_source_ids = {
        source_id
        for item in [*normalized_nodes, *normalized_edges]
        for source_id in item["source_ids"]
    }
    missing_facts = {
        source_id
        for source_id, source in source_catalog.items()
        if source["source_type"] == "supporting_fact"
        and source_id not in used_source_ids
    }
    if missing_facts:
        raise ValueError(
            f"semantic path does not account for supporting facts: {sorted(missing_facts)}"
        )
    return {
        "declarative_statement": declarative_statement,
        "nodes": normalized_nodes,
        "edges": normalized_edges,
    }


def validate_target(
    payload: Any,
    semantic_path: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("rewrite target must be an object")
    if payload.get("decision") == "stop":
        _exact_keys(
            payload, required={"decision", "reason"}, label="stop decision"
        )
        return {"decision": "stop", "reason": str(payload["reason"]).strip()}
    _exact_keys(
        payload,
        required={
            "decision",
            "target_id",
            "target",
            "rewrite_type",
            "search_query",
        },
        label="rewrite target",
    )
    if payload["decision"] != "rewrite":
        raise ValueError("target decision must be rewrite or stop")
    if payload["rewrite_type"] not in REWRITE_TYPES:
        raise ValueError(
            f"unsupported rewrite_type: {payload['rewrite_type']!r}"
        )
    target = str(payload["target"]).strip()
    if not target:
        raise ValueError("rewrite target must be non-empty")

    valid_targets = {
        (node["id"], node["name"].casefold())
        for node in semantic_path["nodes"]
    }
    if (str(payload["target_id"]), target.casefold()) not in valid_targets:
        raise ValueError("rewrite target is not present in the semantic path")
    query = str(payload["search_query"]).strip()
    if not query:
        raise ValueError("rewrite target requires a search query")
    return {
        key: str(value).strip() if isinstance(value, str) else value
        for key, value in payload.items()
    }


def validate_rewrite(
    payload: Any,
    hidden_target: str,
    visual_evidence_ids: set[str],
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("rewrite must be an object")
    if (
        payload.get("rewritten_question") is None
        or payload.get("answer") is None
    ):
        _exact_keys(
            payload,
            required={"rewritten_question", "answer", "reason"},
            label="failed rewrite",
        )
        if (
            payload["rewritten_question"] is not None
            or payload["answer"] is not None
        ):
            raise ValueError(
                "failed rewrite requires both question and answer to be null"
            )
        reason = str(payload["reason"]).strip()
        if not reason:
            raise ValueError("failed rewrite requires a reason")
        return {
            "rewritten_question": None,
            "answer": None,
            "reason": reason,
        }
    _exact_keys(
        payload,
        required={
            "rewritten_question",
            "answer",
            "user_image_ids",
            "other_image_ids",
        },
        label="rewrite",
    )
    question = str(payload["rewritten_question"]).strip()
    if not question:
        raise ValueError("rewritten question is empty")
    answer = str(payload["answer"]).strip()
    if not answer:
        raise ValueError("rewrite answer is empty")
    if answer.casefold() == hidden_target.casefold():
        raise ValueError("rewrite answer cannot be the hidden target")
    if hidden_target.casefold() in question.casefold():
        raise ValueError("rewritten question still reveals the hidden target")
    if answer.casefold() in question.casefold():
        raise ValueError("rewritten question reveals the selected new answer")
    image_role_ids = {}
    for field in ("user_image_ids", "other_image_ids"):
        values = payload[field]
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ValueError(
                f"{field} must be a list of non-empty evidence IDs"
            )
        normalized = [value.strip() for value in values]
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"{field} contains duplicate evidence IDs")
        image_role_ids[field] = normalized
    user_image_ids = set(image_role_ids["user_image_ids"])
    other_image_ids = set(image_role_ids["other_image_ids"])
    if user_image_ids & other_image_ids:
        raise ValueError(
            "an image cannot be both a user image and other image"
        )
    assigned_ids = user_image_ids | other_image_ids
    if assigned_ids != visual_evidence_ids:
        raise ValueError(
            "rewrite image roles do not exactly cover visual evidence IDs; "
            f"missing={sorted(visual_evidence_ids - assigned_ids)}, "
            f"unknown={sorted(assigned_ids - visual_evidence_ids)}"
        )
    return {
        "rewritten_question": question,
        "answer": answer,
        **image_role_ids,
    }
