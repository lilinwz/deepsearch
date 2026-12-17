"""Multimodal query-generation pipeline."""

__all__ = ["QueryGenerationPipeline"]


def __getattr__(name):
    if name == "QueryGenerationPipeline":
        from data.pipeline import QueryGenerationPipeline

        return QueryGenerationPipeline
    raise AttributeError(name)
