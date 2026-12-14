"""jev_chunk_retrieve: keep the chunks of a long text field that Jev scores highest for named targets.

Chunking, the Jev request, scoring and selection are in docetl/retrieval/jev_chunks.py ("Jev on 500-token chunks,
neighbours as context", the best Jev variant on the Sustainability emissions sweep). Every chunk of every document is
scored once; a chunk's score is its best score over the targets.

Which chunks are kept, set by exactly one of:
  share      the best chunks, as many as `share` of the document holds (at least one); ties go to the chunk whose
             neighbour scores higher, then to document order. A document the share covers entirely passes through
             with no Jev calls.
  threshold  every chunk scoring >= threshold. The kept size varies by document; a document with no chunk at the
             threshold yields an empty field.
max_chars optionally caps either: the best chunks that fit (with their separators) are kept.
Kept chunks are written in document order, joined by `separator`, to output_key.

Cost reported to DocETL = Jev input tokens x price. A failed Jev request fails the operation.
"""
import math
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field, field_validator, model_validator

from docetl.operations.base import BaseOperation
from docetl.operations.utils import RichLoopBar
from docetl.retrieval import jev_chunks as jc
from docetl.retrieval.jev_backend import JevRetrievalBackend


class ChunkTarget(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)


class JevChunkRetrieveOperation(BaseOperation):
    class schema(BaseOperation.schema):
        type: str = "jev_chunk_retrieve"
        text_key: str
        output_key: str | None = None  # default: "<text_key>_jev"
        targets: list[ChunkTarget]
        share: float | None = Field(None, gt=0, le=1, description="Share of each document to keep, e.g. 0.05")
        threshold: float | None = Field(None, ge=0, le=1, description="Keep every chunk Jev scores at or above this")
        max_chars: int | None = Field(None, gt=0, description="Optional cap on kept characters per document")
        chunk_tokens: int = Field(jc.CHUNK_TOKENS, ge=50, description="Chunk size in tokens")
        max_request_bytes: int = Field(jc.MAX_REQUEST_BYTES, ge=2000)
        max_concurrency: int = Field(8, ge=1, description="Concurrent Jev requests across documents")
        jev_model: str = jc.MODEL
        input_price_per_million: float = 0.042
        separator: str = "\n[...]\n"
        diagnostics_key: str | None = None  # default: "_<name>_retrieval"

        @field_validator("targets")
        @classmethod
        def check_targets(cls, targets):
            if not 1 <= len(targets) <= jc.MAX_QUESTIONS:
                raise ValueError(f"jev_chunk_retrieve needs 1-{jc.MAX_QUESTIONS} targets")
            if len({t.name for t in targets}) != len(targets):
                raise ValueError("jev_chunk_retrieve target names must be unique")
            return targets

        @model_validator(mode="after")
        def share_or_threshold(self):
            if (self.share is None) == (self.threshold is None):
                raise ValueError("jev_chunk_retrieve needs exactly one of share or threshold")
            return self

    def _retrieve(self, text, targets, backend):
        """Return (kept intervals, diagnostics) for one document."""
        cfg = self.config
        size = jc.chunk_chars(jc.chars_per_token(text), cfg.get("chunk_tokens", jc.CHUNK_TOKENS)) if text else 1
        bounds = jc.chunk_bounds(text, size)
        share, threshold = cfg.get("share"), cfg.get("threshold")
        k = max(1, round(share * len(text) / size)) if share is not None else None
        if cfg.get("max_chars"):   # chunks plus the separators between them stay within max_chars
            cap = max(1, cfg["max_chars"] // (size + len(cfg.get("separator", "\n[...]\n"))))
            k = cap if k is None else min(k, cap)
        if threshold is None and k >= len(bounds):
            return [(0, len(text))], {"passthrough": True, "source_chars": len(text), "chunks": len(bounds)}
        scored = jc.score(text, bounds, targets, backend, cfg.get("jev_model", jc.MODEL),
                          cfg.get("max_request_bytes", jc.MAX_REQUEST_BYTES))
        scores = scored["scores"]
        keep = jc.select(scores, k, threshold)
        return [bounds[i] for i in keep], {
            "passthrough": False, "source_chars": len(text), "chunks": len(bounds), "kept_chunks": len(keep),
            "requests": len(scored["calls"]), "best_score": max(scores),
            "kept_min_score": min((scores[i] for i in keep), default=None)}

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        cfg = self.config
        text_key = cfg["text_key"]
        output_key = cfg.get("output_key") or f"{text_key}_jev"
        diagnostics_key = cfg.get("diagnostics_key") or f"_{cfg['name']}_retrieval"
        targets = [{"name": t["name"], "description": t["description"]} for t in cfg["targets"]]
        backend = JevRetrievalBackend(
            input_price_per_million=cfg.get("input_price_per_million", 0.042),
            bypass_cache=cfg.get("bypass_cache", False) or self.runner.config.get("bypass_cache", False),
            max_concurrency=cfg.get("max_concurrency", 8))
        separator = cfg.get("separator", "\n[...]\n")

        def one(doc):
            text = doc.get(text_key) or ""
            if not isinstance(text, str):
                raise TypeError(f"jev_chunk_retrieve: {text_key!r} must be a string")
            intervals, diagnostics = self._retrieve(text, targets, backend)
            merged = jc.merge(intervals)
            diagnostics["kept_chars"] = sum(e - s for s, e in merged)
            return {**doc, output_key: separator.join(text[s:e] for s, e in merged), diagnostics_key: diagnostics}

        results = [None] * len(input_data)
        with ThreadPoolExecutor(max_workers=min(len(input_data), 8) or 1) as executor:
            futures = [executor.submit(one, doc) for doc in input_data]
            for i in RichLoopBar(range(len(futures)), desc=f"Processing {cfg['name']} (jev_chunk_retrieve)",
                                 console=self.console):
                results[i] = futures[i].result()
        if not math.isfinite(backend.cost):
            raise RuntimeError("jev_chunk_retrieve cost is not finite")
        keep = f"share {cfg['share']:g}" if cfg.get("share") is not None else f"threshold {cfg['threshold']:g}"
        self.console.log(f"jev_chunk_retrieve {cfg['name']}: {len(targets)} target(s), {keep}, "
                         f"{backend.calls} Jev calls, {backend.cache_hits} cached, "
                         f"{backend.input_tokens} input tokens, ${backend.cost:.4f}")
        return results, backend.cost
