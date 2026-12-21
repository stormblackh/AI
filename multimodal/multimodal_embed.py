"""
P11-T5: Multimodal Embeddings - ColPali/ColQwen late-interaction embeddings.

Provides joint image+text embeddings for document retrieval:
- ColPali (PDF pages -> patch embeddings)
- ColQwen (documents -> patch embeddings)
- Jina-CLIP v2 (image-text alignment)
- SigLIP (scalable image-text embeddings)
- MaxSim scoring for late interaction retrieval
- FAISS/HNSWlib index integration
"""

from __future__ import annotations

import logging
import os
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class EmbeddingModel(Enum):
    """Supported embedding models."""
    COLPALI = "colpali"
    COLPALI_V1_2 = "colpali-v1.2"
    COLPALI_V1_3 = "colpali-v1.3"
    COLQWEN = "colqwen"
    COLQWEN2 = "colqwen2"
    JINA_CLIP_V2 = "jina-clip-v2"
    SIGLIP = "siglip"
    SIGLIP2 = "siglip2"
    SIGLIP_SO400M = "siglip-so400m"


@dataclass
class EmbeddingConfig:
    """Configuration for embedding model."""
    model: EmbeddingModel = EmbeddingModel.COLPALI
    device: str = "auto"  # auto, cuda, cpu, mps
    batch_size: int = 4
    max_length: int = 512
    normalize: bool = True
    torch_dtype: str = "float16"  # float16, bfloat16, float32
    trust_remote_code: bool = True


@dataclass
class DocumentEmbedding:
    """Embedding result for a document/page."""
    page_embeddings: np.ndarray  # Shape: (num_patches, embed_dim) for late interaction
    page_indices: list[int]      # Page index for each embedding group
    metadata: dict[str, Any] = field(default_factory=dict)
    model_name: str = ""

    @property
    def embed_dim(self) -> int:
        return self.page_embeddings.shape[-1]

    @property
    def num_patches(self) -> int:
        return self.page_embeddings.shape[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_embeddings": self.page_embeddings.tolist(),
            "page_indices": self.page_indices,
            "metadata": self.metadata,
            "model_name": self.model_name,
            "embed_dim": self.embed_dim,
            "num_patches": self.num_patches
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentEmbedding:
        return cls(
            page_embeddings=np.array(data["page_embeddings"]),
            page_indices=data["page_indices"],
            metadata=data.get("metadata", {}),
            model_name=data.get("model_name", "")
        )


@dataclass
class QueryEmbedding:
    """Embedding result for a query."""
    embedding: np.ndarray  # Shape: (embed_dim,) or (num_query_tokens, embed_dim)
    metadata: dict[str, Any] = field(default_factory=dict)
    model_name: str = ""

    @property
    def embed_dim(self) -> int:
        return self.embedding.shape[-1]

    @property
    def is_multi_vector(self) -> bool:
        return self.embedding.ndim == 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "embedding": self.embedding.tolist(),
            "metadata": self.metadata,
            "model_name": self.model_name,
            "embed_dim": self.embed_dim,
            "is_multi_vector": self.is_multi_vector
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QueryEmbedding:
        return cls(
            embedding=np.array(data["embedding"]),
            metadata=data.get("metadata", {}),
            model_name=data.get("model_name", "")
        )


class EmbeddingBackend(ABC):
    """Abstract base class for embedding backends."""

    @abstractmethod
    def embed_document(self, pdf_path: str | Path) -> DocumentEmbedding:
        """Embed a PDF document (page-level patch embeddings)."""
        pass

    @abstractmethod
    def embed_images(self, images: list[Image.Image | str | Path]) -> DocumentEmbedding:
        """Embed a list of images."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> QueryEmbedding:
        """Embed a text query."""
        pass

    @abstractmethod
    def embed_queries(self, queries: list[str]) -> list[QueryEmbedding]:
        """Embed multiple text queries."""
        pass

    @property
    @abstractmethod
    def embed_dim(self) -> int:
        """Return embedding dimension."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return model identifier."""
        pass


class ColPaliBackend(EmbeddingBackend):
    """ColPali backend for late-interaction document embeddings."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._model = None
        self._processor = None
        self._device = self._resolve_device()
        self._init_model()

    def _resolve_device(self) -> torch.device:
        if self.config.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.config.device)

    def _init_model(self):
        try:
            from colpali_engine.models import ColPali, ColPaliProcessor
            from colpali_engine.utils.torch_utils import get_torch_device

            model_name_map = {
                EmbeddingModel.COLPALI: "vidore/colpali-v1.2",
                EmbeddingModel.COLPALI_V1_2: "vidore/colpali-v1.2",
                EmbeddingModel.COLPALI_V1_3: "vidore/colpali-v1.3",
            }

            model_id = model_name_map.get(self.config.model, "vidore/colpali-v1.2")

            dtype = getattr(torch, self.config.torch_dtype)
            self._model = ColPali.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map=self._device,
                trust_remote_code=self.config.trust_remote_code
            ).eval()

            self._processor = ColPaliProcessor.from_pretrained(model_id)
            logger.info("ColPali model loaded: %s on %s", model_id, self._device)

        except ImportError as e:
            logger.warning("colpali-engine not available: %s", e)
            raise RuntimeError("Install colpali-engine: pip install colpali-engine")

    def embed_document(self, pdf_path: str | Path) -> DocumentEmbedding:
        from pdf2image import convert_from_path

        images = convert_from_path(str(pdf_path), dpi=144)
        return self.embed_images(images)

    def embed_images(self, images: list[Image.Image | str | Path]) -> DocumentEmbedding:
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img.convert("RGB") if img.mode != "RGB" else img)

        all_embeddings = []
        page_indices = []

        for page_idx in range(0, len(pil_images), self.config.batch_size):
            batch = pil_images[page_idx:page_idx + self.config.batch_size]
            batch_indices = list(range(page_idx, page_idx + len(batch)))

            with torch.no_grad():
                batch_inputs = self._processor.process_images(batch).to(self._device)
                embeddings = self._model(**batch_inputs)

            # embeddings shape: (batch_size, num_patches, embed_dim)
            embeddings = embeddings.cpu().float().numpy()

            for i, emb in enumerate(embeddings):
                all_embeddings.append(emb)
                page_indices.append(batch_indices[i])

        page_embeddings = np.stack(all_embeddings)  # (num_pages, num_patches, embed_dim)

        return DocumentEmbedding(
            page_embeddings=page_embeddings,
            page_indices=page_indices,
            metadata={"num_pages": len(pil_images)},
            model_name=self.model_name
        )

    def embed_query(self, query: str) -> QueryEmbedding:
        with torch.no_grad():
            inputs = self._processor.process_queries([query]).to(self._device)
            embeddings = self._model(**inputs)

        emb = embeddings.cpu().float().numpy()[0]  # (num_query_tokens, embed_dim)

        if self.config.normalize:
            emb = emb / (np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-8)

        return QueryEmbedding(
            embedding=emb,
            metadata={"query": query},
            model_name=self.model_name
        )

    def embed_queries(self, queries: list[str]) -> list[QueryEmbedding]:
        results = []
        for i in range(0, len(queries), self.config.batch_size):
            batch = queries[i:i + self.config.batch_size]
            with torch.no_grad():
                inputs = self._processor.process_queries(batch).to(self._device)
                embeddings = self._model(**inputs)

            embs = embeddings.cpu().float().numpy()
            if self.config.normalize:
                embs = embs / (np.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8)

            for j, emb in enumerate(embs):
                results.append(QueryEmbedding(
                    embedding=emb,
                    metadata={"query": batch[j]},
                    model_name=self.model_name
                ))
        return results

    @property
    def embed_dim(self) -> int:
        return 128  # ColPali default

    @property
    def model_name(self) -> str:
        model_map = {
            EmbeddingModel.COLPALI: "colpali-v1.2",
            EmbeddingModel.COLPALI_V1_2: "colpali-v1.2",
            EmbeddingModel.COLPALI_V1_3: "colpali-v1.3",
        }
        return model_map.get(self.config.model, "colpali")


class ColQwenBackend(EmbeddingBackend):
    """ColQwen backend for document embeddings."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._model = None
        self._processor = None
        self._device = self._resolve_device()
        self._init_model()

    def _resolve_device(self) -> torch.device:
        if self.config.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.config.device)

    def _init_model(self):
        try:
            from colpali_engine.models import ColQwen2, ColQwen2Processor

            model_name_map = {
                EmbeddingModel.COLQWEN: "vidore/colqwen2-v1.0",
                EmbeddingModel.COLQWEN2: "vidore/colqwen2-v1.0",
            }

            model_id = model_name_map.get(self.config.model, "vidore/colqwen2-v1.0")

            dtype = getattr(torch, self.config.torch_dtype)
            self._model = ColQwen2.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map=self._device,
                trust_remote_code=self.config.trust_remote_code
            ).eval()

            self._processor = ColQwen2Processor.from_pretrained(model_id)
            logger.info("ColQwen model loaded: %s on %s", model_id, self._device)

        except ImportError as e:
            logger.warning("colpali-engine not available: %s", e)
            raise RuntimeError("Install colpali-engine: pip install colpali-engine")

    def embed_document(self, pdf_path: str | Path) -> DocumentEmbedding:
        from pdf2image import convert_from_path
        images = convert_from_path(str(pdf_path), dpi=144)
        return self.embed_images(images)

    def embed_images(self, images: list[Image.Image | str | Path]) -> DocumentEmbedding:
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img.convert("RGB") if img.mode != "RGB" else img)

        all_embeddings = []
        page_indices = []

        for page_idx in range(0, len(pil_images), self.config.batch_size):
            batch = pil_images[page_idx:page_idx + self.config.batch_size]
            batch_indices = list(range(page_idx, page_idx + len(batch)))

            with torch.no_grad():
                batch_inputs = self._processor.process_images(batch).to(self._device)
                embeddings = self._model(**batch_inputs)

            embeddings = embeddings.cpu().float().numpy()

            for i, emb in enumerate(embeddings):
                all_embeddings.append(emb)
                page_indices.append(batch_indices[i])

        page_embeddings = np.stack(all_embeddings)

        return DocumentEmbedding(
            page_embeddings=page_embeddings,
            page_indices=page_indices,
            metadata={"num_pages": len(pil_images)},
            model_name=self.model_name
        )

    def embed_query(self, query: str) -> QueryEmbedding:
        with torch.no_grad():
            inputs = self._processor.process_queries([query]).to(self._device)
            embeddings = self._model(**inputs)

        emb = embeddings.cpu().float().numpy()[0]

        if self.config.normalize:
            emb = emb / (np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-8)

        return QueryEmbedding(
            embedding=emb,
            metadata={"query": query},
            model_name=self.model_name
        )

    def embed_queries(self, queries: list[str]) -> list[QueryEmbedding]:
        results = []
        for i in range(0, len(queries), self.config.batch_size):
            batch = queries[i:i + self.config.batch_size]
            with torch.no_grad():
                inputs = self._processor.process_queries(batch).to(self._device)
                embeddings = self._model(**inputs)

            embs = embeddings.cpu().float().numpy()
            if self.config.normalize:
                embs = embs / (np.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8)

            for j, emb in enumerate(embs):
                results.append(QueryEmbedding(
                    embedding=emb,
                    metadata={"query": batch[j]},
                    model_name=self.model_name
                ))
        return results

    @property
    def embed_dim(self) -> int:
        return 128

    @property
    def model_name(self) -> str:
        return "colqwen2-v1.0"


class JinaCLIPBackend(EmbeddingBackend):
    """Jina-CLIP v2 backend for image-text embeddings."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._model = None
        self._device = self._resolve_device()
        self._init_model()

    def _resolve_device(self) -> torch.device:
        if self.config.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.config.device)

    def _init_model(self):
        try:
            from transformers import AutoModel, AutoTokenizer, AutoImageProcessor

            model_id = "jinaai/jina-clip-v2"

            self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self._image_processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)
            self._model = AutoModel.from_pretrained(
                model_id,
                torch_dtype=getattr(torch, self.config.torch_dtype),
                trust_remote_code=True
            ).to(self._device).eval()

            logger.info("Jina-CLIP v2 loaded on %s", self._device)

        except ImportError as e:
            logger.warning("transformers not available: %s", e)
            raise RuntimeError("Install transformers: pip install transformers")

    def embed_document(self, pdf_path: str | Path) -> DocumentEmbedding:
        from pdf2image import convert_from_path
        images = convert_from_path(str(pdf_path), dpi=144)
        return self.embed_images(images)

    def embed_images(self, images: list[Image.Image | str | Path]) -> DocumentEmbedding:
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img.convert("RGB") if img.mode != "RGB" else img)

        all_embeddings = []
        page_indices = []

        for page_idx in range(0, len(pil_images), self.config.batch_size):
            batch = pil_images[page_idx:page_idx + self.config.batch_size]
            batch_indices = list(range(page_idx, page_idx + len(batch)))

            inputs = self._image_processor(images=batch, return_tensors="pt").to(self._device)

            with torch.no_grad():
                embeddings = self._model.get_image_features(**inputs)

            embs = embeddings.cpu().float().numpy()  # (batch_size, embed_dim)

            if self.config.normalize:
                embs = embs / (np.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8)

            for i, emb in enumerate(embs):
                # Jina-CLIP produces single vector per image, expand for late-interaction compat
                all_embeddings.append(emb[None, :])  # Add patch dimension
                page_indices.append(batch_indices[i])

        page_embeddings = np.concatenate(all_embeddings, axis=0)  # (num_pages, 1, embed_dim)

        return DocumentEmbedding(
            page_embeddings=page_embeddings,
            page_indices=page_indices,
            metadata={"num_pages": len(pil_images), "model_type": "single_vector"},
            model_name=self.model_name
        )

    def embed_query(self, query: str) -> QueryEmbedding:
        inputs = self._tokenizer([query], return_tensors="pt", padding=True, truncation=True, max_length=self.config.max_length).to(self._device)

        with torch.no_grad():
            embeddings = self._model.get_text_features(**inputs)

        emb = embeddings.cpu().float().numpy()[0]  # (embed_dim,)

        if self.config.normalize:
            emb = emb / (np.linalg.norm(emb) + 1e-8)

        return QueryEmbedding(
            embedding=emb[None, :],  # Add token dimension for MaxSim compat
            metadata={"query": query},
            model_name=self.model_name
        )

    def embed_queries(self, queries: list[str]) -> list[QueryEmbedding]:
        inputs = self._tokenizer(queries, return_tensors="pt", padding=True, truncation=True, max_length=self.config.max_length).to(self._device)

        with torch.no_grad():
            embeddings = self._model.get_text_features(**inputs)

        embs = embeddings.cpu().float().numpy()

        if self.config.normalize:
            embs = embs / (np.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8)

        return [QueryEmbedding(
            embedding=emb[None, :],
            metadata={"query": q},
            model_name=self.model_name
        ) for emb, q in zip(embs, queries)]

    @property
    def embed_dim(self) -> int:
        return 1024  # Jina-CLIP v2

    @property
    def model_name(self) -> str:
        return "jina-clip-v2"


class SigLIPBackend(EmbeddingBackend):
    """SigLIP backend for scalable image-text embeddings."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._model = None
        self._processor = None
        self._device = self._resolve_device()
        self._init_model()

    def _resolve_device(self) -> torch.device:
        if self.config.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.config.device)

    def _init_model(self):
        try:
            from transformers import SiglipModel, SiglipProcessor

            model_map = {
                EmbeddingModel.SIGLIP: "google/siglip-base-patch16-224",
                EmbeddingModel.SIGLIP2: "google/siglip2-base-patch16-224",
                EmbeddingModel.SIGLIP_SO400M: "google/siglip-so400m-patch14-384",
            }

            model_id = model_map.get(self.config.model, "google/siglip-base-patch16-224")

            self._processor = SiglipProcessor.from_pretrained(model_id)
            self._model = SiglipModel.from_pretrained(
                model_id,
                torch_dtype=getattr(torch, self.config.torch_dtype)
            ).to(self._device).eval()

            logger.info("SigLIP model loaded: %s on %s", model_id, self._device)

        except ImportError as e:
            logger.warning("transformers not available: %s", e)
            raise RuntimeError("Install transformers: pip install transformers")

    def embed_document(self, pdf_path: str | Path) -> DocumentEmbedding:
        from pdf2image import convert_from_path
        images = convert_from_path(str(pdf_path), dpi=144)
        return self.embed_images(images)

    def embed_images(self, images: list[Image.Image | str | Path]) -> DocumentEmbedding:
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img.convert("RGB") if img.mode != "RGB" else img)

        all_embeddings = []
        page_indices = []

        for page_idx in range(0, len(pil_images), self.config.batch_size):
            batch = pil_images[page_idx:page_idx + self.config.batch_size]
            batch_indices = list(range(page_idx, page_idx + len(batch)))

            inputs = self._processor(images=batch, return_tensors="pt").to(self._device)

            with torch.no_grad():
                outputs = self._model.get_image_features(**inputs)

            embs = outputs.cpu().float().numpy()

            if self.config.normalize:
                embs = embs / (np.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8)

            for i, emb in enumerate(embs):
                all_embeddings.append(emb[None, :])
                page_indices.append(batch_indices[i])

        page_embeddings = np.concatenate(all_embeddings, axis=0)

        return DocumentEmbedding(
            page_embeddings=page_embeddings,
            page_indices=page_indices,
            metadata={"num_pages": len(pil_images), "model_type": "single_vector"},
            model_name=self.model_name
        )

    def embed_query(self, query: str) -> QueryEmbedding:
        inputs = self._processor(text=[query], return_tensors="pt", padding=True, truncation=True).to(self._device)

        with torch.no_grad():
            outputs = self._model.get_text_features(**inputs)

        emb = outputs.cpu().float().numpy()[0]

        if self.config.normalize:
            emb = emb / (np.linalg.norm(emb) + 1e-8)

        return QueryEmbedding(
            embedding=emb[None, :],
            metadata={"query": query},
            model_name=self.model_name
        )

    def embed_queries(self, queries: list[str]) -> list[QueryEmbedding]:
        inputs = self._processor(text=queries, return_tensors="pt", padding=True, truncation=True).to(self._device)

        with torch.no_grad():
            outputs = self._model.get_text_features(**inputs)

        embs = outputs.cpu().float().numpy()

        if self.config.normalize:
            embs = embs / (np.linalg.norm(embs, axis=-1, keepdims=True) + 1e-8)

        return [QueryEmbedding(
            embedding=emb[None, :],
            metadata={"query": q},
            model_name=self.model_name
        ) for emb, q in zip(embs, queries)]

    @property
    def embed_dim(self) -> int:
        return 768  # SigLIP base

    @property
    def model_name(self) -> str:
        model_map = {
            EmbeddingModel.SIGLIP: "siglip-base-patch16-224",
            EmbeddingModel.SIGLIP2: "siglip2-base-patch16-224",
            EmbeddingModel.SIGLIP_SO400M: "siglip-so400m-patch14-384",
        }
        return model_map.get(self.config.model, "siglip")


class MaxSimScorer:
    """
    MaxSim scoring for late-interaction retrieval.

    Computes max similarity between query tokens and document patches:
    score(q, d) = sum_i max_j sim(q_i, d_j)
    """

    @staticmethod
    def score(query_emb: QueryEmbedding, doc_emb: DocumentEmbedding) -> float:
        """
        Compute MaxSim score between query and document.

        Args:
            query_emb: Query embedding (num_query_tokens, embed_dim) or (embed_dim,)
            doc_emb: Document embedding (num_pages, num_patches, embed_dim)

        Returns:
            MaxSim score
        """
        q = query_emb.embedding  # (Q, D) or (D,)
        d = doc_emb.page_embeddings  # (P, K, D)

        if q.ndim == 1:
            q = q[None, :]  # (1, D)

        # Normalize if not already
        q_norm = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8)
        d_norm = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-8)

        # Compute similarities: (Q, P, K)
        sims = np.einsum('qd,pkd->qpk', q_norm, d_norm)

        # Max over patches for each query token: (Q, P)
        max_sims = np.max(sims, axis=-1)

        # Sum over query tokens: (P,)
        scores_per_page = np.sum(max_sims, axis=0)

        # Return max over pages (or mean)
        return float(np.max(scores_per_page))

    @staticmethod
    def score_batch(query_emb: QueryEmbedding, doc_embs: list[DocumentEmbedding]) -> np.ndarray:
        """Score query against multiple documents."""
        return np.array([MaxSimScorer.score(query_emb, doc) for doc in doc_embs])

    @staticmethod
    def score_all_pairs(query_embs: list[QueryEmbedding], doc_embs: list[DocumentEmbedding]) -> np.ndarray:
        """Score all query-document pairs. Returns (num_queries, num_docs)."""
        scores = np.zeros((len(query_embs), len(doc_embs)))
        for i, q in enumerate(query_embs):
            for j, d in enumerate(doc_embs):
                scores[i, j] = MaxSimScorer.score(q, d)
        return scores


class VectorIndex(ABC):
    """Abstract base class for vector indexes."""

    @abstractmethod
    def add(self, embeddings: np.ndarray, ids: list[str | int] | None = None):
        """Add embeddings to index."""
        pass

    @abstractmethod
    def search(self, query: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Search for nearest neighbors. Returns (distances, indices)."""
        pass

    @abstractmethod
    def save(self, path: str | Path):
        """Save index to disk."""
        pass

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> VectorIndex:
        """Load index from disk."""
        pass


class FAISSIndex(VectorIndex):
    """FAISS index for fast similarity search."""

    def __init__(self, dim: int, index_type: str = "HNSW", metric: str = "ip"):
        """
        Initialize FAISS index.

        Args:
            dim: Embedding dimension
            index_type: "flat", "ivf", "hnsw"
            metric: "ip" (inner product) or "l2"
        """
        try:
            import faiss
        except ImportError:
            raise RuntimeError("FAISS not installed: pip install faiss-cpu or faiss-gpu")

        self.dim = dim
        self.faiss = faiss
        self.index_type = index_type
        self.metric = metric

        if metric == "ip":
            self.metric_type = faiss.METRIC_INNER_PRODUCT
        else:
            self.metric_type = faiss.METRIC_L2

        self._index = self._create_index()
        self._id_map = []  # Map internal index to user IDs

    def _create_index(self):
        if self.index_type == "flat":
            return self.faiss.IndexFlatIP(self.dim) if self.metric == "ip" else self.faiss.IndexFlatL2(self.dim)
        elif self.index_type == "ivf":
            nlist = 100
            quantizer = self.faiss.IndexFlatIP(self.dim) if self.metric == "ip" else self.faiss.IndexFlatL2(self.dim)
            index = self.faiss.IndexIVFFlat(quantizer, self.dim, nlist, self.metric_type)
            return index
        elif self.index_type == "hnsw":
            index = self.faiss.IndexHNSWFlat(self.dim, 32)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 128
            return index
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

    def add(self, embeddings: np.ndarray, ids: list[str | int] | None = None):
        if embeddings.ndim == 1:
            embeddings = embeddings[None, :]

        # For multi-vector (late interaction), we need to flatten or use a different approach
        # Here we store mean pooling for single-vector search
        if embeddings.ndim == 3:  # (num_docs, num_patches, dim)
            embeddings = embeddings.mean(axis=1)  # Mean pool patches

        embeddings = embeddings.astype(np.float32)

        if self.index_type == "ivf" and not self._index.is_trained:
            self._index.train(embeddings)

        self._index.add(embeddings)

        if ids is None:
            ids = list(range(len(self._id_map), len(self._id_map) + len(embeddings)))
        self._id_map.extend(ids)

    def search(self, query: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        if query.ndim == 1:
            query = query[None, :]

        # For multi-vector query, mean pool
        if query.ndim == 2 and query.shape[0] > 1:
            query = query.mean(axis=0, keepdims=True)

        query = query.astype(np.float32)
        distances, indices = self._index.search(query, k)

        # Map back to user IDs
        mapped_indices = np.array([[self._id_map[idx] if idx >= 0 else -1 for idx in row] for row in indices])

        return distances, mapped_indices

    def save(self, path: str | Path):
        self.faiss.write_index(self._index, str(path))
        # Save ID map separately
        id_map_path = Path(path).with_suffix('.idmap.pkl')
        with open(id_map_path, 'wb') as f:
            pickle.dump(self._id_map, f)

    @classmethod
    def load(cls, path: str | Path) -> FAISSIndex:
        import faiss
        index = faiss.read_index(str(path))
        id_map_path = Path(path).with_suffix('.idmap.pkl')
        with open(id_map_path, 'rb') as f:
            id_map = pickle.load(f)

        # Create instance with loaded index
        obj = cls.__new__(cls)
        obj.faiss = faiss
        obj._index = index
        obj._id_map = id_map
        obj.dim = index.d
        return obj


class HNSWLibIndex(VectorIndex):
    """HNSWlib index for fast approximate nearest neighbor search."""

    def __init__(self, dim: int, max_elements: int = 100000, ef_construction: int = 200, M: int = 16, metric: str = "cosine"):
        """
        Initialize HNSWlib index.

        Args:
            dim: Embedding dimension
            max_elements: Maximum number of elements
            ef_construction: Construction ef parameter
            M: M parameter (connectivity)
            metric: "cosine", "l2", "ip"
        """
        try:
            import hnswlib
        except ImportError:
            raise RuntimeError("hnswlib not installed: pip install hnswlib")

        self.dim = dim
        self.max_elements = max_elements
        self.hnswlib = hnswlib

        space_map = {"cosine": "cosine", "l2": "l2", "ip": "ip"}
        space = space_map.get(metric, "cosine")

        self._index = hnswlib.Index(space=space, dim=dim)
        self._index.init_index(max_elements=max_elements, ef_construction=ef_construction, M=M)
        self._index.set_ef(50)
        self._id_map = []

    def add(self, embeddings: np.ndarray, ids: list[str | int] | None = None):
        if embeddings.ndim == 1:
            embeddings = embeddings[None, :]

        if embeddings.ndim == 3:  # (num_docs, num_patches, dim)
            embeddings = embeddings.mean(axis=1)

        embeddings = embeddings.astype(np.float32)

        if ids is None:
            ids = list(range(len(self._id_map), len(self._id_map) + len(embeddings)))

        self._index.add_items(embeddings, np.array(ids, dtype=np.int64))
        self._id_map.extend(ids)

    def search(self, query: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        if query.ndim == 1:
            query = query[None, :]

        if query.ndim == 2 and query.shape[0] > 1:
            query = query.mean(axis=0, keepdims=True)

        query = query.astype(np.float32)
        labels, distances = self._index.knn_query(query, k=k)

        return distances, labels

    def save(self, path: str | Path):
        self._index.save_index(str(path))
        id_map_path = Path(path).with_suffix('.idmap.pkl')
        with open(id_map_path, 'wb') as f:
            pickle.dump(self._id_map, f)

    @classmethod
    def load(cls, path: str | Path) -> HNSWLibIndex:
        import hnswlib
        # Need to know dim to load - read from index file
        # For simplicity, we'll require dim to be passed or inferred
        raise NotImplementedError("Load requires knowing dim. Use FAISS for persistence.")


class MultimodalEmbedder:
    """
    Main class for multimodal document embeddings.

    Supports multiple models:
    - ColPali/ColQwen: Late-interaction patch embeddings (recommended for PDF retrieval)
    - Jina-CLIP v2: Strong image-text alignment
    - SigLIP: Scalable embeddings
    """

    def __init__(
        self,
        model: EmbeddingModel | str = EmbeddingModel.COLPALI,
        device: str = "auto",
        batch_size: int = 4,
        torch_dtype: str = "float16",
        **kwargs
    ):
        """
        Initialize multimodal embedder.

        Args:
            model: Embedding model to use
            device: Device (auto, cuda, cpu, mps)
            batch_size: Batch size for inference
            torch_dtype: Torch dtype (float16, bfloat16, float32)
        """
        if isinstance(model, str):
            model = EmbeddingModel(model)

        self.config = EmbeddingConfig(
            model=model,
            device=device,
            batch_size=batch_size,
            torch_dtype=torch_dtype,
            **kwargs
        )

        self._backend: EmbeddingBackend | None = None
        self._index: VectorIndex | None = None
        self._init_backend()

    def _init_backend(self):
        """Initialize the selected embedding backend."""
        model = self.config.model

        if model in (EmbeddingModel.COLPALI, EmbeddingModel.COLPALI_V1_2, EmbeddingModel.COLPALI_V1_3):
            self._backend = ColPaliBackend(self.config)
        elif model in (EmbeddingModel.COLQWEN, EmbeddingModel.COLQWEN2):
            self._backend = ColQwenBackend(self.config)
        elif model == EmbeddingModel.JINA_CLIP_V2:
            self._backend = JinaCLIPBackend(self.config)
        elif model in (EmbeddingModel.SIGLIP, EmbeddingModel.SIGLIP2, EmbeddingModel.SIGLIP_SO400M):
            self._backend = SigLIPBackend(self.config)
        else:
            raise ValueError(f"Unknown model: {model}")

        logger.info("Initialized %s backend", self._backend.model_name)

    def embed_document(self, pdf_path: str | Path) -> DocumentEmbedding:
        """Embed a PDF document."""
        return self._backend.embed_document(pdf_path)

    def embed_images(self, images: list[Image.Image | str | Path]) -> DocumentEmbedding:
        """Embed a list of images."""
        return self._backend.embed_images(images)

    def embed_query(self, query: str) -> QueryEmbedding:
        """Embed a text query."""
        return self._backend.embed_query(query)

    def embed_queries(self, queries: list[str]) -> list[QueryEmbedding]:
        """Embed multiple text queries."""
        return self._backend.embed_queries(queries)

    def create_index(
        self,
        index_type: Literal["faiss", "hnswlib"] = "faiss",
        **index_kwargs
    ) -> VectorIndex:
        """Create a vector index for the embeddings."""
        dim = self.embed_dim

        if index_type == "faiss":
            self._index = FAISSIndex(dim, **index_kwargs)
        elif index_type == "hnswlib":
            self._index = HNSWLibIndex(dim, **index_kwargs)
        else:
            raise ValueError(f"Unknown index type: {index_type}")

        return self._index

    def index_documents(self, doc_embeddings: list[DocumentEmbedding], ids: list[str | int] | None = None):
        """Add document embeddings to index."""
        if self._index is None:
            self.create_index()

        # For late-interaction models, we need to handle multi-vector
        # Simple approach: mean pool patches per page, then mean pool pages
        all_embeddings = []
        all_ids = []

        for doc_idx, doc_emb in enumerate(doc_embeddings):
            # doc_emb.page_embeddings: (num_pages, num_patches, dim)
            # Pool patches -> (num_pages, dim)
            page_embeddings = doc_emb.page_embeddings.mean(axis=1)
            # Pool pages -> (dim,)
            doc_embedding = page_embeddings.mean(axis=0)
            all_embeddings.append(doc_embedding)

            if ids:
                all_ids.append(ids[doc_idx])
            else:
                all_ids.append(doc_idx)

        embeddings = np.stack(all_embeddings)
        self._index.add(embeddings, all_ids)

    def search(
        self,
        query: str,
        k: int = 10,
        use_maxsim: bool = True,
        doc_embeddings: list[DocumentEmbedding] | None = None
    ) -> list[tuple[int, float]]:
        """
        Search for relevant documents.

        Args:
            query: Text query
            k: Number of results
            use_maxsim: Use MaxSim scoring (requires doc_embeddings)
            doc_embeddings: Document embeddings for MaxSim (optional if indexed)

        Returns:
            List of (doc_id, score) tuples
        """
        query_emb = self.embed_query(query)

        if use_maxsim and doc_embeddings:
            # Use MaxSim for accurate late-interaction scoring
            scores = MaxSimScorer.score_batch(query_emb, doc_embeddings)
            top_k = np.argsort(scores)[::-1][:k]
            return [(int(idx), float(scores[idx])) for idx in top_k]

        elif self._index:
            # Use vector index for fast approximate search
            query_vec = query_emb.embedding
            if query_vec.ndim == 2:
                query_vec = query_vec.mean(axis=0)  # Pool query tokens
            distances, indices = self._index.search(query_vec, k)
            return list(zip(indices[0].tolist(), distances[0].tolist()))

        else:
            raise RuntimeError("No index or doc_embeddings provided for search")

    def save_index(self, path: str | Path):
        """Save vector index to disk."""
        if self._index:
            self._index.save(path)

    def load_index(self, path: str | Path, index_type: Literal["faiss", "hnswlib"] = "faiss", **kwargs):
        """Load vector index from disk."""
        if index_type == "faiss":
            self._index = FAISSIndex.load(path)
        elif index_type == "hnswlib":
            self._index = HNSWLibIndex.load(path, **kwargs)
        else:
            raise ValueError(f"Unknown index type: {index_type}")

    @property
    def embed_dim(self) -> int:
        return self._backend.embed_dim

    @property
    def model_name(self) -> str:
        return self._backend.model_name


def create_embedder(
    model: EmbeddingModel | str = EmbeddingModel.COLPALI,
    **kwargs
) -> MultimodalEmbedder:
    """Factory function to create MultimodalEmbedder."""
    return MultimodalEmbedder(model=model, **kwargs)


# Convenience functions
def embed_pdf(pdf_path: str | Path, model: EmbeddingModel | str = EmbeddingModel.COLPALI, **kwargs) -> DocumentEmbedding:
    """Quick embed PDF with default settings."""
    embedder = create_embedder(model=model, **kwargs)
    return embedder.embed_document(pdf_path)


def embed_query(query: str, model: EmbeddingModel | str = EmbeddingModel.COLPALI, **kwargs) -> QueryEmbedding:
    """Quick embed query with default settings."""
    embedder = create_embedder(model=model, **kwargs)
    return embedder.embed_query(query)


def maxsim_score(query: str, pdf_path: str | Path, model: EmbeddingModel | str = EmbeddingModel.COLPALI, **kwargs) -> float:
    """Compute MaxSim score between query and PDF."""
    embedder = create_embedder(model=model, **kwargs)
    q_emb = embedder.embed_query(query)
    d_emb = embedder.embed_document(pdf_path)
    return MaxSimScorer.score(q_emb, d_emb)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Example usage:
    # embedder = create_embedder(EmbeddingModel.COLPALI)
    # doc_emb = embedder.embed_document("document.pdf")
    # query_emb = embedder.embed_query("What is the revenue?")
    # score = MaxSimScorer.score(query_emb, doc_emb)
    # print(f"Score: {score}")
    pass