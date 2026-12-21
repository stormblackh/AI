"""
P11 Multimodal Package

Phase 11: Multimodal capabilities for AI-swarm.

Modules:
- ocr_layout: OCR + Layout-aware parsing (Docling/Marker)
- multimodal_embed: ColPali/ColQwen late-interaction embeddings
"""

from .ocr_layout import (
    # Types
    BlockType,
    ReadingOrder,
    BoundingBox,
    DocumentBlock,
    Page,
    Document,
    # Backends
    OCRBackend,
    DoclingBackend,
    MarkerBackend,
    # Main parser
    OCRLayoutParser,
    create_parser,
    parse_pdf,
    parse_image,
)

from .multimodal_embed import (
    # Types
    EmbeddingModel,
    EmbeddingConfig,
    DocumentEmbedding,
    QueryEmbedding,
    # Backends
    EmbeddingBackend,
    ColPaliBackend,
    ColQwenBackend,
    JinaCLIPBackend,
    SigLIPBackend,
    # Scoring
    MaxSimScorer,
    # Indexes
    VectorIndex,
    FAISSIndex,
    HNSWLibIndex,
    # Main embedder
    MultimodalEmbedder,
    create_embedder,
    # Convenience
    embed_pdf,
    embed_query,
    maxsim_score,
)

__version__ = "0.1.0"

__all__ = [
    # OCR Layout
    "BlockType",
    "ReadingOrder",
    "BoundingBox",
    "DocumentBlock",
    "Page",
    "Document",
    "OCRBackend",
    "DoclingBackend",
    "MarkerBackend",
    "OCRLayoutParser",
    "create_parser",
    "parse_pdf",
    "parse_image",
    # Multimodal Embeddings
    "EmbeddingModel",
    "EmbeddingConfig",
    "DocumentEmbedding",
    "QueryEmbedding",
    "EmbeddingBackend",
    "ColPaliBackend",
    "ColQwenBackend",
    "JinaCLIPBackend",
    "SigLIPBackend",
    "MaxSimScorer",
    "VectorIndex",
    "FAISSIndex",
    "HNSWLibIndex",
    "MultimodalEmbedder",
    "create_embedder",
    "embed_pdf",
    "embed_query",
    "maxsim_score",
]

# Dependency checks
def check_dependencies() -> dict[str, bool]:
    """Check which optional dependencies are available."""
    deps = {}

    # OCR backends
    try:
        import docling
        deps["docling"] = True
    except ImportError:
        deps["docling"] = False

    try:
        import marker
        deps["marker"] = True
    except ImportError:
        deps["marker"] = False

    try:
        import pdf2image
        deps["pdf2image"] = True
    except ImportError:
        deps["pdf2image"] = False

    # Embedding backends
    try:
        import colpali_engine
        deps["colpali_engine"] = True
    except ImportError:
        deps["colpali_engine"] = False

    try:
        import transformers
        deps["transformers"] = True
    except ImportError:
        deps["transformers"] = False

    # Vector indexes
    try:
        import faiss
        deps["faiss"] = True
    except ImportError:
        deps["faiss"] = False

    try:
        import hnswlib
        deps["hnswlib"] = True
    except ImportError:
        deps["hnswlib"] = False

    # Core
    try:
        import torch
        deps["torch"] = True
        deps["torch_cuda"] = torch.cuda.is_available()
        deps["torch_mps"] = torch.backends.mps.is_available()
    except ImportError:
        deps["torch"] = False
        deps["torch_cuda"] = False
        deps["torch_mps"] = False

    return deps


def get_recommended_install() -> list[str]:
    """Get recommended pip install commands based on missing dependencies."""
    deps = check_dependencies()
    installs = []

    if not deps.get("docling"):
        installs.append("pip install docling")

    if not deps.get("marker"):
        installs.append("pip install marker-pdf")

    if not deps.get("pdf2image"):
        installs.append("pip install pdf2image")

    if not deps.get("colpali_engine"):
        installs.append("pip install colpali-engine")

    if not deps.get("transformers"):
        installs.append("pip install transformers")

    if not deps.get("faiss") and not deps.get("hnswlib"):
        installs.append("pip install faiss-cpu")  # or faiss-gpu

    if not deps.get("torch"):
        installs.append("pip install torch")

    return installs


if __name__ == "__main__":
    # Print dependency status
    deps = check_dependencies()
    print("Multimodal Package Dependencies:")
    for dep, available in deps.items():
        status = "✓" if available else "✗"
        print(f"  {status} {dep}")

    missing = get_recommended_install()
    if missing:
        print("\nRecommended installs:")
        for cmd in missing:
            print(f"  {cmd}")