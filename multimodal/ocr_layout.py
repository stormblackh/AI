"""
P11-T3: OCR + Layout-aware parsing using Docling / Marker integration.

Provides structured document extraction with:
- Tables, forms, reading order detection
- Headers/footers identification
- Multi-language OCR support
- Output: structured JSON (blocks: text, table, figure, formula)
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class BlockType(Enum):
    """Document block types."""
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    FORMULA = "formula"
    HEADER = "header"
    FOOTER = "footer"
    FORM_FIELD = "form_field"


class ReadingOrder(Enum):
    """Reading order directions."""
    LEFT_TO_RIGHT = "ltr"
    RIGHT_TO_LEFT = "rtl"
    TOP_TO_BOTTOM = "ttb"
    BOTTOM_TO_TOP = "btt"


@dataclass
class BoundingBox:
    """Bounding box coordinates."""
    x0: float
    y0: float
    x1: float
    y1: float
    page: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
            "page": self.page
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoundingBox:
        return cls(
            x0=data["x0"],
            y0=data["y0"],
            x1=data["x1"],
            y1=data["y1"],
            page=data.get("page", 0)
        )


@dataclass
class DocumentBlock:
    """A single document block with type, content, and metadata."""
    block_type: BlockType
    content: str | dict[str, Any]  # text for text blocks, structured for tables
    bbox: BoundingBox
    confidence: float = 1.0
    language: str | None = None
    reading_order: ReadingOrder = ReadingOrder.LEFT_TO_RIGHT
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.block_type.value,
            "content": self.content,
            "bbox": self.bbox.to_dict(),
            "confidence": self.confidence,
            "language": self.language,
            "reading_order": self.reading_order.value,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentBlock:
        return cls(
            block_type=BlockType(data["type"]),
            content=data["content"],
            bbox=BoundingBox.from_dict(data["bbox"]),
            confidence=data.get("confidence", 1.0),
            language=data.get("language"),
            reading_order=ReadingOrder(data.get("reading_order", "ltr")),
            metadata=data.get("metadata", {})
        )


@dataclass
class Page:
    """A document page with blocks."""
    page_number: int
    width: float
    height: float
    blocks: list[DocumentBlock] = field(default_factory=list)
    rotation: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "width": self.width,
            "height": self.height,
            "rotation": self.rotation,
            "blocks": [b.to_dict() for b in self.blocks]
        }


@dataclass
class Document:
    """Parsed document with pages and metadata."""
    pages: list[Page]
    metadata: dict[str, Any] = field(default_factory=dict)
    source_path: str | None = None
    total_pages: int = 0

    def __post_init__(self):
        self.total_pages = len(self.pages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "source_path": self.source_path,
            "total_pages": self.total_pages,
            "pages": [p.to_dict() for p in self.pages]
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def get_blocks_by_type(self, block_type: BlockType) -> list[DocumentBlock]:
        """Get all blocks of a specific type across all pages."""
        blocks = []
        for page in self.pages:
            blocks.extend([b for b in page.blocks if b.block_type == block_type])
        return blocks

    def get_tables(self) -> list[DocumentBlock]:
        """Get all table blocks."""
        return self.get_blocks_by_type(BlockType.TABLE)

    def get_figures(self) -> list[DocumentBlock]:
        """Get all figure blocks."""
        return self.get_blocks_by_type(BlockType.FIGURE)

    def get_formulas(self) -> list[DocumentBlock]:
        """Get all formula blocks."""
        return self.get_blocks_by_type(BlockType.FORMULA)

    def get_text_blocks(self) -> list[DocumentBlock]:
        """Get all text blocks."""
        return self.get_blocks_by_type(BlockType.TEXT)


class OCRBackend(ABC):
    """Abstract base class for OCR backends."""

    @abstractmethod
    def parse_pdf(self, pdf_path: str | Path) -> Document:
        """Parse a PDF file."""
        pass

    @abstractmethod
    def parse_image(self, image_path: str | Path) -> Document:
        """Parse a single image file."""
        pass

    @abstractmethod
    def supports_language(self, lang: str) -> bool:
        """Check if language is supported."""
        pass


class DoclingBackend(OCRBackend):
    """Docling backend for PDF/image parsing."""

    def __init__(self, languages: list[str] | None = None):
        self.languages = languages or ["en"]
        self._pipeline = None
        self._init_pipeline()

    def _init_pipeline(self):
        """Initialize Docling pipeline."""
        try:
            from docling.document_converter import DocumentConverter
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.datamodel.base_models import InputFormat

            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_ocr = True
            pipeline_options.do_table_structure = True
            pipeline_options.ocr_options.lang = self.languages

            self._pipeline = DocumentConverter(
                format_options={
                    InputFormat.PDF: pipeline_options,
                    InputFormat.IMAGE: pipeline_options,
                }
            )
            logger.info("Docling backend initialized with languages: %s", self.languages)
        except ImportError as e:
            logger.warning("Docling not available: %s", e)
            self._pipeline = None

    def parse_pdf(self, pdf_path: str | Path) -> Document:
        if not self._pipeline:
            raise RuntimeError("Docling backend not initialized. Install docling.")
        return self._parse_with_docling(pdf_path)

    def parse_image(self, image_path: str | Path) -> Document:
        if not self._pipeline:
            raise RuntimeError("Docling backend not initialized. Install docling.")
        return self._parse_with_docling(image_path)

    def _parse_with_docling(self, file_path: str | Path) -> Document:
        from docling.document_converter import ConversionResult

        result: ConversionResult = self._pipeline.convert(str(file_path))
        docling_doc = result.document

        pages = []
        for page_no, page in docling_doc.pages.items():
            blocks = []
            for element in page.elements:
                block = self._convert_element(element, page_no)
                if block:
                    blocks.append(block)

            pages.append(Page(
                page_number=page_no,
                width=page.size.width,
                height=page.size.height,
                blocks=blocks
            ))

        return Document(
            pages=pages,
            metadata={
                "parser": "docling",
                "languages": self.languages,
                "title": getattr(docling_doc, "title", None),
                "author": getattr(docling_doc, "author", None),
            },
            source_path=str(file_path)
        )

    def _convert_element(self, element, page_no: int) -> DocumentBlock | None:
        """Convert Docling element to DocumentBlock."""
        from docling.datamodel.document import (
            TextItem, TableItem, PictureItem, FormulaItem,
            SectionHeaderItem, FooterItem, FormItem
        )

        bbox = BoundingBox(
            x0=element.prov[0].bbox.l if element.prov else 0,
            y0=element.prov[0].bbox.t if element.prov else 0,
            x1=element.prov[0].bbox.r if element.prov else 0,
            y1=element.prov[0].bbox.b if element.prov else 0,
            page=page_no
        )

        if isinstance(element, TextItem):
            return DocumentBlock(
                block_type=BlockType.TEXT,
                content=element.text,
                bbox=bbox,
                language=getattr(element, "lang", None)
            )
        elif isinstance(element, TableItem):
            table_data = self._extract_table(element)
            return DocumentBlock(
                block_type=BlockType.TABLE,
                content=table_data,
                bbox=bbox,
                metadata={"rows": len(table_data.get("cells", [])), "has_header": True}
            )
        elif isinstance(element, PictureItem):
            return DocumentBlock(
                block_type=BlockType.FIGURE,
                content={"caption": getattr(element, "caption", ""), "image_ref": getattr(element, "image", None)},
                bbox=bbox
            )
        elif isinstance(element, FormulaItem):
            return DocumentBlock(
                block_type=BlockType.FORMULA,
                content={"latex": getattr(element, "latex", ""), "text": getattr(element, "text", "")},
                bbox=bbox
            )
        elif isinstance(element, SectionHeaderItem):
            return DocumentBlock(
                block_type=BlockType.HEADER,
                content=element.text,
                bbox=bbox
            )
        elif isinstance(element, FooterItem):
            return DocumentBlock(
                block_type=BlockType.FOOTER,
                content=element.text,
                bbox=bbox
            )
        elif isinstance(element, FormItem):
            return DocumentBlock(
                block_type=BlockType.FORM_FIELD,
                content={"field_name": getattr(element, "name", ""), "value": getattr(element, "value", "")},
                bbox=bbox
            )

        return None

    def _extract_table(self, table_item) -> dict[str, Any]:
        """Extract table structure from Docling table item."""
        cells = []
        for row_idx, row in enumerate(table_item.data.grid):
            for col_idx, cell in enumerate(row):
                cells.append({
                    "row": row_idx,
                    "col": col_idx,
                    "text": cell.text,
                    "row_span": cell.row_span,
                    "col_span": cell.col_span,
                    "is_header": row_idx == 0
                })
        return {"cells": cells, "num_rows": table_item.data.num_rows, "num_cols": table_item.data.num_cols}

    def supports_language(self, lang: str) -> bool:
        return lang in self.languages or "auto" in self.languages


class MarkerBackend(OCRBackend):
    """Marker backend for PDF parsing (alternative to Docling)."""

    def __init__(self, languages: list[str] | None = None):
        self.languages = languages or ["en"]
        self._marker = None
        self._init_marker()

    def _init_marker(self):
        """Initialize Marker."""
        try:
            from marker.convert import convert_single_pdf
            from marker.models import load_all_models
            self._models = load_all_models()
            self._convert_single_pdf = convert_single_pdf
            logger.info("Marker backend initialized")
        except ImportError as e:
            logger.warning("Marker not available: %s", e)
            self._models = None

    def parse_pdf(self, pdf_path: str | Path) -> Document:
        if not self._models:
            raise RuntimeError("Marker backend not initialized. Install marker-pdf.")
        return self._parse_with_marker(pdf_path)

    def parse_image(self, image_path: str | Path) -> Document:
        # Marker primarily handles PDFs, convert image to PDF first
        raise NotImplementedError("Marker backend does not directly support images. Convert to PDF first.")

    def _parse_with_marker(self, pdf_path: str | Path) -> Document:
        from PIL import Image as PILImage

        full_text, images, out_meta = self._convert_single_pdf(
            str(pdf_path), self._models, lang=self.languages[0] if self.languages else "en"
        )

        pages = []
        for page_idx, page_meta in enumerate(out_meta.get("pages", [])):
            blocks = []

            # Text blocks
            for block in page_meta.get("blocks", []):
                bbox = BoundingBox(
                    x0=block["bbox"][0],
                    y0=block["bbox"][1],
                    x1=block["bbox"][2],
                    y1=block["bbox"][3],
                    page=page_idx
                )

                if block["type"] == "text":
                    blocks.append(DocumentBlock(
                        block_type=BlockType.TEXT,
                        content=block["text"],
                        bbox=bbox,
                        language=block.get("lang")
                    ))
                elif block["type"] == "table":
                    blocks.append(DocumentBlock(
                        block_type=BlockType.TABLE,
                        content=block.get("table_data", {}),
                        bbox=bbox
                    ))
                elif block["type"] == "figure":
                    blocks.append(DocumentBlock(
                        block_type=BlockType.FIGURE,
                        content={"caption": block.get("caption", "")},
                        bbox=bbox
                    ))

            pages.append(Page(
                page_number=page_idx,
                width=page_meta.get("width", 0),
                height=page_meta.get("height", 0),
                blocks=blocks
            ))

        return Document(
            pages=pages,
            metadata={"parser": "marker", "languages": self.languages},
            source_path=str(pdf_path)
        )

    def supports_language(self, lang: str) -> bool:
        # Marker supports many languages via Tesseract
        return True


class OCRLayoutParser:
    """
    Main parser class for OCR + Layout-aware document parsing.

    Supports multiple backends (Docling, Marker) with automatic fallback.
    Extracts: tables, forms, reading order, headers/footers, figures, formulas.
    """

    def __init__(
        self,
        backend: Literal["auto", "docling", "marker"] = "auto",
        languages: list[str] | None = None,
        enable_tables: bool = True,
        enable_figures: bool = True,
        enable_formulas: bool = True,
        enable_forms: bool = True,
        detect_headers_footers: bool = True,
    ):
        """
        Initialize OCR Layout Parser.

        Args:
            backend: Backend to use ("auto", "docling", "marker")
            languages: List of language codes for OCR (e.g., ["en", "zh", "ja"])
            enable_tables: Enable table extraction
            enable_figures: Enable figure/diagram extraction
            enable_formulas: Enable formula extraction
            enable_forms: Enable form field extraction
            detect_headers_footers: Enable header/footer detection
        """
        self.backend_name = backend
        self.languages = languages or ["en"]
        self.enable_tables = enable_tables
        self.enable_figures = enable_figures
        self.enable_formulas = enable_formulas
        self.enable_forms = enable_forms
        self.detect_headers_footers = detect_headers_footers

        self._backend: OCRBackend | None = None
        self._init_backend()

    def _init_backend(self):
        """Initialize the selected backend with fallback."""
        if self.backend_name in ("auto", "docling"):
            self._backend = DoclingBackend(languages=self.languages)
            if self._backend._pipeline is not None:
                logger.info("Using Docling backend")
                return

        if self.backend_name in ("auto", "marker"):
            self._backend = MarkerBackend(languages=self.languages)
            if self._backend._models is not None:
                logger.info("Using Marker backend")
                return

        raise RuntimeError(
            "No OCR backend available. Install 'docling' or 'marker-pdf': "
            "pip install docling marker-pdf"
        )

    def parse(self, pdf_path: str | Path) -> Document:
        """
        Parse a PDF file.

        Args:
            pdf_path: Path to PDF file

        Returns:
            Document with structured blocks
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info("Parsing PDF: %s", pdf_path)
        doc = self._backend.parse_pdf(pdf_path)

        # Post-process
        doc = self._post_process(doc)
        return doc

    def parse_image(self, image_path: str | Path) -> Document:
        """
        Parse a single image file.

        Args:
            image_path: Path to image file

        Returns:
            Document with structured blocks
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        logger.info("Parsing image: %s", image_path)
        doc = self._backend.parse_image(image_path)

        # Post-process
        doc = self._post_process(doc)
        return doc

    def parse_images(self, image_paths: list[str | Path]) -> Document:
        """
        Parse multiple images as a multi-page document.

        Args:
            image_paths: List of image file paths

        Returns:
            Document with pages from each image
        """
        all_pages = []
        for idx, img_path in enumerate(image_paths):
            doc = self.parse_image(img_path)
            for page in doc.pages:
                page.page_number = idx
                all_pages.append(page)

        return Document(
            pages=all_pages,
            metadata={"parser": self._backend.__class__.__name__, "source": "images"},
            source_path=str(image_paths[0]) if image_paths else None
        )

    def _post_process(self, doc: Document) -> Document:
        """Post-process document: detect reading order, headers/footers, etc."""
        if self.detect_headers_footers:
            doc = self._detect_headers_footers(doc)

        doc = self._assign_reading_order(doc)
        doc = self._filter_blocks(doc)

        return doc

    def _detect_headers_footers(self, doc: Document) -> Document:
        """Detect and mark header/footer blocks based on position."""
        for page in doc.pages:
            page_height = page.height
            header_threshold = page_height * 0.1  # Top 10%
            footer_threshold = page_height * 0.9  # Bottom 10%

            for block in page.blocks:
                if block.block_type == BlockType.TEXT:
                    y_center = (block.bbox.y0 + block.bbox.y1) / 2
                    if y_center < header_threshold:
                        block.block_type = BlockType.HEADER
                    elif y_center > footer_threshold:
                        block.block_type = BlockType.FOOTER
        return doc

    def _assign_reading_order(self, doc: Document) -> Document:
        """Assign reading order based on script/language."""
        for page in doc.pages:
            for block in page.blocks:
                if block.language:
                    # RTL languages
                    if block.language in ("ar", "he", "fa", "ur"):
                        block.reading_order = ReadingOrder.RIGHT_TO_LEFT
                    # Vertical languages (simplified)
                    elif block.language in ("zh", "ja", "ko"):
                        block.reading_order = ReadingOrder.TOP_TO_BOTTOM
        return doc

    def _filter_blocks(self, doc: Document) -> Document:
        """Filter blocks based on enabled features."""
        for page in doc.pages:
            filtered = []
            for block in page.blocks:
                if block.block_type == BlockType.TABLE and not self.enable_tables:
                    continue
                if block.block_type == BlockType.FIGURE and not self.enable_figures:
                    continue
                if block.block_type == BlockType.FORMULA and not self.enable_formulas:
                    continue
                if block.block_type == BlockType.FORM_FIELD and not self.enable_forms:
                    continue
                filtered.append(block)
            page.blocks = filtered
        return doc

    def to_json(self, doc: Document, indent: int = 2) -> str:
        """Serialize document to JSON string."""
        return doc.to_json(indent)

    def save_json(self, doc: Document, output_path: str | Path, indent: int = 2):
        """Save document to JSON file."""
        output_path = Path(output_path)
        output_path.write_text(doc.to_json(indent), encoding="utf-8")
        logger.info("Saved parsed document to: %s", output_path)

    @staticmethod
    def load_json(json_path: str | Path) -> Document:
        """Load document from JSON file."""
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        return Document._from_dict(data)

    @staticmethod
    def _from_dict(data: dict[str, Any]) -> Document:
        """Reconstruct Document from dict."""
        pages = []
        for page_data in data.get("pages", []):
            blocks = [DocumentBlock.from_dict(b) for b in page_data.get("blocks", [])]
            pages.append(Page(
                page_number=page_data["page_number"],
                width=page_data["width"],
                height=page_data["height"],
                rotation=page_data.get("rotation", 0),
                blocks=blocks
            ))
        return Document(
            pages=pages,
            metadata=data.get("metadata", {}),
            source_path=data.get("source_path")
        )


def create_parser(
    backend: Literal["auto", "docling", "marker"] = "auto",
    languages: list[str] | None = None,
    **kwargs
) -> OCRLayoutParser:
    """Factory function to create OCRLayoutParser."""
    return OCRLayoutParser(backend=backend, languages=languages, **kwargs)


# Convenience functions
def parse_pdf(pdf_path: str | Path, **kwargs) -> Document:
    """Quick parse PDF with default settings."""
    parser = create_parser(**kwargs)
    return parser.parse(pdf_path)


def parse_image(image_path: str | Path, **kwargs) -> Document:
    """Quick parse image with default settings."""
    parser = create_parser(**kwargs)
    return parser.parse_image(image_path)


if __name__ == "__main__":
    # Demo usage
    logging.basicConfig(level=logging.INFO)

    # Example:
    # parser = create_parser(backend="docling", languages=["en", "zh"])
    # doc = parser.parse("document.pdf")
    # print(doc.to_json())
    # parser.save_json(doc, "output.json")
    pass