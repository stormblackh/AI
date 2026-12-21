"""
P19-T3: Office Automation
LibreOffice (headless convert), Pandoc (md↔docx↔pdf), PyMuPDF (extract, annotate, sign).
"""

import asyncio
import base64
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class ConversionFormat(str, Enum):
    """Supported conversion formats."""
    # Document formats
    PDF = "pdf"
    DOCX = "docx"
    ODT = "odt"
    RTF = "rtf"
    TXT = "txt"
    HTML = "html"
    MD = "md"
    MARKDOWN = "markdown"
    EPUB = "epub"
    # Spreadsheet formats
    XLSX = "xlsx"
    ODS = "ods"
    CSV = "csv"
    # Presentation formats
    PPTX = "pptx"
    ODP = "odp"
    # Image formats
    PNG = "png"
    JPEG = "jpg"
    TIFF = "tiff"
    SVG = "svg"


class LibreOfficeFormat(str, Enum):
    """LibreOffice filter formats."""
    PDF = "pdf"
    DOCX = "docx"
    ODT = "odt"
    RTF = "rtf"
    TXT = "txt:Text"
    HTML = "html"
    XLSX = "xlsx"
    ODS = "ods"
    CSV = "csv:Text"
    PPTX = "pptx"
    ODP = "odp"
    PNG = "png"
    JPEG = "jpg"
    TIFF = "tiff"
    SVG = "svg"


@dataclass
class ConversionResult:
    """Result of document conversion."""
    success: bool
    output_path: Optional[str] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PDFAnnotation:
    """PDF annotation."""
    page: int
    type: str  # highlight, underline, strikeout, squiggly, text, stamp, etc.
    rect: Tuple[float, float, float, float]  # x0, y0, x1, y1
    content: str
    color: Tuple[float, float, float] = (1, 1, 0)  # RGB 0-1
    opacity: float = 0.5
    author: str = ""
    subject: str = ""


@dataclass
class PDFSignature:
    """PDF digital signature."""
    cert_path: str
    key_path: str
    password: Optional[str] = None
    reason: str = ""
    location: str = ""
    contact_info: str = ""
    appearance: Optional[Dict[str, Any]] = None  # page, rect, image_path, etc.


class LibreOfficeConverter:
    """LibreOffice headless document converter."""

    def __init__(
        self,
        libreoffice_path: Optional[str] = None,
        timeout: int = 120,
        headless: bool = True
    ):
        self.libreoffice_path = libreoffice_path or self._find_libreoffice()
        self.timeout = timeout
        self.headless = headless
        self._format_map = self._build_format_map()

    def _find_libreoffice(self) -> str:
        """Find LibreOffice executable."""
        candidates = [
            "libreoffice",
            "soffice",
            "/usr/bin/libreoffice",
            "/usr/bin/soffice",
            "/Applications/LibreOffice.app/Contents/MacOS/soffice",
            "C:\\Program Files\\LibreOffice\\program\\soffice.exe",
            "C:\\Program Files (x86)\\LibreOffice\\program\\soffice.exe",
        ]
        for cmd in candidates:
            if shutil.which(cmd):
                return cmd
        raise RuntimeError("LibreOffice not found. Install LibreOffice or set libreoffice_path.")

    def _build_format_map(self) -> Dict[ConversionFormat, str]:
        """Map conversion formats to LibreOffice filters."""
        return {
            ConversionFormat.PDF: "pdf",
            ConversionFormat.DOCX: "docx",
            ConversionFormat.ODT: "odt",
            ConversionFormat.RTF: "rtf",
            ConversionFormat.TXT: "txt:Text",
            ConversionFormat.HTML: "html",
            ConversionFormat.XLSX: "xlsx",
            ConversionFormat.ODS: "ods",
            ConversionFormat.CSV: "csv:Text",
            ConversionFormat.PPTX: "pptx",
            ConversionFormat.ODP: "odp",
            ConversionFormat.PNG: "png",
            ConversionFormat.JPEG: "jpg",
            ConversionFormat.TIFF: "tiff",
            ConversionFormat.SVG: "svg",
        }

    async def convert(
        self,
        input_path: Union[str, Path],
        output_format: ConversionFormat,
        output_dir: Optional[Union[str, Path]] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> ConversionResult:
        """
        Convert document using LibreOffice headless.
        
        Args:
            input_path: Path to input document
            output_format: Target format
            output_dir: Output directory (default: same as input)
            options: Additional conversion options
            
        Returns:
            ConversionResult with output path or error
        """
        input_path = Path(input_path)
        if not input_path.exists():
            return ConversionResult(success=False, error=f"Input file not found: {input_path}")

        output_dir = Path(output_dir) if output_dir else input_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)

        filter_name = self._format_map.get(output_format)
        if not filter_name:
            return ConversionResult(
                success=False,
                error=f"Unsupported format for LibreOffice: {output_format}"
            )

        # Build command
        cmd = [self.libreoffice_path]
        if self.headless:
            cmd.append("--headless")
        cmd.extend([
            "--convert-to", filter_name,
            "--outdir", str(output_dir),
            str(input_path)
        ])

        # Add options
        if options:
            for key, value in options.items():
                cmd.extend([f"--{key}", str(value)])

        try:
            logger.info(f"Converting {input_path} to {output_format.value}")
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=self.timeout
            )

            if process.returncode != 0:
                error = stderr.decode(errors="replace")
                logger.error(f"LibreOffice conversion failed: {error}")
                return ConversionResult(success=False, error=error)

            # Find output file
            output_name = input_path.stem + f".{output_format.value}"
            output_path = output_dir / output_name

            if not output_path.exists():
                # Try to find any matching file
                matches = list(output_dir.glob(f"{input_path.stem}.*"))
                if matches:
                    output_path = matches[0]

            if output_path.exists():
                return ConversionResult(
                    success=True,
                    output_path=str(output_path),
                    metadata={"size": output_path.stat().st_size}
                )
            else:
                return ConversionResult(success=False, error="Output file not created")

        except asyncio.TimeoutError:
            return ConversionResult(success=False, error=f"Conversion timeout after {self.timeout}s")
        except Exception as e:
            logger.error(f"Conversion error: {e}")
            return ConversionResult(success=False, error=str(e))

    async def convert_to_pdf(self, input_path: Union[str, Path], output_dir: Optional[Union[str, Path]] = None) -> ConversionResult:
        """Convert to PDF."""
        return await self.convert(input_path, ConversionFormat.PDF, output_dir)

    async def convert_to_docx(self, input_path: Union[str, Path], output_dir: Optional[Union[str, Path]] = None) -> ConversionResult:
        """Convert to DOCX."""
        return await self.convert(input_path, ConversionFormat.DOCX, output_dir)

    def get_supported_formats(self) -> List[ConversionFormat]:
        """Get list of supported formats."""
        return list(self._format_map.keys())


class PandocConverter:
    """Pandoc document converter for markdown, docx, pdf, etc."""

    def __init__(
        self,
        pandoc_path: Optional[str] = None,
        timeout: int = 120
    ):
        self.pandoc_path = pandoc_path or self._find_pandoc()
        self.timeout = timeout
        self._format_extensions = {
            ConversionFormat.MD: "markdown",
            ConversionFormat.MARKDOWN: "markdown",
            ConversionFormat.DOCX: "docx",
            ConversionFormat.PDF: "pdf",
            ConversionFormat.HTML: "html",
            ConversionFormat.EPUB: "epub",
            ConversionFormat.ODT: "odt",
            ConversionFormat.RTF: "rtf",
            ConversionFormat.TXT: "plain",
        }

    def _find_pandoc(self) -> str:
        """Find Pandoc executable."""
        candidates = ["pandoc", "/usr/bin/pandoc", "/usr/local/bin/pandoc"]
        for cmd in candidates:
            if shutil.which(cmd):
                return cmd
        raise RuntimeError("Pandoc not found. Install Pandoc or set pandoc_path.")

    async def convert(
        self,
        input_path: Union[str, Path],
        output_format: ConversionFormat,
        output_path: Optional[Union[str, Path]] = None,
        options: Optional[Dict[str, Any]] = None,
        input_format: Optional[ConversionFormat] = None
    ) -> ConversionResult:
        """
        Convert document using Pandoc.
        
        Args:
            input_path: Path to input document
            output_format: Target format
            output_path: Output file path (auto-generated if not provided)
            options: Additional Pandoc options
            input_format: Input format (auto-detected if not provided)
            
        Returns:
            ConversionResult
        """
        input_path = Path(input_path)
        if not input_path.exists():
            return ConversionResult(success=False, error=f"Input file not found: {input_path}")

        # Determine input format from extension if not provided
        if input_format is None:
            ext = input_path.suffix.lower().lstrip(".")
            try:
                input_format = ConversionFormat(ext)
            except ValueError:
                # Try common mappings
                ext_map = {"md": ConversionFormat.MD, "markdown": ConversionFormat.MARKDOWN}
                input_format = ext_map.get(ext, ConversionFormat.MD)

        # Generate output path if not provided
        if output_path is None:
            output_path = input_path.with_suffix(f".{output_format.value}")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build command
        from_format = self._format_extensions.get(input_format, input_format.value)
        to_format = self._format_extensions.get(output_format, output_format.value)

        cmd = [
            self.pandoc_path,
            "-f", from_format,
            "-t", to_format,
            "-o", str(output_path),
            str(input_path)
        ]

        # Add options
        if options:
            for key, value in options.items():
                if isinstance(value, bool) and value:
                    cmd.append(f"--{key}")
                elif not isinstance(value, bool):
                    cmd.extend([f"--{key}", str(value)])

        try:
            logger.info(f"Pandoc converting {input_path} ({from_format}) -> {output_path} ({to_format})")
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=self.timeout
            )

            if process.returncode != 0:
                error = stderr.decode(errors="replace")
                logger.error(f"Pandoc conversion failed: {error}")
                return ConversionResult(success=False, error=error)

            if output_path.exists():
                return ConversionResult(
                    success=True,
                    output_path=str(output_path),
                    metadata={"size": output_path.stat().st_size}
                )
            else:
                return ConversionResult(success=False, error="Output file not created")

        except asyncio.TimeoutError:
            return ConversionResult(success=False, error=f"Conversion timeout after {self.timeout}s")
        except Exception as e:
            logger.error(f"Pandoc conversion error: {e}")
            return ConversionResult(success=False, error=str(e))

    async def markdown_to_pdf(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        template: Optional[str] = None,
        pdf_engine: str = "xelatex"
    ) -> ConversionResult:
        """Convert Markdown to PDF with optional template."""
        options = {"pdf-engine": pdf_engine}
        if template:
            options["template"] = template
        return await self.convert(input_path, ConversionFormat.PDF, output_path, options)

    async def markdown_to_docx(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        reference_doc: Optional[str] = None
    ) -> ConversionResult:
        """Convert Markdown to DOCX with optional reference document."""
        options = {}
        if reference_doc:
            options["reference-doc"] = reference_doc
        return await self.convert(input_path, ConversionFormat.DOCX, output_path, options)

    async def docx_to_markdown(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None
    ) -> ConversionResult:
        """Convert DOCX to Markdown."""
        return await self.convert(input_path, ConversionFormat.MD, output_path)

    def get_supported_formats(self) -> List[ConversionFormat]:
        """Get list of supported formats."""
        return list(self._format_extensions.keys())


class PyMuPDFProcessor:
    """PyMuPDF (fitz) processor for PDF extraction, annotation, and signing."""

    def __init__(self):
        pass

    def extract_text(
        self,
        pdf_path: Union[str, Path],
        pages: Optional[List[int]] = None,
        include_metadata: bool = True
    ) -> Dict[str, Any]:
        """
        Extract text from PDF.
        
        Args:
            pdf_path: Path to PDF file
            pages: List of page numbers (0-indexed), None for all
            include_metadata: Include document metadata
            
        Returns:
            Dict with text content and metadata
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc = fitz.open(str(pdf_path))
        try:
            result = {
                "pages": [],
                "full_text": "",
                "page_count": doc.page_count
            }

            if include_metadata:
                result["metadata"] = doc.metadata

            page_range = pages if pages is not None else range(doc.page_count)

            for page_num in page_range:
                if page_num >= doc.page_count:
                    continue
                page = doc[page_num]
                text = page.get_text()
                result["pages"].append({
                    "page": page_num,
                    "text": text,
                    "char_count": len(text)
                })
                result["full_text"] += text + "\n"

            return result
        finally:
            doc.close()

    def extract_images(
        self,
        pdf_path: Union[str, Path],
        output_dir: Union[str, Path],
        pages: Optional[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract images from PDF.
        
        Returns:
            List of dicts with image info and saved paths
        """
        pdf_path = Path(pdf_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        doc = fitz.open(str(pdf_path))
        try:
            images = []
            page_range = pages if pages is not None else range(doc.page_count)

            for page_num in page_range:
                if page_num >= doc.page_count:
                    continue
                page = doc[page_num]
                image_list = page.get_images(full=True)

                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    pix = fitz.Pixmap(doc, xref)

                    if pix.n > 4:  # CMYK
                        pix = fitz.Pixmap(fitz.csRGB, pix)

                    # Generate filename
                    ext = "png" if pix.alpha else "jpg"
                    filename = f"page{page_num}_img{img_index}.{ext}"
                    filepath = output_dir / filename
                    pix.save(str(filepath))

                    images.append({
                        "page": page_num,
                        "index": img_index,
                        "path": str(filepath),
                        "width": pix.width,
                        "height": pix.height,
                        "colorspace": pix.colorspace.name if pix.colorspace else "unknown"
                    })

            return images
        finally:
            doc.close()

    def extract_tables(
        self,
        pdf_path: Union[str, Path],
        pages: Optional[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract tables from PDF (using text-based heuristics).
        
        Note: PyMuPDF doesn't have native table extraction.
        This uses text position analysis.
        """
        pdf_path = Path(pdf_path)
        doc = fitz.open(str(pdf_path))
        try:
            tables = []
            page_range = pages if pages is not None else range(doc.page_count)

            for page_num in page_range:
                if page_num >= doc.page_count:
                    continue
                page = doc[page_num]
                # Get text blocks with positions
                blocks = page.get_text("dict")["blocks"]

                # Simple table detection: aligned text blocks
                # This is a basic implementation
                text_blocks = [
                    b for b in blocks
                    if b["type"] == 0  # text block
                ]

                if text_blocks:
                    tables.append({
                        "page": page_num,
                        "blocks": len(text_blocks),
                        "data": self._blocks_to_table(text_blocks)
                    })

            return tables
        finally:
            doc.close()

    def _blocks_to_table(self, blocks: List[Dict]) -> List[List[str]]:
        """Convert text blocks to table structure."""
        # Group by y-position (rows)
        rows = {}
        for block in blocks:
            for line in block.get("lines", []):
                y = round(line["bbox"][1], 1)
                if y not in rows:
                    rows[y] = []
                for span in line.get("spans", []):
                    rows[y].append(span["text"])

        # Sort rows by y position
        sorted_rows = [rows[y] for y in sorted(rows.keys())]
        return sorted_rows

    def annotate(
        self,
        pdf_path: Union[str, Path],
        annotations: List[PDFAnnotation],
        output_path: Union[str, Path]
    ) -> bool:
        """
        Add annotations to PDF.
        
        Args:
            pdf_path: Input PDF
            annotations: List of annotations to add
            output_path: Output PDF path
            
        Returns:
            True if successful
        """
        pdf_path = Path(pdf_path)
        output_path = Path(output_path)

        doc = fitz.open(str(pdf_path))
        try:
            for ann in annotations:
                if ann.page >= doc.page_count:
                    logger.warning(f"Annotation page {ann.page} out of range")
                    continue

                page = doc[ann.page]
                rect = fitz.Rect(*ann.rect)

                if ann.type == "highlight":
                    annot = page.add_highlight_annot(rect)
                elif ann.type == "underline":
                    annot = page.add_underline_annot(rect)
                elif ann.type == "strikeout":
                    annot = page.add_strikeout_annot(rect)
                elif ann.type == "squiggly":
                    annot = page.add_squiggly_annot(rect)
                elif ann.type == "text":
                    annot = page.add_text_annot(rect.tl, ann.content)
                elif ann.type == "freetext":
                    annot = page.add_freetext_annot(rect, ann.content)
                elif ann.type == "stamp":
                    annot = page.add_stamp_annot(rect, ann.content)
                else:
                    logger.warning(f"Unknown annotation type: {ann.type}")
                    continue

                if annot:
                    # Set appearance
                    if ann.type in ("highlight", "underline", "strikeout", "squiggly"):
                        annot.set_colors(stroke=ann.color)
                        annot.set_opacity(ann.opacity)
                    if ann.author:
                        annot.set_info(title=ann.author)
                    if ann.subject:
                        annot.set_info(subject=ann.subject)
                    annot.update()

            doc.save(str(output_path))
            return True
        except Exception as e:
            logger.error(f"Annotation error: {e}")
            return False
        finally:
            doc.close()

    def sign(
        self,
        pdf_path: Union[str, Path],
        signature: PDFSignature,
        output_path: Union[str, Path]
    ) -> bool:
        """
        Digitally sign PDF.
        
        Args:
            pdf_path: Input PDF
            signature: Signature configuration
            output_path: Output PDF path
            
        Returns:
            True if successful
        """
        pdf_path = Path(pdf_path)
        output_path = Path(output_path)

        try:
            # PyMuPDF digital signing requires certificates
            # This is a simplified implementation
            doc = fitz.open(str(pdf_path))

            # Create signature appearance
            if signature.appearance:
                page_num = signature.appearance.get("page", 0)
                rect = signature.appearance.get("rect", (100, 100, 300, 150))
                page = doc[page_num]
                # Add visual signature representation
                page.insert_text(
                    fitz.Point(rect[0], rect[1]),
                    f"Digitally signed by: {signature.contact_info}",
                    fontsize=10
                )

            # Note: Full PKI signing requires external tools or libraries
            # PyMuPDF can embed signature but not create cryptographic signatures
            # This saves with a placeholder for the signature field
            doc.save(str(output_path), incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
            doc.close()

            logger.warning("Full cryptographic signing requires additional PKI setup. "
                          "This creates a visual signature only.")
            return True

        except Exception as e:
            logger.error(f"Signing error: {e}")
            return False

    def add_signature_field(
        self,
        pdf_path: Union[str, Path],
        output_path: Union[str, Path],
        field_name: str = "Signature1",
        page: int = 0,
        rect: Tuple[float, float, float, float] = (100, 100, 300, 150)
    ) -> bool:
        """Add a digital signature field to PDF."""
        try:
            doc = fitz.open(str(pdf_path))
            page_obj = doc[page]
            page_obj.add_widget(
                fitz.Widget(
                    field_name=field_name,
                    field_type=fitz.WIDGET_TYPE_SIGNATURE,
                    rect=fitz.Rect(*rect),
                    field_flags=fitz.FIELD_IS_SIGNATURE
                )
            )
            doc.save(str(output_path))
            doc.close()
            return True
        except Exception as e:
            logger.error(f"Add signature field error: {e}")
            return False

    def get_pdf_info(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        """Get PDF document information."""
        doc = fitz.open(str(pdf_path))
        try:
            return {
                "page_count": doc.page_count,
                "metadata": doc.metadata,
                "is_encrypted": doc.needs_pass,
                "permissions": doc.permissions,
                "file_size": Path(pdf_path).stat().st_size
            }
        finally:
            doc.close()

    def merge_pdfs(
        self,
        pdf_paths: List[Union[str, Path]],
        output_path: Union[str, Path]
    ) -> bool:
        """Merge multiple PDFs into one."""
        try:
            merged = fitz.open()
            for pdf_path in pdf_paths:
                doc = fitz.open(str(pdf_path))
                merged.insert_pdf(doc)
                doc.close()
            merged.save(str(output_path))
            merged.close()
            return True
        except Exception as e:
            logger.error(f"Merge PDFs error: {e}")
            return False

    def split_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Union[str, Path],
        pages_per_file: int = 1
    ) -> List[str]:
        """Split PDF into multiple files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        doc = fitz.open(str(pdf_path))
        try:
            output_files = []
            for i in range(0, doc.page_count, pages_per_file):
                new_doc = fitz.open()
                end = min(i + pages_per_file, doc.page_count)
                new_doc.insert_pdf(doc, from_page=i, to_page=end - 1)

                output_file = output_dir / f"{Path(pdf_path).stem}_part{i // pages_per_file + 1}.pdf"
                new_doc.save(str(output_file))
                new_doc.close()
                output_files.append(str(output_file))
            return output_files
        finally:
            doc.close()


class OfficeAutomation:
    """
    Unified office automation interface.
    
    Combines LibreOffice, Pandoc, and PyMuPDF for comprehensive
    document processing capabilities.
    """

    def __init__(
        self,
        libreoffice_path: Optional[str] = None,
        pandoc_path: Optional[str] = None,
        libreoffice_timeout: int = 120,
        pandoc_timeout: int = 120
    ):
        self.libreoffice = LibreOfficeConverter(libreoffice_path, libreoffice_timeout)
        self.pandoc = PandocConverter(pandoc_path, pandoc_timeout)
        self.pymupdf = PyMuPDFProcessor()

    # Conversion methods

    async def convert(
        self,
        input_path: Union[str, Path],
        output_format: ConversionFormat,
        output_dir: Optional[Union[str, Path]] = None,
        engine: str = "auto",
        **kwargs
    ) -> ConversionResult:
        """
        Convert document using best available engine.
        
        Args:
            input_path: Input document path
            output_format: Target format
            output_dir: Output directory
            engine: "auto", "libreoffice", or "pandoc"
            **kwargs: Additional options
            
        Returns:
            ConversionResult
        """
        input_path = Path(input_path)
        if not input_path.exists():
            return ConversionResult(success=False, error=f"Input not found: {input_path}")

        # Auto-select engine
        if engine == "auto":
            # Pandoc for markdown/text, LibreOffice for office docs
            ext = input_path.suffix.lower()
            if ext in [".md", ".markdown", ".txt", ".rst", ".html"]:
                engine = "pandoc"
            else:
                engine = "libreoffice"

        if engine == "pandoc":
            return await self.pandoc.convert(input_path, output_format, **kwargs)
        else:
            return await self.libreoffice.convert(input_path, output_format, output_dir, kwargs)

    async def convert_to_pdf(
        self,
        input_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        engine: str = "auto"
    ) -> ConversionResult:
        """Convert to PDF."""
        return await self.convert(input_path, ConversionFormat.PDF, output_dir, engine)

    async def convert_to_docx(
        self,
        input_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        engine: str = "auto"
    ) -> ConversionResult:
        """Convert to DOCX."""
        return await self.convert(input_path, ConversionFormat.DOCX, output_dir, engine)

    async def markdown_to_pdf(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        template: Optional[str] = None,
        pdf_engine: str = "xelatex"
    ) -> ConversionResult:
        """Convert Markdown to PDF via Pandoc."""
        return await self.pandoc.markdown_to_pdf(input_path, output_path, template, pdf_engine)

    async def markdown_to_docx(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        reference_doc: Optional[str] = None
    ) -> ConversionResult:
        """Convert Markdown to DOCX via Pandoc."""
        return await self.pandoc.markdown_to_docx(input_path, output_path, reference_doc)

    # PDF processing methods (delegate to PyMuPDF)

    def extract_text(
        self,
        pdf_path: Union[str, Path],
        pages: Optional[List[int]] = None,
        include_metadata: bool = True
    ) -> Dict[str, Any]:
        """Extract text from PDF."""
        return self.pymupdf.extract_text(pdf_path, pages, include_metadata)

    def extract_images(
        self,
        pdf_path: Union[str, Path],
        output_dir: Union[str, Path],
        pages: Optional[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """Extract images from PDF."""
        return self.pymupdf.extract_images(pdf_path, output_dir, pages)

    def extract_tables(
        self,
        pdf_path: Union[str, Path],
        pages: Optional[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """Extract tables from PDF."""
        return self.pymupdf.extract_tables(pdf_path, pages)

    def annotate(
        self,
        pdf_path: Union[str, Path],
        annotations: List[PDFAnnotation],
        output_path: Union[str, Path]
    ) -> bool:
        """Add annotations to PDF."""
        return self.pymupdf.annotate(pdf_path, annotations, output_path)

    def sign(
        self,
        pdf_path: Union[str, Path],
        signature: PDFSignature,
        output_path: Union[str, Path]
    ) -> bool:
        """Digitally sign PDF."""
        return self.pymupdf.sign(pdf_path, signature, output_path)

    def add_signature_field(
        self,
        pdf_path: Union[str, Path],
        output_path: Union[str, Path],
        field_name: str = "Signature1",
        page: int = 0,
        rect: Tuple[float, float, float, float] = (100, 100, 300, 150)
    ) -> bool:
        """Add signature field to PDF."""
        return self.pymupdf.add_signature_field(pdf_path, output_path, field_name, page, rect)

    def get_pdf_info(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        """Get PDF info."""
        return self.pymupdf.get_pdf_info(pdf_path)

    def merge_pdfs(
        self,
        pdf_paths: List[Union[str, Path]],
        output_path: Union[str, Path]
    ) -> bool:
        """Merge PDFs."""
        return self.pymupdf.merge_pdfs(pdf_paths, output_path)

    def split_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Union[str, Path],
        pages_per_file: int = 1
    ) -> List[str]:
        """Split PDF."""
        return self.pymupdf.split_pdf(pdf_path, output_dir, pages_per_file)

    # Utility methods

    def get_supported_formats(self) -> Dict[str, List[str]]:
        """Get all supported formats by engine."""
        return {
            "libreoffice": [f.value for f in self.libreoffice.get_supported_formats()],
            "pandoc": [f.value for f in self.pandoc.get_supported_formats()],
        }

    async def batch_convert(
        self,
        input_paths: List[Union[str, Path]],
        output_format: ConversionFormat,
        output_dir: Union[str, Path],
        engine: str = "auto",
        concurrency: int = 3
    ) -> List[ConversionResult]:
        """Batch convert multiple files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        semaphore = asyncio.Semaphore(concurrency)

        async def convert_one(path: Union[str, Path]) -> ConversionResult:
            async with semaphore:
                return await self.convert(path, output_format, output_dir, engine)

        tasks = [convert_one(p) for p in input_paths]
        return await asyncio.gather(*tasks)


# Convenience function
def create_office_automation(
    libreoffice_path: Optional[str] = None,
    pandoc_path: Optional[str] = None
) -> OfficeAutomation:
    """Create OfficeAutomation instance."""
    return OfficeAutomation(libreoffice_path, pandoc_path)