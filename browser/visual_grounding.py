"""
P17-T7: Visual Grounding

Visual element detection using OmniParser/Florence-2 for clickable element detection,
bounding box + label overlay, and action mapping.
"""

import asyncio
import base64
import io
import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image, ImageDraw, ImageFont
import numpy as np

try:
    import torch
    from transformers import AutoProcessor, AutoModelForCausalLM
    FLORENCE_AVAILABLE = True
except ImportError:
    FLORENCE_AVAILABLE = False

from playwright.async_api import Page, ElementHandle


@dataclass
class UIElement:
    """Represents a detected UI element."""
    id: str
    bbox: Tuple[float, float, float, float]  # x, y, width, height (normalized 0-1)
    label: str
    element_type: str  # button, link, input, text, image, etc.
    confidence: float
    text_content: str = ""
    attributes: Dict[str, str] = field(default_factory=dict)
    actionable: bool = True


@dataclass
class DetectionResult:
    """Result of visual grounding detection."""
    elements: List[UIElement]
    screenshot: bytes
    annotated_screenshot: Optional[bytes] = None
    page_width: int = 0
    page_height: int = 0


class VisualGrounding:
    """
    Visual grounding for web element detection.

    Supports:
    - Florence-2 for open-vocabulary detection
    - OmniParser for UI parsing
    - Playwright-based fallback using accessibility tree
    - Bounding box overlay and annotation
    - Action mapping (click, type, hover, etc.)
    """

    def __init__(
        self,
        model: str = "florence",
        device: str = "auto",
        confidence_threshold: float = 0.3,
        florence_model_id: str = "microsoft/Florence-2-base",
    ):
        """
        Initialize visual grounding.

        Args:
            model: Detection model ("florence", "omniparser", "playwright")
            device: Device to run on ("auto", "cpu", "cuda", "mps")
            confidence_threshold: Minimum confidence for detections
            florence_model_id: HuggingFace model ID for Florence-2
        """
        self.model_name = model
        self.confidence_threshold = confidence_threshold
        self.florence_model_id = florence_model_id
        self._device = self._resolve_device(device)
        self._florence_model = None
        self._florence_processor = None
        self._initialized = False

    def _resolve_device(self, device: str) -> str:
        """Resolve device string."""
        if device != "auto":
            return device
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    async def initialize(self):
        """Initialize the detection model."""
        if self._initialized:
            return

        if self.model_name == "florence" and FLORENCE_AVAILABLE:
            await self._init_florence()
        self._initialized = True

    async def _init_florence(self):
        """Initialize Florence-2 model."""
        self._florence_processor = AutoProcessor.from_pretrained(
            self.florence_model_id, trust_remote_code=True
        )
        self._florence_model = AutoModelForCausalLM.from_pretrained(
            self.florence_model_id, trust_remote_code=True
        ).to(self._device)
        self._florence_model.eval()

    async def detect_clickable(
        self,
        page: Page,
        prompt: str = "Detect all clickable elements",
    ) -> DetectionResult:
        """
        Detect clickable elements on a page.

        Args:
            page: Playwright page
            prompt: Detection prompt for Florence-2

        Returns:
            DetectionResult with elements and screenshots
        """
        await self.initialize()

        # Take screenshot
        screenshot_bytes = await page.screenshot(full_page=True, type="png")
        screenshot = Image.open(io.BytesIO(screenshot_bytes))
        width, height = screenshot.size

        # Detect elements based on model
        if self.model_name == "florence" and FLORENCE_AVAILABLE:
            elements = await self._detect_florence(screenshot, prompt, width, height)
        elif self.model_name == "omniparser":
            elements = await self._detect_omniparser(screenshot, width, height)
        else:
            elements = await self._detect_playwright(page, width, height)

        # Filter by confidence
        elements = [e for e in elements if e.confidence >= self.confidence_threshold]

        # Create annotated screenshot
        annotated = self._annotate_screenshot(screenshot, elements)

        return DetectionResult(
            elements=elements,
            screenshot=screenshot_bytes,
            annotated_screenshot=annotated,
            page_width=width,
            page_height=height,
        )

    async def _detect_florence(
        self,
        image: Image.Image,
        prompt: str,
        width: int,
        height: int,
    ) -> List[UIElement]:
        """Detect elements using Florence-2."""
        # Prepare inputs
        inputs = self._florence_processor(
            text=prompt, images=image, return_tensors="pt"
        ).to(self._device)

        # Generate
        with torch.no_grad():
            generated_ids = self._florence_model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
            )

        # Decode
        generated_text = self._florence_processor.batch_decode(
            generated_ids, skip_special_tokens=False
        )[0]

        # Parse Florence-2 output
        parsed = self._florence_processor.post_process_generation(
            generated_text, task="<OD>", image_size=(width, height)
        )

        elements = []
        if "<OD>" in parsed:
            od_result = parsed["<OD>"]
            for i, (bbox, label) in enumerate(zip(od_result["bboxes"], od_result["labels"])):
                # Convert bbox from [x1, y1, x2, y2] to normalized [x, y, w, h]
                x1, y1, x2, y2 = bbox
                norm_bbox = (
                    x1 / width,
                    y1 / height,
                    (x2 - x1) / width,
                    (y2 - y1) / height,
                )
                elements.append(UIElement(
                    id=str(uuid.uuid4()),
                    bbox=norm_bbox,
                    label=label,
                    element_type=self._classify_element_type(label),
                    confidence=0.9,  # Florence doesn't give confidence scores
                    text_content=label,
                ))

        return elements

    async def _detect_omniparser(
        self,
        image: Image.Image,
        width: int,
        height: int,
    ) -> List[UIElement]:
        """Detect elements using OmniParser (placeholder - would need actual implementation)."""
        # OmniParser would be integrated here
        # For now, fall back to Playwright
        return await self._detect_playwright_from_image(image, width, height)

    async def _detect_playwright(self, page: Page, width: int, height: int) -> List[UIElement]:
        """Detect elements using Playwright's accessibility tree."""
        # Get all potentially clickable elements
        elements = await page.evaluate("""() => {
            const elements = [];
            const clickableSelectors = [
                'a[href]', 'button', 'input', 'select', 'textarea',
                '[role="button"]', '[role="link"]', '[role="menuitem"]',
                '[role="tab"]', '[role="checkbox"]', '[role="radio"]',
                '[role="switch"]', '[role="textbox"]', '[role="searchbox"]',
                '[onclick]', '[onmousedown]', '[onmouseup]',
                '.btn', '.button', '.link', '[tabindex="0"]'
            ];

            const allElements = document.querySelectorAll(clickableSelectors.join(', '));

            allElements.forEach((el, index) => {
                const rect = el.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0) {
                    const style = window.getComputedStyle(el);
                    if (style.visibility !== 'hidden' && style.display !== 'none' && style.opacity !== '0') {
                        elements.push({
                            index,
                            tag: el.tagName.toLowerCase(),
                            id: el.id,
                            class: el.className,
                            text: el.innerText.trim().substring(0, 100),
                            href: el.href || '',
                            type: el.type || '',
                            role: el.getAttribute('role') || '',
                            ariaLabel: el.getAttribute('aria-label') || '',
                            rect: {
                                x: rect.x,
                                y: rect.y,
                                width: rect.width,
                                height: rect.height,
                            }
                        });
                    }
                }
            });
            return elements;
        }""")

        ui_elements = []
        for el in elements:
            rect = el["rect"]
            norm_bbox = (
                rect["x"] / width,
                rect["y"] / height,
                rect["width"] / width,
                rect["height"] / height,
            )

            # Determine element type
            el_type = self._classify_element_type(
                el["tag"], el["role"], el["type"], el["class"]
            )

            # Generate label
            label = self._generate_label(el)

            ui_elements.append(UIElement(
                id=str(uuid.uuid4()),
                bbox=norm_bbox,
                label=label,
                element_type=el_type,
                confidence=0.8,
                text_content=el["text"],
                attributes={
                    "tag": el["tag"],
                    "id": el["id"],
                    "class": el["class"],
                    "href": el["href"],
                    "role": el["role"],
                    "aria_label": el["ariaLabel"],
                },
            ))

        return ui_elements

    async def _detect_playwright_from_image(
        self,
        image: Image.Image,
        width: int,
        height: int,
    ) -> List[UIElement]:
        """Fallback detection from image only (without page context)."""
        # This would need OCR or pure vision model
        return []

    def _classify_element_type(
        self,
        tag: str,
        role: str = "",
        input_type: str = "",
        class_name: str = "",
    ) -> str:
        """Classify element type from attributes."""
        tag = tag.lower()
        role = role.lower()
        input_type = input_type.lower()
        class_name = class_name.lower()

        if tag == "a" or role == "link":
            return "link"
        elif tag == "button" or role == "button" or "btn" in class_name:
            return "button"
        elif tag == "input":
            if input_type in ("checkbox", "radio"):
                return input_type
            elif input_type in ("submit", "button", "image"):
                return "button"
            else:
                return "input"
        elif tag == "select":
            return "select"
        elif tag == "textarea":
            return "textarea"
        elif role in ("menuitem", "tab", "checkbox", "radio", "switch"):
            return role
        elif "menu" in class_name:
            return "menu"
        elif "tab" in class_name:
            return "tab"
        else:
            return "element"

    def _generate_label(self, el: Dict) -> str:
        """Generate a descriptive label for an element."""
        parts = []

        if el["ariaLabel"]:
            parts.append(el["ariaLabel"])
        elif el["text"]:
            parts.append(el["text"])
        elif el["href"]:
            parts.append(el["href"])
        else:
            parts.append(el["tag"])

        if el["id"]:
            parts.append(f"#{el['id']}")
        if el["role"]:
            parts.append(f"[{el['role']}]")

        return " ".join(parts)

    def _annotate_screenshot(
        self,
        image: Image.Image,
        elements: List[UIElement],
    ) -> bytes:
        """Create annotated screenshot with bounding boxes and labels."""
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)

        # Try to load a font
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        except Exception:
            font = ImageFont.load_default()

        width, height = image.size

        for i, element in enumerate(elements):
            x, y, w, h = element.bbox
            # Convert normalized to pixel coordinates
            px = x * width
            py = y * height
            pw = w * width
            ph = h * height

            # Draw bounding box
            color = self._get_element_color(element.element_type)
            draw.rectangle([px, py, px + pw, py + ph], outline=color, width=2)

            # Draw label background
            label_text = f"{i}: {element.label}"
            bbox = draw.textbbox((0, 0), label_text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]

            label_x = px
            label_y = max(0, py - text_height - 4)

            draw.rectangle(
                [label_x, label_y, label_x + text_width + 4, label_y + text_height + 4],
                fill=color,
            )
            draw.text((label_x + 2, label_y + 2), label_text, fill="white", font=font)

        # Save to bytes
        output = io.BytesIO()
        annotated.save(output, format="PNG")
        return output.getvalue()

    def _get_element_color(self, element_type: str) -> Tuple[int, int, int]:
        """Get color for element type."""
        colors = {
            "button": (255, 0, 0),
            "link": (0, 0, 255),
            "input": (0, 255, 0),
            "select": (255, 165, 0),
            "textarea": (0, 255, 255),
            "checkbox": (255, 0, 255),
            "radio": (255, 255, 0),
            "menu": (128, 0, 128),
            "tab": (0, 128, 128),
            "element": (128, 128, 128),
        }
        return colors.get(element_type, (128, 128, 128))

    def overlay(
        self,
        screenshot: Union[bytes, Image.Image],
        elements: List[UIElement],
    ) -> bytes:
        """Overlay bounding boxes on a screenshot."""
        if isinstance(screenshot, bytes):
            image = Image.open(io.BytesIO(screenshot))
        else:
            image = screenshot
        return self._annotate_screenshot(image, elements)

    # ==================== Action Mapping ====================

    async def click_element(self, page: Page, element: UIElement) -> bool:
        """Click an element using its bounding box."""
        width = element.bbox[2] * await page.evaluate("window.innerWidth")
        height = element.bbox[3] * await page.evaluate("window.innerHeight")
        x = element.bbox[0] * await page.evaluate("window.innerWidth")
        y = element.bbox[1] * await page.evaluate("window.innerHeight")

        # Click at center
        await page.mouse.click(x + width / 2, y + height / 2)
        return True

    async def hover_element(self, page: Page, element: UIElement) -> bool:
        """Hover over an element."""
        width = element.bbox[2] * await page.evaluate("window.innerWidth")
        height = element.bbox[3] * await page.evaluate("window.innerHeight")
        x = element.bbox[0] * await page.evaluate("window.innerWidth")
        y = element.bbox[1] * await page.evaluate("window.innerHeight")

        await page.mouse.move(x + width / 2, y + height / 2)
        return True

    async def type_element(self, page: Page, element: UIElement, text: str) -> bool:
        """Type into an element."""
        await self.click_element(page, element)
        await page.keyboard.type(text)
        return True

    async def get_element_at_point(
        self,
        page: Page,
        x: float,
        y: float,
    ) -> Optional[UIElement]:
        """Get element at specific point using hit testing."""
        result = await page.evaluate(f"""({x}, {y}) => {{
            const el = document.elementFromPoint({x}, {y});
            if (!el) return null;
            const rect = el.getBoundingClientRect();
            return {{
                tag: el.tagName.toLowerCase(),
                id: el.id,
                class: el.className,
                text: el.innerText.trim().substring(0, 100),
                href: el.href || '',
                type: el.type || '',
                role: el.getAttribute('role') || '',
                ariaLabel: el.getAttribute('aria-label') || '',
                rect: {{ x: rect.x, y: rect.y, width: rect.width, height: rect.height }},
            }};
        }}""")

        if not result:
            return None

        viewport = await page.viewport_size()
        width = viewport["width"] if viewport else 1920
        height = viewport["height"] if viewport else 1080

        rect = result["rect"]
        norm_bbox = (
            rect["x"] / width,
            rect["y"] / height,
            rect["width"] / width,
            rect["height"] / height,
        )

        return UIElement(
            id=str(uuid.uuid4()),
            bbox=norm_bbox,
            label=self._generate_label(result),
            element_type=self._classify_element_type(
                result["tag"], result["role"], result["type"], result["class"]
            ),
            confidence=0.9,
            text_content=result["text"],
            attributes=result,
        )

    def export_elements_json(self, elements: List[UIElement]) -> str:
        """Export elements as JSON."""
        return json.dumps([
            {
                "id": e.id,
                "bbox": e.bbox,
                "label": e.label,
                "type": e.element_type,
                "confidence": e.confidence,
                "text": e.text_content,
                "attributes": e.attributes,
            }
            for e in elements
        ], indent=2)


# ==================== High-level API ====================

async def detect_clickable_elements(
    page: Page,
    model: str = "playwright",
    confidence: float = 0.3,
) -> DetectionResult:
    """
    Convenience function to detect clickable elements.

    Args:
        page: Playwright page
        model: Detection model
        confidence: Confidence threshold

    Returns:
        DetectionResult
    """
    grounding = VisualGrounding(model=model, confidence_threshold=confidence)
    return await grounding.detect_clickable(page)


async def annotate_page(
    page: Page,
    output_path: str,
    model: str = "playwright",
) -> DetectionResult:
    """
    Detect elements and save annotated screenshot.

    Args:
        page: Playwright page
        output_path: Path to save annotated screenshot
        model: Detection model

    Returns:
        DetectionResult
    """
    grounding = VisualGrounding(model=model)
    result = await grounding.detect_clickable(page)

    if result.annotated_screenshot:
        with open(output_path, "wb") as f:
            f.write(result.annotated_screenshot)

    return result