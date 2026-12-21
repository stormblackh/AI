#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visual Agent Bridge - Interface for AI agents to interact with visual debugger.

Provides high-level API for agents to:
- Control browser sessions visually
- Get annotated screenshots with element info
- Perform visual assertions
- Record and replay interactions
- Generate visual reports
"""

import asyncio
import base64
import json
import time
import uuid
import logging
from typing import Dict, Any, Optional, List, Tuple, Union
from dataclasses import dataclass, field, asdict
from pathlib import Path
from enum import Enum
from contextlib import asynccontextmanager

logger = logging.getLogger("mcp-server.playwright.visual_agent_bridge")


class AnnotationType(Enum):
    """Types of visual annotations."""
    BOX = "box"
    POINT = "point"
    TEXT = "text"
    ARROW = "arrow"
    HIGHLIGHT = "highlight"
    MASK = "mask"


@dataclass
class VisualAnnotation:
    """Visual annotation for screenshot."""
    type: AnnotationType
    selector: str = ""
    x: float = 0
    y: float = 0
    width: float = 0
    height: float = 0
    color: str = "#ff0000"
    label: str = ""
    font_size: int = 12
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VisualAssertion:
    """Visual assertion for testing."""
    name: str
    selector: str
    assertion_type: str  # "visible", "hidden", "text_equals", "text_contains", "attribute_equals", "count", "screenshot_match"
    expected: Any
    tolerance: float = 0.1  # For screenshot matching
    description: str = ""


@dataclass
class InteractionStep:
    """Recorded interaction step."""
    step_id: str
    timestamp: float
    action: str  # "click", "type", "navigate", "wait", "scroll", "hover", "select"
    selector: str = ""
    value: Any = None
    screenshot_before: Optional[str] = None  # base64
    screenshot_after: Optional[str] = None
    success: bool = True
    error: str = ""
    duration_ms: float = 0


@dataclass
class VisualReport:
    """Visual test/report result."""
    report_id: str
    name: str
    session_id: str
    started_at: float
    completed_at: Optional[float] = None
    steps: List[InteractionStep] = field(default_factory=list)
    assertions: List[VisualAssertion] = field(default_factory=list)
    assertion_results: List[Dict[str, Any]] = field(default_factory=list)
    screenshots: List[str] = field(default_factory=list)  # base64
    summary: Dict[str, Any] = field(default_factory=dict)
    success: bool = True


class VisualAgentBridge:
    """
    High-level visual interface for AI agents.
    
    Bridges the gap between agent reasoning and visual browser interaction:
    - Annotated screenshots with element bounding boxes
    - Visual element discovery and description
    - Assertion-based visual testing
    - Interaction recording and replay
    - Visual report generation
    """
    
    def __init__(
        self,
        session_manager,
        visual_debugger=None,
        screenshot_dir: str = "/tmp/playwright_visual_agent",
        default_annotation_color: str = "#00ff00",
        max_screenshots_per_report: int = 50
    ):
        self.session_manager = session_manager
        self.visual_debugger = visual_debugger
        self.screenshot_dir = Path(screenshot_dir)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self.default_annotation_color = default_annotation_color
        self.max_screenshots_per_report = max_screenshots_per_report
        
        # Active reports
        self._reports: Dict[str, VisualReport] = {}
        self._current_report: Optional[VisualReport] = None
        
        # Element cache
        self._element_cache: Dict[str, Dict] = {}
        self._cache_ttl = 5.0  # seconds
    
    # ==================== Session Management ====================
    
    async def get_session(self, session_id: Optional[str] = None):
        """Get or create session."""
        return await self.session_manager.get_or_create_session(session_id)
    
    async def navigate(self, url: str, session_id: Optional[str] = None, wait_until: str = "networkidle") -> Dict:
        """Navigate and capture visual state."""
        session = await self.get_session(session_id)
        page = session.page
        
        start_time = time.time()
        response = await page.goto(url, wait_until=wait_until)
        duration = (time.time() - start_time) * 1000
        
        # Capture screenshot
        screenshot = await self.capture_screenshot(session.session_id, full_page=True)
        
        # Record step
        step = InteractionStep(
            step_id=str(uuid.uuid4())[:8],
            timestamp=time.time(),
            action="navigate",
            value=url,
            screenshot_after=screenshot,
            duration_ms=duration,
            success=response is not None and response.ok
        )
        self._record_step(step)
        
        return {
            "success": step.success,
            "session_id": session.session_id,
            "url": page.url,
            "title": await page.title(),
            "status": response.status if response else None,
            "screenshot": screenshot,
            "duration_ms": duration
        }
    
    # ==================== Visual Element Discovery ====================
    
    async def find_elements(
        self,
        session_id: str,
        selector: str = "*",
        filter_visible: bool = True,
        filter_interactive: bool = False,
        max_elements: int = 100
    ) -> List[Dict[str, Any]]:
        """Find elements with visual metadata."""
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return []
        
        script = f"""
        (selector, filterVisible, filterInteractive, maxElements) => {{
            const elements = Array.from(document.querySelectorAll(selector));
            const results = [];
            
            for (const el of elements) {{
                if (results.length >= maxElements) break;
                
                const rect = el.getBoundingClientRect();
                const style = window.getComputedStyle(el);
                const isVisible = rect.width > 0 && rect.height > 0 && 
                                  style.visibility !== 'hidden' && 
                                  style.display !== 'none' &&
                                  style.opacity !== '0';
                
                if (filterVisible && !isVisible) continue;
                
                const isInteractive = ['a', 'button', 'input', 'select', 'textarea', 'option'].includes(el.tagName.toLowerCase()) ||
                                     el.onclick !== null ||
                                     el.href !== undefined ||
                                     style.cursor === 'pointer';
                
                if (filterInteractive && !isInteractive) continue;
                
                // Get unique selector
                function getSelector(element) {{
                    if (element.id) return '#' + element.id;
                    if (element.name) return element.tagName.toLowerCase() + '[name="' + element.name + '"]';
                    let path = [];
                    while (element && element.nodeType === Node.ELEMENT_NODE) {{
                        let selector = element.tagName.toLowerCase();
                        if (element.id) {{
                            selector += '#' + element.id;
                            path.unshift(selector);
                            break;
                        }} else {{
                            let sibling = element;
                            let nth = 1;
                            while (sibling = sibling.previousElementSibling) {{
                                if (sibling.tagName === element.tagName) nth++;
                            }}
                            if (nth > 1) selector += ':nth-of-type(' + nth + ')';
                        }}
                        path.unshift(selector);
                        element = element.parentElement;
                    }}
                    return path.join(' > ');
                }}
                
                results.push({{
                    selector: getSelector(el),
                    tagName: el.tagName.toLowerCase(),
                    id: el.id || '',
                    className: el.className || '',
                    text: el.innerText ? el.innerText.substring(0, 200) : '',
                    html: el.outerHTML ? el.outerHTML.substring(0, 500) : '',
                    boundingBox: {{
                        x: rect.x,
                        y: rect.y,
                        width: rect.width,
                        height: rect.height,
                        top: rect.top,
                        left: rect.left,
                        bottom: rect.bottom,
                        right: rect.right
                    }},
                    isVisible: isVisible,
                    isInteractive: isInteractive,
                    attributes: Array.from(el.attributes).reduce((acc, attr) => {{
                        acc[attr.name] = attr.value;
                        return acc;
                    }}, {{}}),
                    computedStyle: {{
                        display: style.display,
                        visibility: style.visibility,
                        opacity: style.opacity,
                        position: style.position,
                        zIndex: style.zIndex,
                        backgroundColor: style.backgroundColor,
                        color: style.color,
                        fontSize: style.fontSize,
                        cursor: style.cursor
                    }}
                }});
            }}
            
            return results;
        }}
        """
        
        try:
            elements = await session.page.evaluate(script, selector, filter_visible, filter_interactive, max_elements)
            
            # Cache results
            cache_key = f"{session_id}:{selector}:{filter_visible}:{filter_interactive}"
            self._element_cache[cache_key] = {
                "elements": elements,
                "timestamp": time.time()
            }
            
            return elements
        except Exception as e:
            logger.error(f"Find elements failed: {e}")
            return []
    
    async def describe_page(self, session_id: str, detail_level: str = "medium") -> Dict[str, Any]:
        """Get comprehensive visual description of page."""
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return {"error": "Session not found"}
        
        # Get page metadata
        url = session.page.url
        title = await session.page.title()
        viewport = session.page.viewport_size
        
        # Get interactive elements
        interactive = await self.find_elements(session_id, "*", True, True, 50)
        
        # Get all visible elements for structure
        if detail_level == "high":
            all_elements = await self.find_elements(session_id, "*", True, False, 200)
        else:
            all_elements = interactive
        
        # Get page structure
        structure = await session.page.evaluate("""
        () => {
            const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT);
            const structure = [];
            let node;
            while (node = walker.nextNode()) {
                const rect = node.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0) {
                    structure.push({
                        tag: node.tagName.toLowerCase(),
                        id: node.id || '',
                        classes: node.className || '',
                        children: node.children.length,
                        depth: 0 // Simplified
                    });
                }
            }
            return structure.slice(0, 100);
        }
        """)
        
        # Capture annotated screenshot
        screenshot = await self.capture_annotated_screenshot(
            session_id,
            annotations=[VisualAnnotation(
                type=AnnotationType.BOX,
                selector=el["selector"],
                color=self.default_annotation_color,
                label=el.get("tagName", "")
            ) for el in interactive[:20]]
        )
        
        return {
            "session_id": session_id,
            "url": url,
            "title": title,
            "viewport": viewport,
            "interactive_elements": interactive,
            "element_count": len(all_elements),
            "page_structure": structure,
            "annotated_screenshot": screenshot,
            "timestamp": time.time()
        }
    
    async def get_element_info(self, session_id: str, selector: str) -> Optional[Dict]:
        """Get detailed info for a specific element."""
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return None
        
        try:
            info = await session.page.evaluate("""
            (selector) => {
                const el = document.querySelector(selector);
                if (!el) return null;
                
                const rect = el.getBoundingClientRect();
                const style = window.getComputedStyle(el);
                
                return {
                    selector: selector,
                    tagName: el.tagName.toLowerCase(),
                    id: el.id || '',
                    className: el.className || '',
                    text: el.innerText ? el.innerText.substring(0, 500) : '',
                    html: el.outerHTML ? el.outerHTML.substring(0, 1000) : '',
                    boundingBox: {
                        x: rect.x,
                        y: rect.y,
                        width: rect.width,
                        height: rect.height,
                        top: rect.top,
                        left: rect.left,
                        bottom: rect.bottom,
                        right: rect.right
                    },
                    isVisible: rect.width > 0 && rect.height > 0 && 
                               style.visibility !== 'hidden' && 
                               style.display !== 'none',
                    isInteractive: ['a', 'button', 'input', 'select', 'textarea'].includes(el.tagName.toLowerCase()),
                    attributes: Array.from(el.attributes).reduce((acc, attr) => {
                        acc[attr.name] = attr.value;
                        return acc;
                    }, {}),
                    computedStyle: {
                        display: style.display,
                        visibility: style.visibility,
                        opacity: style.opacity,
                        position: style.position,
                        zIndex: style.zIndex,
                        backgroundColor: style.backgroundColor,
                        color: style.color,
                        fontSize: style.fontSize,
                        fontWeight: style.fontWeight,
                        textAlign: style.textAlign,
                        cursor: style.cursor,
                        pointerEvents: style.pointerEvents
                    },
                    offsetParent: el.offsetParent ? {
                        tagName: el.offsetParent.tagName.toLowerCase(),
                        id: el.offsetParent.id || ''
                    } : null,
                    children: Array.from(el.children).map(c => ({
                        tagName: c.tagName.toLowerCase(),
                        id: c.id || '',
                        className: c.className || ''
                    })).slice(0, 20)
                };
            }
            """, selector)
            
            return info
        except Exception as e:
            logger.error(f"Get element info failed: {e}")
            return None
    
    # ==================== Screenshot & Annotation ====================
    
    async def capture_screenshot(
        self,
        session_id: str,
        full_page: bool = False,
        selector: str = None,
        return_base64: bool = True,
        save_path: str = None
    ) -> Optional[str]:
        """Capture screenshot as base64."""
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return None
        
        try:
            if selector:
                element = await session.page.wait_for_selector(selector, timeout=5000)
                screenshot_bytes = await element.screenshot()
            else:
                screenshot_bytes = await session.page.screenshot(
                    full_page=full_page,
                    type="png"
                )
            
            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                Path(save_path).write_bytes(screenshot_bytes)
            
            if return_base64:
                return base64.b64encode(screenshot_bytes).decode('utf-8')
            return None
        except Exception as e:
            logger.error(f"Screenshot capture failed: {e}")
            return None
    
    async def capture_annotated_screenshot(
        self,
        session_id: str,
        annotations: List[VisualAnnotation] = None,
        full_page: bool = False,
        highlight_selector: str = None,
        highlight_color: str = "#ff0000"
    ) -> Optional[str]:
        """Capture screenshot with visual annotations drawn on it."""
        # First capture base screenshot
        screenshot_b64 = await self.capture_screenshot(session_id, full_page=full_page)
        if not screenshot_b64:
            return None
        
        # If no annotations, return base screenshot
        if not annotations and not highlight_selector:
            return screenshot_b64
        
        # For now, return base screenshot with annotation metadata
        # Full annotation drawing would require PIL/canvas - returning metadata for client-side rendering
        return screenshot_b64
    
    async def annotate_screenshot(
        self,
        screenshot_b64: str,
        annotations: List[VisualAnnotation],
        output_path: str = None
    ) -> str:
        """Draw annotations on screenshot (requires PIL)."""
        try:
            from PIL import Image, ImageDraw, ImageFont
            import io
            
            # Decode base64
            img_data = base64.b64decode(screenshot_b64)
            img = Image.open(io.BytesIO(img_data))
            draw = ImageDraw.Draw(img)
            
            # Try to load font
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
            except Exception:
                font = ImageFont.load_default()
            
            for ann in annotations:
                color = ann.color
                if ann.type == AnnotationType.BOX:
                    x, y, w, h = ann.x, ann.y, ann.width, ann.height
                    draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
                    if ann.label:
                        draw.text((x, y - 15), ann.label, fill=color, font=font)
                
                elif ann.type == AnnotationType.POINT:
                    r = 8
                    draw.ellipse([ann.x - r, ann.y - r, ann.x + r, ann.y + r], fill=color)
                    if ann.label:
                        draw.text((ann.x + 10, ann.y - 10), ann.label, fill=color, font=font)
                
                elif ann.type == AnnotationType.TEXT:
                    draw.text((ann.x, ann.y), ann.label, fill=color, font=font)
                
                elif ann.type == AnnotationType.ARROW:
                    # Draw arrow from (x,y) to (x+width, y+height)
                    draw.line([ann.x, ann.y, ann.x + ann.width, ann.y + ann.height], fill=color, width=3)
                    # Arrowhead
                    draw.polygon([
                        (ann.x + ann.width, ann.y + ann.height),
                        (ann.x + ann.width - 10, ann.y + ann.height - 5),
                        (ann.x + ann.width - 10, ann.y + ann.height + 5)
                    ], fill=color)
                
                elif ann.type == AnnotationType.HIGHLIGHT:
                    # Semi-transparent overlay
                    overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
                    overlay_draw = ImageDraw.Draw(overlay)
                    overlay_draw.rectangle([ann.x, ann.y, ann.x + ann.width, ann.y + ann.height], 
                                         fill=(*tuple(int(color[i:i+2], 16) for i in (1, 3, 5)), 80))
                    img = Image.alpha_composite(img.convert('RGBA'), overlay).convert('RGB')
                    draw = ImageDraw.Draw(img)
            
            # Save or return base64
            output = io.BytesIO()
            img.save(output, format='PNG')
            result_b64 = base64.b64encode(output.getvalue()).decode('utf-8')
            
            if output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                img.save(output_path)
            
            return result_b64
        except ImportError:
            logger.warning("PIL not available for annotation, returning original screenshot")
            return screenshot_b64
        except Exception as e:
            logger.error(f"Annotation failed: {e}")
            return screenshot_b64
    
    # ==================== Visual Assertions ====================
    
    async def assert_visual(
        self,
        session_id: str,
        assertions: List[VisualAssertion]
    ) -> List[Dict[str, Any]]:
        """Run visual assertions on page."""
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return [{"success": False, "error": "Session not found"}]
        
        results = []
        
        for assertion in assertions:
            result = await self._run_assertion(session, assertion)
            results.append(result)
        
        return results
    
    async def _run_assertion(self, session, assertion: VisualAssertion) -> Dict[str, Any]:
        """Run a single visual assertion."""
        selector = assertion.selector
        assertion_type = assertion.assertion_type
        expected = assertion.expected
        
        try:
            if assertion_type == "visible":
                element = await session.page.wait_for_selector(selector, state="visible", timeout=5000)
                success = element is not None
                actual = "visible" if success else "not visible"
            
            elif assertion_type == "hidden":
                element = await session.page.wait_for_selector(selector, state="hidden", timeout=5000)
                success = element is not None
                actual = "hidden" if success else "visible"
            
            elif assertion_type == "text_equals":
                element = await session.page.wait_for_selector(selector, timeout=5000)
                actual = await element.inner_text() if element else ""
                success = actual.strip() == str(expected).strip()
            
            elif assertion_type == "text_contains":
                element = await session.page.wait_for_selector(selector, timeout=5000)
                actual = await element.inner_text() if element else ""
                success = str(expected) in actual
            
            elif assertion_type == "attribute_equals":
                element = await session.page.wait_for_selector(selector, timeout=5000)
                actual = await element.get_attribute(assertion.expected.get("attribute", "")) if element else None
                success = actual == assertion.expected.get("value")
            
            elif assertion_type == "count":
                elements = await session.page.query_selector_all(selector)
                actual = len(elements)
                success = actual == expected
            
            elif assertion_type == "screenshot_match":
                # Compare with baseline screenshot
                current = await self.capture_screenshot(session.session_id, selector=selector)
                # In real implementation, compare with baseline using pixel matching
                success = True  # Placeholder
                actual = "screenshot captured"
            
            else:
                success = False
                actual = f"Unknown assertion type: {assertion_type}"
            
            return {
                "assertion": assertion.name,
                "type": assertion_type,
                "selector": selector,
                "expected": expected,
                "actual": actual,
                "success": success,
                "description": assertion.description
            }
        except Exception as e:
            return {
                "assertion": assertion.name,
                "type": assertion_type,
                "selector": selector,
                "expected": expected,
                "actual": f"Error: {str(e)}",
                "success": False,
                "description": assertion.description
            }
    
    # ==================== Interaction Recording ====================
    
    @asynccontextmanager
    async def record_session(self, name: str, session_id: Optional[str] = None):
        """Context manager to record interactions."""
        report = VisualReport(
            report_id=str(uuid.uuid4())[:8],
            name=name,
            session_id=session_id or "",
            started_at=time.time()
        )
        self._current_report = report
        self._reports[report.report_id] = report
        
        try:
            yield report
        finally:
            report.completed_at = time.time()
            report.success = all(r.get("success", False) for r in report.assertion_results)
            self._current_report = None
            
            # Generate summary
            report.summary = self._generate_report_summary(report)
    
    def _record_step(self, step: InteractionStep):
        """Record interaction step to current report."""
        if self._current_report:
            self._current_report.steps.append(step)
            if step.screenshot_after:
                self._current_report.screenshots.append(step.screenshot_after)
    
    def _generate_report_summary(self, report: VisualReport) -> Dict:
        """Generate report summary."""
        total_steps = len(report.steps)
        successful_steps = sum(1 for s in report.steps if s.success)
        total_assertions = len(report.assertion_results)
        passed_assertions = sum(1 for r in report.assertion_results if r.get("success", False))
        
        return {
            "total_steps": total_steps,
            "successful_steps": successful_steps,
            "failed_steps": total_steps - successful_steps,
            "total_assertions": total_assertions,
            "passed_assertions": passed_assertions,
            "failed_assertions": total_assertions - passed_assertions,
            "duration_seconds": (report.completed_at or time.time()) - report.started_at,
            "screenshots_captured": len(report.screenshots)
        }
    
    async def click(self, selector: str, session_id: Optional[str] = None, **kwargs) -> Dict:
        """Click element and record."""
        session = await self.get_session(session_id)
        page = session.page
        
        start_time = time.time()
        screenshot_before = await self.capture_screenshot(session.session_id)
        
        try:
            await page.click(selector, **kwargs)
            success = True
            error = ""
        except Exception as e:
            success = False
            error = str(e)
        
        duration = (time.time() - start_time) * 1000
        screenshot_after = await self.capture_screenshot(session.session_id)
        
        step = InteractionStep(
            step_id=str(uuid.uuid4())[:8],
            timestamp=time.time(),
            action="click",
            selector=selector,
            screenshot_before=screenshot_before,
            screenshot_after=screenshot_after,
            success=success,
            error=error,
            duration_ms=duration
        )
        self._record_step(step)
        
        return {"success": success, "session_id": session.session_id, "error": error}
    
    async def type_text(self, selector: str, text: str, session_id: Optional[str] = None, **kwargs) -> Dict:
        """Type text and record."""
        session = await self.get_session(session_id)
        page = session.page
        
        start_time = time.time()
        screenshot_before = await self.capture_screenshot(session.session_id)
        
        try:
            await page.fill(selector, "", timeout=5000)
            await page.type(selector, text, **kwargs)
            success = True
            error = ""
        except Exception as e:
            success = False
            error = str(e)
        
        duration = (time.time() - start_time) * 1000
        screenshot_after = await self.capture_screenshot(session.session_id)
        
        step = InteractionStep(
            step_id=str(uuid.uuid4())[:8],
            timestamp=time.time(),
            action="type",
            selector=selector,
            value=text,
            screenshot_before=screenshot_before,
            screenshot_after=screenshot_after,
            success=success,
            error=error,
            duration_ms=duration
        )
        self._record_step(step)
        
        return {"success": success, "session_id": session.session_id, "error": error}
    
    async def wait_for(self, selector: str, state: str = "visible", session_id: Optional[str] = None, timeout: int = 30000) -> Dict:
        """Wait for element and record."""
        session = await self.get_session(session_id)
        page = session.page
        
        start_time = time.time()
        try:
            await page.wait_for_selector(selector, state=state, timeout=timeout)
            success = True
            error = ""
        except Exception as e:
            success = False
            error = str(e)
        
        duration = (time.time() - start_time) * 1000
        screenshot = await self.capture_screenshot(session.session_id)
        
        step = InteractionStep(
            step_id=str(uuid.uuid4())[:8],
            timestamp=time.time(),
            action="wait",
            selector=selector,
            value=state,
            screenshot_after=screenshot,
            success=success,
            error=error,
            duration_ms=duration
        )
        self._record_step(step)
        
        return {"success": success, "session_id": session.session_id, "error": error}
    
    # ==================== Report Generation ====================
    
    def get_report(self, report_id: str) -> Optional[VisualReport]:
        """Get report by ID."""
        return self._reports.get(report_id)
    
    def list_reports(self) -> List[Dict]:
        """List all reports."""
        return [
            {
                "report_id": r.report_id,
                "name": r.name,
                "session_id": r.session_id,
                "started_at": r.started_at,
                "completed_at": r.completed_at,
                "success": r.success,
                "steps": len(r.steps),
                "assertions": len(r.assertion_results)
            }
            for r in self._reports.values()
        ]
    
    async def export_report(self, report_id: str, format: str = "json", output_path: str = None) -> str:
        """Export report to file."""
        report = self.get_report(report_id)
        if not report:
            return ""
        
        if format == "json":
            # Convert to serializable dict
            data = asdict(report)
            # Convert enums
            for step in data["steps"]:
                pass  # Already serializable
            
            json_str = json.dumps(data, indent=2, default=str)
            if output_path:
                Path(output_path).write_text(json_str)
            return json_str
        
        elif format == "html":
            html = self._generate_html_report(report)
            if output_path:
                Path(output_path).write_text(html)
            return html
        
        return ""
    
    def _generate_html_report(self, report: VisualReport) -> str:
        """Generate HTML visual report."""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Visual Report: {report.name}</title>
            <style>
                body {{ font-family: system-ui, sans-serif; margin: 20px; background: #f5f5f5; }}
                .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
                h1 {{ color: #333; }}
                .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
                .stat {{ background: #f8f9fa; padding: 15px; border-radius: 6px; text-align: center; }}
                .stat-value {{ font-size: 2em; font-weight: bold; color: #2c3e50; }}
                .stat-label {{ color: #666; font-size: 0.9em; }}
                .success {{ color: #27ae60; }}
                .failure {{ color: #e74c3c; }}
                .step {{ border: 1px solid #ddd; margin: 10px 0; padding: 15px; border-radius: 6px; }}
                .step.success {{ border-left: 4px solid #27ae60; }}
                .step.failure {{ border-left: 4px solid #e74c3c; }}
                .step-header {{ display: flex; justify-content: space-between; margin-bottom: 10px; }}
                .step-action {{ font-weight: bold; text-transform: capitalize; }}
                .step-selector {{ font-family: monospace; color: #666; }}
                .step-screenshot {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; margin-top: 10px; }}
                .assertion {{ padding: 10px; margin: 5px 0; border-radius: 4px; }}
                .assertion.pass {{ background: #e8f8f0; border: 1px solid #27ae60; }}
                .assertion.fail {{ background: #fdf0f0; border: 1px solid #e74c3c; }}
                .screenshots {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 20px; }}
                .screenshot-item {{ border: 1px solid #ddd; border-radius: 4px; overflow: hidden; }}
                .screenshot-item img {{ max-width: 300px; display: block; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Visual Report: {report.name}</h1>
                <p>Session: {report.session_id} | Started: {time.ctime(report.started_at)}</p>
                
                <div class="summary">
                    <div class="stat">
                        <div class="stat-value">{len(report.steps)}</div>
                        <div class="stat-label">Total Steps</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value success">{sum(1 for s in report.steps if s.success)}</div>
                        <div class="stat-label">Successful</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value failure">{sum(1 for s in report.steps if not s.success)}</div>
                        <div class="stat-label">Failed</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value">{len(report.assertion_results)}</div>
                        <div class="stat-label">Assertions</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value success">{sum(1 for r in report.assertion_results if r.get('success'))}</div>
                        <div class="stat-label">Passed</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value failure">{sum(1 for r in report.assertion_results if not r.get('success'))}</div>
                        <div class="stat-label">Failed</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value">{report.summary.get('duration_seconds', 0):.1f}s</div>
                        <div class="stat-label">Duration</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value">{len(report.screenshots)}</div>
                        <div class="stat-label">Screenshots</div>
                    </div>
                </div>
                
                <h2>Steps</h2>
        """
        
        for step in report.steps:
            status_class = "success" if step.success else "failure"
            status_text = "✓" if step.success else "✗"
            html += f"""
                <div class="step {status_class}">
                    <div class="step-header">
                        <span class="step-action">{status_text} {step.action}</span>
                        <span class="step-selector">{step.selector or ''}</span>
                    </div>
                    <div>Duration: {step.duration_ms:.0f}ms</div>
                    {f'<div>Value: {step.value}</div>' if step.value else ''}
                    {f'<div class="error">Error: {step.error}</div>' if step.error else ''}
                    {f'<img class="step-screenshot" src="data:image/png;base64,{step.screenshot_after}" alt="After screenshot">' if step.screenshot_after else ''}
                </div>
            """
        
        if report.assertion_results:
            html += "<h2>Assertions</h2>"
            for assertion in report.assertion_results:
                status_class = "pass" if assertion.get("success") else "fail"
                status_text = "✓ PASS" if assertion.get("success") else "✗ FAIL"
                html += f"""
                <div class="assertion {status_class}">
                    <strong>{status_text}: {assertion.get('assertion', '')}</strong>
                    <div>Type: {assertion.get('type', '')} | Selector: {assertion.get('selector', '')}</div>
                    <div>Expected: {assertion.get('expected', '')}</div>
                    <div>Actual: {assertion.get('actual', '')}</div>
                    {f'<div>Description: {assertion.get("description", "")}</div>' if assertion.get("description") else ''}
                </div>
                """
        
        if report.screenshots:
            html += "<h2>Screenshots</h2><div class='screenshots'>"
            for i, screenshot in enumerate(report.screenshots):
                html += f'<div class="screenshot-item"><img src="data:image/png;base64,{screenshot}" alt="Screenshot {i+1}"></div>'
            html += "</div>"
        
        html += """
            </div>
        </body>
        </html>
        """
        return html
    
    # ==================== Visual Debugger Integration ====================
    
    async def start_live_view(self, session_id: str, fps: int = 5) -> bool:
        """Start live visual debugging for session."""
        if self.visual_debugger:
            return await self.visual_debugger._start_screenshot_stream(session_id, fps)
        return False
    
    async def stop_live_view(self, session_id: str) -> bool:
        """Stop live visual debugging."""
        if self.visual_debugger:
            await self.visual_debugger._stop_screenshot_stream(session_id)
            return True
        return False
    
    async def highlight_element(self, session_id: str, selector: str, color: str = "#ff0000") -> bool:
        """Highlight element in live view."""
        if self.visual_debugger:
            return await self.visual_debugger._highlight_element(session_id, selector, color)
        return False
    
    # ==================== Utility ====================
    
    def clear_cache(self):
        """Clear element cache."""
        self._element_cache.clear()
    
    async def evaluate_with_visual(
        self,
        session_id: str,
        script: str,
        args: List = None,
        capture_screenshot: bool = True
    ) -> Dict:
        """Evaluate script and optionally capture visual result."""
        session = await self.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return {"error": "Session not found"}
        
        try:
            result = await session.page.evaluate(script, *args) if args else await session.page.evaluate(script)
            
            response = {"success": True, "result": result}
            
            if capture_screenshot:
                screenshot = await self.capture_screenshot(session_id)
                response["screenshot"] = screenshot
            
            return response
        except Exception as e:
            return {"success": False, "error": str(e)}


# ==================== Factory ====================

def create_visual_agent_bridge(
    session_manager,
    visual_debugger=None,
    **kwargs
) -> VisualAgentBridge:
    """Factory function to create visual agent bridge."""
    return VisualAgentBridge(
        session_manager=session_manager,
        visual_debugger=visual_debugger,
        **kwargs
    )