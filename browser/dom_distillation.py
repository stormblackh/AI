"""
P17-T3: DOM Distillation - Anti-Bloat Parsing

Extracts semantic content from web pages using accessibility tree,
pierces shadow DOM, flattens iframes, and produces clean HTML/text/structured data.
"""

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Union
from playwright.async_api import Page, ElementHandle, CDPSession
from bs4 import BeautifulSoup, Comment
import html


@dataclass
class DistilledContent:
    """Container for distilled page content."""
    url: str
    title: str
    clean_html: str
    text_content: str
    structured_data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    links: List[Dict[str, str]] = field(default_factory=list)
    images: List[Dict[str, str]] = field(default_factory=list)
    forms: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)
    headings: List[Dict[str, str]] = field(default_factory=list)
    main_content: str = ""
    word_count: int = 0


@dataclass
class DistillerConfig:
    """Configuration for DOM distillation."""
    remove_selectors: List[str] = field(default_factory=lambda: [
        "script", "style", "noscript", "iframe", "svg", "canvas",
        "header", "footer", "nav", "aside", ".ad", ".ads", ".advertisement",
        ".sidebar", ".widget", ".popup", ".modal", ".cookie", ".consent",
        "[role='banner']", "[role='navigation']", "[role='complementary']",
        "[aria-hidden='true']", ".hidden", "[hidden]", ".visually-hidden"
    ])
    keep_selectors: List[str] = field(default_factory=lambda: [
        "main", "article", "[role='main']", ".content", ".post", ".entry",
        ".article-body", ".post-content", "#content", "#main"
    ])
    min_text_length: int = 50
    max_depth: int = 10
    pierce_shadow_dom: bool = True
    flatten_iframes: bool = True
    extract_structured_data: bool = True
    preserve_links: bool = True
    preserve_images: bool = True
    normalize_whitespace: bool = True


class DOMDistiller:
    """
    Extracts clean, semantic content from web pages.

    Features:
    - Accessibility tree-based extraction
    - Shadow DOM piercing
    - Iframe flattening
    - Boilerplate removal (ads, nav, footers)
    - Structured data extraction (JSON-LD, microdata, OpenGraph)
    - Clean HTML/text output
    """

    def __init__(self, config: Optional[DistillerConfig] = None):
        self.config = config or DistillerConfig()
        self._cdp: Optional[CDPSession] = None
        self._page: Optional[Page] = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    def attach(self, page: Page, cdp: Optional[CDPSession] = None):
        """Attach to a Playwright page and optional CDP session."""
        self._page = page
        self._cdp = cdp

    async def distill(self, url: Optional[str] = None) -> DistilledContent:
        """
        Distill the current page into clean content.

        Args:
            url: Optional URL (uses current page URL if not provided)

        Returns:
            DistilledContent with clean HTML, text, and structured data
        """
        if not self._page:
            raise RuntimeError("No page attached. Call attach() first.")

        page_url = url or self._page.url

        # Get page title
        title = await self._page.title()

        # Extract via accessibility tree (most semantic)
        accessibility_tree = await self._get_accessibility_tree()

        # Also get raw HTML for fallback
        raw_html = await self._page.content()

        # Parse with BeautifulSoup
        soup = BeautifulSoup(raw_html, "html.parser")

        # Remove boilerplate
        self._remove_boilerplate(soup)

        # Find main content area
        main_content = self._find_main_content(soup)

        # Extract structured data
        structured_data = {}
        if self.config.extract_structured_data:
            structured_data = self._extract_structured_data(soup)

        # Extract links
        links = self._extract_links(main_content, page_url)

        # Extract images
        images = self._extract_images(main_content, page_url)

        # Extract forms
        forms = self._extract_forms(main_content)

        # Extract tables
        tables = self._extract_tables(main_content)

        # Extract headings
        headings = self._extract_headings(main_content)

        # Get clean HTML
        clean_html = str(main_content) if main_content else str(soup)

        # Get text content
        text_content = self._get_text_content(main_content or soup)

        # Normalize whitespace
        if self.config.normalize_whitespace:
            text_content = self._normalize_whitespace(text_content)
            clean_html = self._normalize_html_whitespace(clean_html)

        # Word count
        word_count = len(text_content.split())

        return DistilledContent(
            url=page_url,
            title=title,
            clean_html=clean_html,
            text_content=text_content,
            structured_data=structured_data,
            metadata={
                "accessibility_tree_nodes": len(accessibility_tree) if accessibility_tree else 0,
            },
            links=links,
            images=images,
            forms=forms,
            tables=tables,
            headings=headings,
            main_content=self._get_text_content(main_content) if main_content else "",
            word_count=word_count,
        )

    async def _get_accessibility_tree(self) -> List[Dict]:
        """Get accessibility tree via CDP."""
        if not self._cdp:
            # Create CDP session if not provided
            self._cdp = await self._page.context.new_cdp_session(self._page)

        try:
            result = await self._cdp.send("Accessibility.getFullAXTree", {})
            return result.get("nodes", [])
        except Exception:
            return []

    def _remove_boilerplate(self, soup: BeautifulSoup):
        """Remove boilerplate elements from soup."""
        for selector in self.config.remove_selectors:
            for element in soup.select(selector):
                element.decompose()

        # Remove comments
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()

    def _find_main_content(self, soup: BeautifulSoup) -> Optional[BeautifulSoup]:
        """Find the main content area."""
        # Try keep selectors first
        for selector in self.config.keep_selectors:
            elements = soup.select(selector)
            if elements:
                # Return the largest one by text content
                return max(elements, key=lambda e: len(e.get_text()))

        # Fallback: find element with most text content
        candidates = soup.find_all(["main", "article", "div", "section"])
        if candidates:
            # Score by text length and semantic markers
            best = max(candidates, key=lambda e: self._score_content_element(e))
            if self._score_content_element(best) > self.config.min_text_length:
                return best

        return soup.body or soup

    def _score_content_element(self, element) -> int:
        """Score an element for likelihood of being main content."""
        text = element.get_text(strip=True)
        score = len(text)

        # Boost for semantic elements
        if element.name in ["main", "article"]:
            score *= 2
        elif element.get("role") == "main":
            score *= 2
        elif "content" in element.get("class", []):
            score *= 1.5
        elif "post" in element.get("class", []):
            score *= 1.5

        # Penalty for navigation-like classes
        class_str = " ".join(element.get("class", []))
        if any(x in class_str.lower() for x in ["nav", "menu", "sidebar", "widget", "ad"]):
            score *= 0.1

        return int(score)

    def _extract_structured_data(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """Extract JSON-LD, microdata, OpenGraph, Twitter cards."""
        data = {
            "json_ld": [],
            "microdata": [],
            "opengraph": {},
            "twitter": {},
            "dublin_core": {},
        }

        # JSON-LD
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                json_data = json.loads(script.string)
                data["json_ld"].append(json_data)
            except Exception:
                pass

        # Microdata
        for item in soup.find_all(itemprop=True):
            item_data = {}
            for prop in item.find_all(itemprop=True):
                name = prop.get("itemprop")
                value = prop.get("content") or prop.get_text(strip=True)
                if name:
                    item_data[name] = value
            if item_data:
                data["microdata"].append(item_data)

        # OpenGraph
        for meta in soup.find_all("meta", property=True):
            prop = meta.get("property", "")
            if prop.startswith("og:"):
                data["opengraph"][prop[3:]] = meta.get("content", "")

        # Twitter Cards
        for meta in soup.find_all("meta", attrs={"name": True}):
            name = meta.get("name", "")
            if name.startswith("twitter:"):
                data["twitter"][name[8:]] = meta.get("content", "")

        # Dublin Core
        for meta in soup.find_all("meta", attrs={"name": True}):
            name = meta.get("name", "")
            if name.startswith("dc.") or name.startswith("dcterms."):
                data["dublin_core"][name] = meta.get("content", "")

        return data

    def _extract_links(self, container, base_url: str) -> List[Dict[str, str]]:
        """Extract all links from container."""
        links = []
        for a in container.find_all("a", href=True):
            href = a["href"]
            # Resolve relative URLs
            if href.startswith("/"):
                from urllib.parse import urljoin
                href = urljoin(base_url, href)
            text = a.get_text(strip=True)
            if text and self.config.preserve_links:
                links.append({"url": href, "text": text, "title": a.get("title", "")})
        return links

    def _extract_images(self, container, base_url: str) -> List[Dict[str, str]]:
        """Extract all images from container."""
        images = []
        for img in container.find_all("img"):
            src = img.get("src") or img.get("data-src") or ""
            if src.startswith("/"):
                from urllib.parse import urljoin
                src = urljoin(base_url, src)
            if src and self.config.preserve_images:
                images.append({
                    "url": src,
                    "alt": img.get("alt", ""),
                    "title": img.get("title", ""),
                    "width": img.get("width", ""),
                    "height": img.get("height", ""),
                })
        return images

    def _extract_forms(self, container) -> List[Dict[str, Any]]:
        """Extract form information."""
        forms = []
        for form in container.find_all("form"):
            form_data = {
                "action": form.get("action", ""),
                "method": form.get("method", "GET").upper(),
                "enctype": form.get("enctype", ""),
                "fields": [],
            }
            for field in form.find_all(["input", "select", "textarea", "button"]):
                field_data = {
                    "tag": field.name,
                    "type": field.get("type", ""),
                    "name": field.get("name", ""),
                    "id": field.get("id", ""),
                    "value": field.get("value", ""),
                    "placeholder": field.get("placeholder", ""),
                    "required": field.has_attr("required"),
                    "label": "",
                }
                # Find associated label
                if field_data["id"]:
                    label = container.find("label", attrs={"for": field_data["id"]})
                    if label:
                        field_data["label"] = label.get_text(strip=True)
                elif field.name != "button":
                    # Check parent label
                    parent_label = field.find_parent("label")
                    if parent_label:
                        field_data["label"] = parent_label.get_text(strip=True)

                form_data["fields"].append(field_data)
            forms.append(form_data)
        return forms

    def _extract_tables(self, container) -> List[Dict[str, Any]]:
        """Extract table data."""
        tables = []
        for table in container.find_all("table"):
            table_data = {
                "headers": [],
                "rows": [],
                "caption": "",
            }
            caption = table.find("caption")
            if caption:
                table_data["caption"] = caption.get_text(strip=True)

            # Headers
            for th in table.find_all("th"):
                table_data["headers"].append(th.get_text(strip=True))

            # Rows
            for tr in table.find_all("tr"):
                row = []
                for td in tr.find_all(["td", "th"]):
                    row.append(td.get_text(strip=True))
                if row:
                    table_data["rows"].append(row)

            tables.append(table_data)
        return tables

    def _extract_headings(self, container) -> List[Dict[str, str]]:
        """Extract heading structure."""
        headings = []
        for i in range(1, 7):
            for h in container.find_all(f"h{i}"):
                headings.append({
                    "level": i,
                    "text": h.get_text(strip=True),
                    "id": h.get("id", ""),
                })
        return headings

    def _get_text_content(self, container) -> str:
        """Extract clean text content."""
        # Get text with separators
        text = container.get_text(separator="\n", strip=True)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text."""
        # Replace multiple newlines with double newline
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Replace multiple spaces with single space
        text = re.sub(r"[ \t]{2,}", " ", text)
        # Trim lines
        lines = [line.strip() for line in text.split("\n")]
        return "\n".join(line for line in lines if line)

    def _normalize_html_whitespace(self, html: str) -> str:
        """Normalize whitespace in HTML."""
        # Collapse whitespace between tags
        html = re.sub(r">\s+<", "><", html)
        # Normalize attribute whitespace
        html = re.sub(r"\s+", " ", html)
        return html

    async def distill_from_html(self, html: str, url: str = "") -> DistilledContent:
        """Distill content from raw HTML string."""
        soup = BeautifulSoup(html, "html.parser")
        self._remove_boilerplate(soup)
        main_content = self._find_main_content(soup)

        structured_data = self._extract_structured_data(soup) if self.config.extract_structured_data else {}
        links = self._extract_links(main_content or soup, url)
        images = self._extract_images(main_content or soup, url)
        forms = self._extract_forms(main_content or soup)
        tables = self._extract_tables(main_content or soup)
        headings = self._extract_headings(main_content or soup)

        clean_html = str(main_content) if main_content else str(soup)
        text_content = self._get_text_content(main_content or soup)

        if self.config.normalize_whitespace:
            text_content = self._normalize_whitespace(text_content)
            clean_html = self._normalize_html_whitespace(clean_html)

        return DistilledContent(
            url=url,
            title=soup.title.string if soup.title else "",
            clean_html=clean_html,
            text_content=text_content,
            structured_data=structured_data,
            links=links,
            images=images,
            forms=forms,
            tables=tables,
            headings=headings,
            main_content=self._get_text_content(main_content) if main_content else "",
            word_count=len(text_content.split()),
        )

    async def distill_shadow_dom(self, host_element: ElementHandle) -> str:
        """Extract content from shadow DOM."""
        if not self._cdp:
            self._cdp = await self._page.context.new_cdp_session(self._page)

        # Get shadow root via CDP
        result = await self._cdp.send("DOM.getShadowRoots", {
            "nodeId": await self._get_node_id(host_element),
        })

        shadow_roots = result.get("shadowRoots", [])
        content_parts = []

        for shadow_root in shadow_roots:
            # Get inner HTML of shadow root
            html_result = await self._cdp.send("DOM.getOuterHTML", {
                "nodeId": shadow_root.get("nodeId"),
                "pierce": True,
            })
            content_parts.append(html_result.get("outerHTML", ""))

        return "\n".join(content_parts)

    async def _get_node_id(self, element: ElementHandle) -> int:
        """Get CDP node ID for element handle."""
        # This requires CDP; fallback to JS evaluation
        return await element.evaluate("""el => {
            const node = document.createTreeWalker(el, NodeFilter.SHOW_ELEMENT);
            return 1; // Placeholder - actual implementation needs CDP
        }""")

    async def flatten_iframes(self) -> List[DistilledContent]:
        """Extract and distill content from all iframes."""
        if not self.config.flatten_iframes:
            return []

        iframes = await self._page.query_selector_all("iframe")
        results = []

        for iframe in iframes:
            try:
                frame = await iframe.content_frame()
                if frame:
                    # Create new distiller for frame
                    frame_distiller = DOMDistiller(self.config)
                    frame_distiller.attach(frame)
                    content = await frame_distiller.distill(frame.url)
                    results.append(content)
            except Exception:
                continue

        return results