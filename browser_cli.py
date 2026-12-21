#!/usr/bin/env python3
"""
Visual Browser CLI Tool - Working version
Usage:
  python browser_cli.py navigate https://example.com
  python browser_cli.py see --url https://github.com --save /tmp/screenshot.png
  python browser_cli.py find "login button" --url https://example.com
  python browser_cli.py click elem_0 --url https://example.com
  python browser_cli.py sessions
"""

import asyncio
import argparse
import base64
import json
import sys
import uuid
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    from playwright.async_api import async_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    print("Playwright not installed. Run: pip install playwright && playwright install chromium")
    sys.exit(1)


@dataclass
class VisualElement:
    element_id: str
    tag: str
    text: str
    bbox: Dict[str, float]
    visible: bool
    interactive: bool
    attributes: Dict[str, str] = field(default_factory=dict)
    selector: str = ""
    confidence: float = 1.0


@dataclass
class VisualPageState:
    url: str
    title: str
    screenshot_b64: str
    elements: List[VisualElement]
    viewport: Dict[str, int]
    scroll_position: Dict[str, int]
    timestamp: float


class BrowserCLI:
    """Simple working visual browser CLI."""
    
    def __init__(self, session_dir: str = "/tmp/browser_sessions", headless: bool = True):
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.headless = headless
        self.viewport = {"width": 1280, "height": 720}
        
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._current_url = ""
    
    async def _ensure_playwright(self):
        if self._playwright is None:
            self._playwright = await async_playwright().start()
    
    async def _ensure_browser(self):
        await self._ensure_playwright()
        if self._browser is None:
            self._browser = await self._playwright.chromium.launch(headless=self.headless)
            self._context = await self._browser.new_context(viewport=self.viewport)
            self._page = await self._context.new_page()
    
    async def navigate(self, url: str, wait_until: str = "domcontentloaded", timeout: int = 30000) -> Dict[str, Any]:
        await self._ensure_browser()
        
        try:
            response = await self._page.goto(url, wait_until=wait_until, timeout=timeout)
            self._current_url = url
            return {
                "success": True,
                "url": url,
                "status": response.status if response else 0
            }
        except Exception as e:
            return {"success": False, "error": str(e), "url": url}
    
    async def see(self) -> VisualPageState:
        await self._ensure_browser()
        
        screenshot_bytes = await self._page.screenshot(full_page=True)
        screenshot_b64 = base64.b64encode(screenshot_bytes).decode()
        
        url = self._page.url
        title = await self._page.title()
        viewport = self._page.viewport_size or self.viewport
        scroll = await self._page.evaluate("() => ({ x: window.scrollX, y: window.scrollY })")
        
        # Get interactive elements
        elements = []
        try:
            locators = await self._page.locator("a, button, input, select, textarea, [role=button], [onclick], [href]").all()
            for i, locator in enumerate(locators):
                try:
                    bbox = await locator.bounding_box()
                    if not bbox:
                        continue
                    is_visible = await locator.is_visible()
                    is_enabled = await locator.is_enabled()
                    tag = await locator.evaluate("el => el.tagName.toLowerCase()")
                    text = (await locator.text_content() or "").strip()[:200]
                    
                    attrs = await locator.evaluate("""el => {
                        const attrs = {};
                        for (const attr of el.attributes) attrs[attr.name] = attr.value;
                        return attrs;
                    }""")
                    
                    selector = await locator.evaluate("""el => {
                        if (el.id) return '#' + el.id;
                        if (el.name) return '[name="' + el.name + '"]';
                        const path = [];
                        while (el && el !== document.body) {
                            let sel = el.tagName.toLowerCase();
                            if (el.id) { sel += '#' + el.id; path.unshift(sel); break; }
                            if (el.className) { sel += '.' + el.className.split(' ')[0]; }
                            const siblings = Array.from(el.parentNode?.children || []).filter(c => c.tagName === el.tagName);
                            if (siblings.length > 1) sel += ':nth-of-type(' + (siblings.indexOf(el)+1) + ')';
                            path.unshift(sel);
                            el = el.parentNode;
                        }
                        return path.join(' > ');
                    }""")
                    
                    elements.append(VisualElement(
                        element_id=f"elem_{i}",
                        tag=tag,
                        text=text,
                        bbox={"x": bbox["x"], "y": bbox["y"], "width": bbox["width"], "height": bbox["height"]},
                        visible=is_visible,
                        interactive=is_enabled,
                        attributes=attrs,
                        selector=selector,
                    ))
                except Exception:
                    continue
        except Exception as e:
            pass
        
        return VisualPageState(
            url=url,
            title=title,
            screenshot_b64=screenshot_b64,
            elements=elements,
            viewport=viewport,
            scroll_position=scroll,
            timestamp=time.time(),
        )
    
    async def find_elements(self, description: str) -> List[VisualElement]:
        state = await self.see()
        matches = []
        desc_lower = description.lower()
        
        for elem in state.elements:
            score = 0.0
            if elem.text and desc_lower in elem.text.lower():
                score += 0.5
            if desc_lower in elem.tag.lower():
                score += 0.3
            for attr_val in elem.attributes.values():
                if desc_lower in attr_val.lower():
                    score += 0.2
                    break
            if score >= 0.3:
                elem.confidence = score
                matches.append(elem)
        
        matches.sort(key=lambda e: e.confidence, reverse=True)
        return matches
    
    async def click_element(self, element_id: str) -> Dict[str, Any]:
        await self._ensure_browser()
        
        # Find element from current page
        state = await self.see()
        target_elem = next((e for e in state.elements if e.element_id == element_id), None)
        
        if not target_elem:
            return {"success": False, "error": f"Element {element_id} not found"}
        
        selector = target_elem.selector
        before_state = await self.see()
        
        try:
            await self._page.click(selector, timeout=10000)
            await self._page.wait_for_load_state("domcontentloaded", timeout=10000)
        except Exception as e:
            return {"success": False, "error": str(e), "selector": selector}
        
        after_state = await self.see()
        return {
            "success": True,
            "selector": selector,
            "url_changed": before_state.url != after_state.url,
            "new_url": after_state.url
        }
    
    async def screenshot(self, save_path: Optional[str] = None, full_page: bool = True) -> Dict[str, Any]:
        await self._ensure_browser()
        
        screenshot_bytes = await self._page.screenshot(full_page=full_page)
        screenshot_b64 = base64.b64encode(screenshot_bytes).decode()
        
        if save_path:
            Path(save_path).write_bytes(screenshot_bytes)
        
        return {
            "success": True,
            "screenshot_b64": screenshot_b64,
            "saved_path": save_path,
            "size": len(screenshot_bytes)
        }
    
    async def close(self):
        if self._page:
            await self._page.close()
        if self._context:
            await self._context.close()
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()


async def main():
    parser = argparse.ArgumentParser(description="Visual Browser CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # navigate
    nav = subparsers.add_parser('navigate', help='Navigate to URL')
    nav.add_argument('url', help='URL to navigate')
    nav.add_argument('--wait', default='domcontentloaded', help='Wait condition')
    nav.add_argument('--timeout', type=int, default=30000, help='Timeout ms')
    nav.add_argument('--headless', action='store_true', default=True)
    
    # see
    see = subparsers.add_parser('see', help='Get visual state of page')
    see.add_argument('--url', help='Navigate to URL first')
    see.add_argument('--save', help='Save screenshot to file')
    see.add_argument('--headless', action='store_true', default=True)
    
    # click
    click = subparsers.add_parser('click', help='Click element')
    click.add_argument('element', help='Element ID (e.g., elem_0)')
    click.add_argument('--url', help='Navigate to URL first')
    click.add_argument('--headless', action='store_true', default=True)
    
    # find
    find = subparsers.add_parser('find', help='Find elements by description')
    find.add_argument('description', help='Natural language description')
    find.add_argument('--url', help='Navigate to URL first')
    find.add_argument('--headless', action='store_true', default=True)
    
    # screenshot
    shot = subparsers.add_parser('screenshot', help='Take screenshot')
    shot.add_argument('path', nargs='?', help='Save path')
    shot.add_argument('--url', help='Navigate to URL first')
    shot.add_argument('--headless', action='store_true', default=True)
    
    # scroll
    scroll = subparsers.add_parser('scroll', help='Scroll page')
    scroll.add_argument('direction', choices=['down', 'up', 'top', 'bottom'], default='down')
    scroll.add_argument('--amount', type=int, help='Pixels to scroll')
    scroll.add_argument('--url', help='Navigate to URL first')
    scroll.add_argument('--headless', action='store_true', default=True)
    
    args = parser.parse_args()
    
    cli = BrowserCLI(headless=getattr(args, 'headless', True))
    
    try:
        if args.command == 'navigate':
            result = await cli.navigate(args.url, args.wait, args.timeout)
            print(json.dumps(result, indent=2))
        
        elif args.command == 'see':
            if args.url:
                await cli.navigate(args.url)
            state = await cli.see()
            print(f"URL: {state.url}")
            print(f"Title: {state.title}")
            print(f"Elements: {len(state.elements)}")
            for e in state.elements[:10]:
                print(f"  {e.element_id}: {e.tag} - '{e.text[:50]}'")
            if args.save:
                Path(args.save).write_bytes(base64.b64decode(state.screenshot_b64))
                print(f"Screenshot saved to {args.save}")
        
        elif args.command == 'click':
            if args.url:
                await cli.navigate(args.url)
            result = await cli.click_element(args.element)
            print(json.dumps(result, indent=2))
        
        elif args.command == 'find':
            if args.url:
                await cli.navigate(args.url)
            elements = await cli.find_elements(args.description)
            print(f"Found {len(elements)} elements:")
            for e in elements[:10]:
                print(f"  {e.element_id}: {e.tag} - '{e.text[:50]}' (conf: {e.confidence:.2f})")
        
        elif args.command == 'screenshot':
            if args.url:
                await cli.navigate(args.url)
            result = await cli.screenshot(args.path)
            if args.path:
                print(f"Screenshot saved to {args.path}")
            else:
                print(f"Screenshot size: {result['size']} bytes")
        
        elif args.command == 'scroll':
            if args.url:
                await cli.navigate(args.url)
            # Scroll implementation
            await cli._ensure_browser()
            amount = args.amount
            if amount is None:
                amount = int(cli.viewport["height"] * 0.8)
            
            if args.direction == "down":
                await cli._page.evaluate(f"window.scrollBy(0, {amount})")
            elif args.direction == "up":
                await cli._page.evaluate(f"window.scrollBy(0, -{amount})")
            elif args.direction == "top":
                await cli._page.evaluate("window.scrollTo(0, 0)")
            elif args.direction == "bottom":
                await cli._page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            
            await asyncio.sleep(0.3)
            state = await cli.see()
            print(f"Scrolled {args.direction} by {amount}px")
            print(f"New scroll position: {state.scroll_position}")
    
    finally:
        await cli.close()


if __name__ == "__main__":
    asyncio.run(main())