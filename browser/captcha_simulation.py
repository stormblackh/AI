"""
P17-T8: Human Behavior Simulation

Simulates human-like behavior for browser automation:
- Bezier curve mouse movements
- Timing jitter and randomization
- Scroll patterns
- Fingerprint spoofing
- Integration with playwright-stealth
"""

import asyncio
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from playwright.async_api import Page, ElementHandle, BrowserContext
import numpy as np


@dataclass
class MouseCurve:
    """Represents a bezier curve for mouse movement."""
    points: List[Tuple[float, float]]
    duration: float
    easing: str = "ease_out_quad"


@dataclass
class HumanProfile:
    """Profile for human-like behavior parameters."""
    # Mouse movement
    min_mouse_speed: float = 0.5  # pixels/ms
    max_mouse_speed: float = 3.0
    mouse_acceleration: float = 1.5
    mouse_overshoot_prob: float = 0.1
    mouse_overshoot_max: int = 10

    # Timing
    min_click_delay: float = 0.05  # seconds
    max_click_delay: float = 0.2
    min_type_delay: float = 0.05
    max_type_delay: float = 0.15
    type_burst_prob: float = 0.3
    type_burst_length: Tuple[int, int] = (3, 8)
    type_pause_prob: float = 0.1
    type_pause_duration: Tuple[float, float] = (0.1, 0.5)

    # Scrolling
    scroll_step_min: int = 100
    scroll_step_max: int = 400
    scroll_pause_prob: float = 0.3
    scroll_pause_duration: Tuple[float, float] = (0.2, 1.0)
    scroll_overshoot_prob: float = 0.05

    # Navigation
    page_load_wait_min: float = 0.5
    page_load_wait_max: float = 2.0
    before_click_wait_min: float = 0.1
    before_click_wait_max: float = 0.5

    # Fingerprint
    screen_resolution: Tuple[int, int] = (1920, 1080)
    color_depth: int = 24
    timezone: str = "America/New_York"
    language: str = "en-US"
    platform: str = "Win32"
    cpu_cores: int = 8
    memory_gb: int = 16
    device_pixel_ratio: float = 1.0
    touch_support: bool = False


class HumanBehavior:
    """
    Simulates human-like browser behavior.

    Features:
    - Bezier curve mouse movements with natural acceleration/deceleration
    - Realistic timing with jitter and pauses
    - Natural scroll patterns
    - Fingerprint spoofing
    - Integration with playwright-stealth
    """

    def __init__(
        self,
        profile: Optional[HumanProfile] = None,
        enable_stealth: bool = True,
    ):
        """
        Initialize human behavior simulator.

        Args:
            profile: HumanProfile with behavior parameters
            enable_stealth: Whether to apply playwright-stealth
        """
        self.profile = profile or HumanProfile()
        self.enable_stealth = enable_stealth
        self._stealth_applied = False

    async def apply_stealth(self, page: Page):
        """Apply playwright-stealth to page."""
        if not self.enable_stealth or self._stealth_applied:
            return

        try:
            from playwright_stealth import stealth_async
            await stealth_async(page)
            self._stealth_applied = True
        except ImportError:
            # Fallback: manual fingerprint spoofing
            await self._apply_manual_stealth(page)

    async def _apply_manual_stealth(self, page: Page):
        """Apply basic fingerprint spoofing manually."""
        # Override navigator properties
        await page.add_init_script("""
            // Webdriver
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });

            // Chrome
            window.chrome = { runtime: {} };

            // Permissions
            const originalQuery = window.navigator.permissions.query;
            window.navigator.permissions.query = (parameters) => (
                parameters.name === 'notifications' ?
                    Promise.resolve({ state: Notification.permission }) :
                    originalQuery(parameters)
            );

            // Plugins
            Object.defineProperty(navigator, 'plugins', {
                get: () => [1, 2, 3, 4, 5].map(i => ({ name: `Plugin ${i}` }))
            });

            // Languages
            Object.defineProperty(navigator, 'languages', {
                get: () => ['en-US', 'en']
            });

            // Hardware concurrency
            Object.defineProperty(navigator, 'hardwareConcurrency', {
                get: () => 8
            });

            // Device memory
            Object.defineProperty(navigator, 'deviceMemory', {
                get: () => 16
            });
        """)

    # ==================== Mouse Movement ====================

    def _generate_bezier_curve(
        self,
        start: Tuple[float, float],
        end: Tuple[float, float],
        control_points: int = 2,
        variance: float = 0.15,
    ) -> List[Tuple[float, float]]:
        """Generate a bezier curve with random control points."""
        sx, sy = start
        ex, ey = end
        distance = math.hypot(ex - sx, ey - sy)

        # Generate control points
        points = [start]
        for i in range(1, control_points + 1):
            t = i / (control_points + 1)
            # Base position on line
            bx = sx + (ex - sx) * t
            by = sy + (ey - sy) * t

            # Add perpendicular offset
            perp_x = -(ey - sy) / distance if distance > 0 else 0
            perp_y = (ex - sx) / distance if distance > 0 else 0

            offset = random.uniform(-variance, variance) * distance
            bx += perp_x * offset
            by += perp_y * offset

            points.append((bx, by))

        points.append(end)
        return points

    def _bezier_point(self, points: List[Tuple[float, float]], t: float) -> Tuple[float, float]:
        """Calculate point on bezier curve at parameter t."""
        n = len(points) - 1
        x, y = 0, 0
        for i, (px, py) in enumerate(points):
            # Bernstein polynomial
            coeff = math.comb(n, i) * (1 - t) ** (n - i) * t ** i
            x += coeff * px
            y += coeff * py
        return (x, y)

    def _easing(self, t: float, easing: str = "ease_out_quad") -> float:
        """Apply easing function."""
        if easing == "ease_out_quad":
            return 1 - (1 - t) ** 2
        elif easing == "ease_in_quad":
            return t ** 2
        elif easing == "ease_in_out_quad":
            return 2 * t ** 2 if t < 0.5 else 1 - (-2 * t + 2) ** 2 / 2
        elif easing == "ease_out_cubic":
            return 1 - (1 - t) ** 3
        elif easing == "ease_in_out_cubic":
            return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2
        return t

    async def human_mouse_move(
        self,
        page: Page,
        target_x: float,
        target_y: float,
        start_x: Optional[float] = None,
        start_y: Optional[float] = None,
    ):
        """
        Move mouse to target using natural bezier curve.

        Args:
            page: Playwright page
            target_x: Target X coordinate
            target_y: Target Y coordinate
            start_x: Starting X (current mouse position if None)
            start_y: Starting Y (current mouse position if None)
        """
        # Get current mouse position if not provided
        if start_x is None or start_y is None:
            # Approximate: center of viewport
            viewport = await page.viewport_size()
            start_x = start_x or viewport["width"] / 2
            start_y = start_y or viewport["height"] / 2

        # Generate curve
        curve_points = self._generate_bezier_curve(
            (start_x, start_y), (target_x, target_y)
        )

        # Calculate duration based on distance
        distance = math.hypot(target_x - start_x, target_y - start_y)
        speed = random.uniform(self.profile.min_mouse_speed, self.profile.max_mouse_speed)
        duration = distance / speed / 1000  # Convert to seconds

        # Add acceleration
        duration *= self.profile.mouse_acceleration

        # Generate steps
        num_steps = max(10, int(duration * 60))  # ~60fps
        steps = []

        for i in range(num_steps + 1):
            t = i / num_steps
            eased_t = self._easing(t)
            x, y = self._bezier_point(curve_points, eased_t)
            steps.append((x, y))

        # Execute movement
        for x, y in steps:
            await page.mouse.move(x, y)
            await asyncio.sleep(duration / num_steps)

        # Possible overshoot
        if random.random() < self.profile.mouse_overshoot_prob:
            overshoot_x = target_x + random.uniform(-self.profile.mouse_overshoot_max, self.profile.mouse_overshoot_max)
            overshoot_y = target_y + random.uniform(-self.profile.mouse_overshoot_max, self.profile.mouse_overshoot_max)
            await page.mouse.move(overshoot_x, overshoot_y)
            await asyncio.sleep(random.uniform(0.01, 0.05))
            await page.mouse.move(target_x, target_y)

    async def human_click(
        self,
        page: Page,
        selector: str,
        button: str = "left",
        click_count: int = 1,
        delay: Optional[float] = None,
    ) -> ElementHandle:
        """
        Click element with human-like behavior.

        Args:
            page: Playwright page
            selector: Element selector
            button: Mouse button
            click_count: Number of clicks
            delay: Delay between clicks (auto if None)

        Returns:
            Clicked element handle
        """
        element = await page.wait_for_selector(selector)

        # Get element position
        box = await element.bounding_box()
        if not box:
            raise ValueError(f"Element not visible: {selector}")

        # Move to element
        target_x = box["x"] + box["width"] / 2 + random.uniform(-2, 2)
        target_y = box["y"] + box["height"] / 2 + random.uniform(-2, 2)

        await self.human_mouse_move(page, target_x, target_y)

        # Wait before click
        await asyncio.sleep(random.uniform(
            self.profile.before_click_wait_min,
            self.profile.before_click_wait_max
        ))

        # Click with human delay
        click_delay = delay or random.uniform(
            self.profile.min_click_delay,
            self.profile.max_click_delay
        )

        for i in range(click_count):
            await page.mouse.down(button=button)
            await asyncio.sleep(random.uniform(0.01, 0.05))
            await page.mouse.up(button=button)

            if i < click_count - 1:
                await asyncio.sleep(click_delay)

        return element

    # ==================== Typing ====================

    async def human_type(
        self,
        page: Page,
        selector: str,
        text: str,
        clear_first: bool = True,
        delay_range: Optional[Tuple[float, float]] = None,
    ) -> ElementHandle:
        """
        Type text with human-like behavior.

        Args:
            page: Playwright page
            selector: Input element selector
            text: Text to type
            clear_first: Whether to clear field first
            delay_range: Custom delay range (min, max)

        Returns:
            Element handle
        """
        element = await page.wait_for_selector(selector)

        # Click to focus
        await self.human_click(page, selector)

        if clear_first:
            await page.keyboard.press("Control+A")
            await asyncio.sleep(0.05)
            await page.keyboard.press("Backspace")
            await asyncio.sleep(0.1)

        min_delay, max_delay = delay_range or (
            self.profile.min_type_delay,
            self.profile.max_type_delay
        )

        i = 0
        while i < len(text):
            char = text[i]

            # Burst typing
            if random.random() < self.profile.type_burst_prob:
                burst_len = random.randint(*self.profile.type_burst_length)
                burst_text = text[i:i + burst_len]
                await page.keyboard.type(burst_text, delay=random.uniform(min_delay, max_delay))
                i += burst_len
            else:
                await page.keyboard.type(char, delay=random.uniform(min_delay, max_delay))
                i += 1

            # Random pause
            if random.random() < self.profile.type_pause_prob:
                await asyncio.sleep(random.uniform(*self.profile.type_pause_duration))

        return element

    # ==================== Scrolling ====================

    async def human_scroll(
        self,
        page: Page,
        direction: str = "down",
        steps: int = 3,
        step_range: Optional[Tuple[int, int]] = None,
    ):
        """
        Scroll page with human-like behavior.

        Args:
            page: Playwright page
            direction: "down", "up", "left", "right"
            steps: Number of scroll steps
            step_range: Custom step size range (min, max)
        """
        step_min, step_max = step_range or (
            self.profile.scroll_step_min,
            self.profile.scroll_step_max
        )

        for _ in range(steps):
            step = random.randint(step_min, step_max)

            if direction == "down":
                await page.mouse.wheel(0, step)
            elif direction == "up":
                await page.mouse.wheel(0, -step)
            elif direction == "right":
                await page.mouse.wheel(step, 0)
            elif direction == "left":
                await page.mouse.wheel(-step, 0)

            # Random pause
            if random.random() < self.profile.scroll_pause_prob:
                await asyncio.sleep(random.uniform(*self.profile.scroll_pause_duration))

        # Possible overshoot and correction
        if random.random() < self.profile.scroll_overshoot_prob:
            overshoot = random.randint(50, 150)
            if direction == "down":
                await page.mouse.wheel(0, overshoot)
                await asyncio.sleep(0.1)
                await page.mouse.wheel(0, -overshoot)
            elif direction == "up":
                await page.mouse.wheel(0, -overshoot)
                await asyncio.sleep(0.1)
                await page.mouse.wheel(0, overshoot)

    async def scroll_to_element(self, page: Page, selector: str):
        """Scroll until element is visible."""
        element = await page.wait_for_selector(selector)
        await element.scroll_into_view_if_needed()
        await asyncio.sleep(random.uniform(0.2, 0.5))

    # ==================== Navigation ====================

    async def human_goto(
        self,
        page: Page,
        url: str,
        wait_until: str = "networkidle",
        timeout: float = 30,
    ):
        """
        Navigate with human-like wait times.
        """
        await page.goto(url, wait_until=wait_until, timeout=timeout * 1000)

        # Wait for page to "settle"
        await asyncio.sleep(random.uniform(
            self.profile.page_load_wait_min,
            self.profile.page_load_wait_max
        ))

    async def human_wait(self, min_seconds: float = 0.5, max_seconds: float = 2.0):
        """Wait with random duration."""
        await asyncio.sleep(random.uniform(min_seconds, max_seconds))

    # ==================== Fingerprint Spoofing ====================

    async def spoof_fingerprint(self, context: BrowserContext, profile: Optional[HumanProfile] = None):
        """Apply fingerprint spoofing to context."""
        p = profile or self.profile

        await context.add_init_script(f"""
            // Screen
            Object.defineProperty(screen, 'width', {{ get: () => {p.screen_resolution[0]} }});
            Object.defineProperty(screen, 'height', {{ get: () => {p.screen_resolution[1]} }});
            Object.defineProperty(screen, 'colorDepth', {{ get: () => {p.color_depth} }});
            Object.defineProperty(screen, 'pixelDepth', {{ get: () => {p.color_depth} }});

            // Navigator
            Object.defineProperty(navigator, 'platform', {{ get: () => '{p.platform}' }});
            Object.defineProperty(navigator, 'language', {{ get: () => '{p.language}' }});
            Object.defineProperty(navigator, 'languages', {{ get: () => ['{p.language}', 'en'] }});
            Object.defineProperty(navigator, 'hardwareConcurrency', {{ get: () => {p.cpu_cores} }});
            Object.defineProperty(navigator, 'deviceMemory', {{ get: () => {p.memory_gb} }});
            Object.defineProperty(navigator, 'maxTouchPoints', {{ get: () => {1 if p.touch_support else 0} }});

            // WebGL
            const getParameter = WebGLRenderingContext.prototype.getParameter;
            WebGLRenderingContext.prototype.getParameter = function(parameter) {{
                if (parameter === 37445) return '{p.platform}'; // UNMASKED_VENDOR_WEBGL
                if (parameter === 37446) return 'Google Inc.'; // UNMASKED_RENDERER_WEBGL
                return getParameter.call(this, parameter);
            }};

            // Canvas fingerprint
            const toDataURL = HTMLCanvasElement.prototype.toDataURL;
            HTMLCanvasElement.prototype.toDataURL = function(type) {{
                const ctx = this.getContext('2d');
                if (ctx) {{
                    // Add subtle noise
                    const imageData = ctx.getImageData(0, 0, this.width, this.height);
                    for (let i = 0; i < imageData.data.length; i += 4) {{
                        const noise = (Math.random() - 0.5) * 2;
                        imageData.data[i] = Math.min(255, Math.max(0, imageData.data[i] + noise));
                        imageData.data[i+1] = Math.min(255, Math.max(0, imageData.data[i+1] + noise));
                        imageData.data[i+2] = Math.min(255, Math.max(0, imageData.data[i+2] + noise));
                    }}
                    ctx.putImageData(imageData, 0, 0);
                }}
                return toDataURL.call(this, type);
            }};

            // Audio fingerprint
            const originalCreateOscillator = AudioContext.prototype.createOscillator;
            AudioContext.prototype.createOscillator = function() {{
                const oscillator = originalCreateOscillator.call(this);
                const originalStart = oscillator.start;
                oscillator.start = function(when) {{
                    // Add slight frequency drift
                    oscillator.frequency.value *= 1 + (Math.random() - 0.5) * 0.0001;
                    return originalStart.call(this, when);
                }};
                return oscillator;
            }};
        """)

    async def randomize_viewport(self, context: BrowserContext):
        """Randomize viewport slightly."""
        base = self.profile.screen_resolution
        width = base[0] + random.randint(-20, 20)
        height = base[1] + random.randint(-20, 20)
        await context.set_viewport_size({"width": width, "height": height})

    # ==================== Advanced Patterns ====================

    async def human_explore_page(
        self,
        page: Page,
        actions: int = 5,
    ):
        """
        Perform random exploration actions on page.
        """
        for _ in range(actions):
            action_type = random.choice(["move", "scroll", "hover", "wait"])

            if action_type == "move":
                viewport = await page.viewport_size()
                x = random.uniform(0, viewport["width"])
                y = random.uniform(0, viewport["height"])
                await self.human_mouse_move(page, x, y)

            elif action_type == "scroll":
                await self.human_scroll(page, "down", steps=random.randint(1, 3))

            elif action_type == "hover":
                # Find hoverable elements
                elements = await page.query_selector_all(
                    'a[href], button, [role="button"], [role="link"], .btn, .button'
                )
                if elements:
                    element = random.choice(elements)
                    box = await element.bounding_box()
                    if box:
                        await self.human_mouse_move(
                            page,
                            box["x"] + box["width"] / 2,
                            box["y"] + box["height"] / 2,
                        )
                        await asyncio.sleep(random.uniform(0.2, 0.5))

            elif action_type == "wait":
                await self.human_wait(0.5, 2.0)

    def get_profile(self) -> HumanProfile:
        """Get current human profile."""
        return self.profile

    def set_profile(self, profile: HumanProfile):
        """Set human profile."""
        self.profile = profile


# ==================== High-level API ====================

async def human_click(page: Page, selector: str, **kwargs) -> ElementHandle:
    """Convenience function for human-like click."""
    behavior = HumanBehavior()
    await behavior.apply_stealth(page)
    return await behavior.human_click(page, selector, **kwargs)


async def human_type(page: Page, selector: str, text: str, **kwargs) -> ElementHandle:
    """Convenience function for human-like typing."""
    behavior = HumanBehavior()
    await behavior.apply_stealth(page)
    return await behavior.human_type(page, selector, text, **kwargs)


async def human_scroll(page: Page, **kwargs):
    """Convenience function for human-like scrolling."""
    behavior = HumanBehavior()
    await behavior.apply_stealth(page)
    return await behavior.human_scroll(page, **kwargs)


async def apply_stealth(page: Page):
    """Apply stealth to page."""
    behavior = HumanBehavior()
    await behavior.apply_stealth(page)