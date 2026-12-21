"""
P17-T1: Persistent Browser Profiles

Manages browser profiles with user-data-dir, headless/headful modes,
cookie jars, extensions, and preferences.
"""

import asyncio
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from playwright.async_api import Browser, BrowserContext, Page, async_playwright


@dataclass
class ProfileConfig:
    """Configuration for a browser profile."""
    name: str
    user_data_dir: str
    headless: bool = True
    viewport: Dict[str, int] = field(default_factory=lambda: {"width": 1920, "height": 1080})
    user_agent: Optional[str] = None
    locale: str = "en-US"
    timezone: str = "UTC"
    geolocation: Optional[Dict[str, float]] = None
    permissions: List[str] = field(default_factory=list)
    extra_args: List[str] = field(default_factory=list)
    prefs: Dict[str, Any] = field(default_factory=dict)
    extensions: List[str] = field(default_factory=list)


@dataclass
class Cookie:
    """Cookie representation."""
    name: str
    value: str
    domain: str
    path: str = "/"
    expires: Optional[float] = None
    http_only: bool = False
    secure: bool = False
    same_site: str = "Lax"


class BrowserProfileManager:
    """
    Manages persistent browser profiles with isolated user-data directories,
    cookie persistence, extension loading, and preference management.
    """

    def __init__(self, base_dir: Optional[str] = None):
        """
        Initialize the profile manager.

        Args:
            base_dir: Base directory for profile storage. Defaults to ~/.ai-swarm/browser/profiles
        """
        if base_dir is None:
            base_dir = os.path.expanduser("~/.ai-swarm/browser/profiles")
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self._profiles: Dict[str, ProfileConfig] = {}
        self._browsers: Dict[str, Browser] = {}
        self._contexts: Dict[str, BrowserContext] = {}
        self._playwright = None

    async def __aenter__(self):
        self._playwright = await async_playwright().start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close_all()
        if self._playwright:
            await self._playwright.stop()

    def create_profile(
        self,
        name: str,
        headless: bool = True,
        viewport: Optional[Dict[str, int]] = None,
        user_agent: Optional[str] = None,
        locale: str = "en-US",
        timezone: str = "UTC",
        geolocation: Optional[Dict[str, float]] = None,
        permissions: Optional[List[str]] = None,
        extra_args: Optional[List[str]] = None,
        prefs: Optional[Dict[str, Any]] = None,
        extensions: Optional[List[str]] = None,
    ) -> ProfileConfig:
        """
        Create a new browser profile.

        Args:
            name: Unique profile name
            headless: Run in headless mode
            viewport: Viewport dimensions
            user_agent: Custom user agent string
            locale: Browser locale
            timezone: Browser timezone
            geolocation: {latitude, longitude} for geolocation
            permissions: List of permissions to grant
            extra_args: Additional browser launch arguments
            prefs: Chrome preferences dictionary
            extensions: List of extension paths to load

        Returns:
            ProfileConfig object
        """
        if name in self._profiles:
            raise ValueError(f"Profile '{name}' already exists")

        profile_dir = self.base_dir / name
        profile_dir.mkdir(parents=True, exist_ok=True)

        config = ProfileConfig(
            name=name,
            user_data_dir=str(profile_dir),
            headless=headless,
            viewport=viewport or {"width": 1920, "height": 1080},
            user_agent=user_agent,
            locale=locale,
            timezone=timezone,
            geolocation=geolocation,
            permissions=permissions or [],
            extra_args=extra_args or [],
            prefs=prefs or {},
            extensions=extensions or [],
        )

        self._profiles[name] = config
        return config

    def get_profile(self, name: str) -> Optional[ProfileConfig]:
        """Get profile configuration by name."""
        return self._profiles.get(name)

    def list_profiles(self) -> List[str]:
        """List all profile names."""
        return list(self._profiles.keys())

    def delete_profile(self, name: str) -> bool:
        """Delete a profile and its data directory."""
        if name not in self._profiles:
            return False

        # Close any open browser/context
        asyncio.create_task(self._close_profile(name))

        # Remove directory
        profile_dir = self.base_dir / name
        if profile_dir.exists():
            shutil.rmtree(profile_dir)

        del self._profiles[name]
        return True

    async def _close_profile(self, name: str):
        """Close browser and context for a profile."""
        if name in self._contexts:
            await self._contexts[name].close()
            del self._contexts[name]
        if name in self._browsers:
            await self._browsers[name].close()
            del self._browsers[name]

    async def launch(
        self,
        profile_name: str,
        headless: Optional[bool] = None,
        **launch_options
    ) -> BrowserContext:
        """
        Launch a browser context for the profile.

        Args:
            profile_name: Name of the profile to launch
            headless: Override headless setting
            **launch_options: Additional launch options passed to browser.launch()

        Returns:
            BrowserContext for the profile
        """
        if profile_name not in self._profiles:
            raise ValueError(f"Profile '{profile_name}' not found")

        config = self._profiles[profile_name]

        # Use profile's headless setting unless overridden
        use_headless = headless if headless is not None else config.headless

        # Build launch arguments
        args = [
            f"--user-data-dir={config.user_data_dir}",
            f"--lang={config.locale}",
            f"--timezone={config.timezone}",
            "--disable-blink-features=AutomationControlled",
            "--disable-features=IsolateOrigins,site-per-process",
        ]

        # Add extension arguments
        for ext in config.extensions:
            args.append(f"--load-extension={ext}")

        args.extend(config.extra_args)

        # Merge launch options
        final_launch_options = {
            "headless": use_headless,
            "args": args,
            **launch_options,
        }

        # Launch browser
        browser = await self._playwright.chromium.launch(**final_launch_options)
        self._browsers[profile_name] = browser

        # Create context with config
        context_options = {
            "viewport": config.viewport,
            "locale": config.locale,
            "timezone_id": config.timezone,
            "permissions": config.permissions,
        }

        if config.user_agent:
            context_options["user_agent"] = config.user_agent

        if config.geolocation:
            context_options["geolocation"] = config.geolocation
            context_options["permissions"] = config.permissions + ["geolocation"]

        context = await browser.new_context(**context_options)
        self._contexts[profile_name] = context

        # Apply preferences via CDP
        if config.prefs:
            await self._apply_prefs(context, config.prefs)

        # Load saved cookies
        await self.load_cookies(profile_name, context)

        return context

    async def _apply_prefs(self, context: BrowserContext, prefs: Dict[str, Any]):
        """Apply Chrome preferences via CDP."""
        try:
            cdp = await context.new_cdp_session(context.pages[0] if context.pages else await context.new_page())
            await cdp.send("Browser.setDownloadBehavior", {
                "behavior": "allow",
                "downloadPath": prefs.get("download.default_directory", "/tmp")
            })
            # Additional prefs can be set via Browser.grantPermissions, etc.
        except Exception:
            pass  # CDP may not be available in all contexts

    async def save_cookies(self, profile_name: str, context: Optional[BrowserContext] = None) -> List[Dict]:
        """
        Save cookies from context to profile directory.

        Args:
            profile_name: Profile name
            context: Browser context (uses active context if not provided)

        Returns:
            List of cookie dictionaries
        """
        if profile_name not in self._profiles:
            raise ValueError(f"Profile '{profile_name}' not found")

        ctx = context or self._contexts.get(profile_name)
        if not ctx:
            raise ValueError(f"No active context for profile '{profile_name}'")

        cookies = await ctx.cookies()

        # Save to file
        cookie_file = self.base_dir / profile_name / "cookies.json"
        with open(cookie_file, "w") as f:
            json.dump(cookies, f, indent=2)

        return cookies

    async def load_cookies(self, profile_name: str, context: Optional[BrowserContext] = None) -> List[Dict]:
        """
        Load cookies from profile directory into context.

        Args:
            profile_name: Profile name
            context: Browser context (uses active context if not provided)

        Returns:
            List of loaded cookies
        """
        if profile_name not in self._profiles:
            raise ValueError(f"Profile '{profile_name}' not found")

        ctx = context or self._contexts.get(profile_name)
        if not ctx:
            raise ValueError(f"No active context for profile '{profile_name}'")

        cookie_file = self.base_dir / profile_name / "cookies.json"
        if not cookie_file.exists():
            return []

        with open(cookie_file) as f:
            cookies = json.load(f)

        # Filter valid cookies
        valid_cookies = []
        for cookie in cookies:
            if all(k in cookie for k in ("name", "value", "domain", "path")):
                valid_cookies.append(cookie)

        if valid_cookies:
            await ctx.add_cookies(valid_cookies)

        return valid_cookies

    async def clear_cookies(self, profile_name: str, context: Optional[BrowserContext] = None):
        """Clear all cookies for a profile."""
        ctx = context or self._contexts.get(profile_name)
        if ctx:
            await ctx.clear_cookies()

        cookie_file = self.base_dir / profile_name / "cookies.json"
        if cookie_file.exists():
            cookie_file.unlink()

    async def add_extension(self, profile_name: str, extension_path: str):
        """Add an extension to a profile."""
        if profile_name not in self._profiles:
            raise ValueError(f"Profile '{profile_name}' not found")

        config = self._profiles[profile_name]
        if extension_path not in config.extensions:
            config.extensions.append(extension_path)

    async def remove_extension(self, profile_name: str, extension_path: str):
        """Remove an extension from a profile."""
        if profile_name not in self._profiles:
            raise ValueError(f"Profile '{profile_name}' not found")

        config = self._profiles[profile_name]
        if extension_path in config.extensions:
            config.extensions.remove(extension_path)

    async def get_page(self, profile_name: str) -> Page:
        """Get or create a page in the profile's context."""
        context = self._contexts.get(profile_name)
        if not context:
            context = await self.launch(profile_name)

        if context.pages:
            return context.pages[0]
        return await context.new_page()

    async def close_context(self, profile_name: str):
        """Close the context for a profile."""
        if profile_name in self._contexts:
            await self._contexts[profile_name].close()
            del self._contexts[profile_name]

    async def close_browser(self, profile_name: str):
        """Close the browser for a profile."""
        await self.close_context(profile_name)
        if profile_name in self._browsers:
            await self._browsers[profile_name].close()
            del self._browsers[profile_name]

    async def close_all(self):
        """Close all browsers and contexts."""
        for name in list(self._contexts.keys()):
            await self.close_context(name)
        for name in list(self._browsers.keys()):
            await self.close_browser(name)

    def get_profile_dir(self, profile_name: str) -> Path:
        """Get the profile's user data directory."""
        if profile_name not in self._profiles:
            raise ValueError(f"Profile '{profile_name}' not found")
        return Path(self._profiles[profile_name].user_data_dir)

    async def export_profile(self, profile_name: str, export_path: str):
        """Export profile data (cookies, prefs) to a JSON file."""
        if profile_name not in self._profiles:
            raise ValueError(f"Profile '{profile_name}' not found")

        config = self._profiles[profile_name]
        cookie_file = self.base_dir / profile_name / "cookies.json"
        cookies = []
        if cookie_file.exists():
            with open(cookie_file) as f:
                cookies = json.load(f)

        export_data = {
            "name": config.name,
            "headless": config.headless,
            "viewport": config.viewport,
            "user_agent": config.user_agent,
            "locale": config.locale,
            "timezone": config.timezone,
            "geolocation": config.geolocation,
            "permissions": config.permissions,
            "extra_args": config.extra_args,
            "prefs": config.prefs,
            "extensions": config.extensions,
            "cookies": cookies,
        }

        with open(export_path, "w") as f:
            json.dump(export_data, f, indent=2)

    async def import_profile(self, import_path: str, new_name: Optional[str] = None) -> ProfileConfig:
        """Import profile from a JSON file."""
        with open(import_path) as f:
            data = json.load(f)

        name = new_name or data["name"]
        if name in self._profiles:
            raise ValueError(f"Profile '{name}' already exists")

        config = self.create_profile(
            name=name,
            headless=data.get("headless", True),
            viewport=data.get("viewport"),
            user_agent=data.get("user_agent"),
            locale=data.get("locale", "en-US"),
            timezone=data.get("timezone", "UTC"),
            geolocation=data.get("geolocation"),
            permissions=data.get("permissions"),
            extra_args=data.get("extra_args"),
            prefs=data.get("prefs"),
            extensions=data.get("extensions"),
        )

        # Restore cookies
        if data.get("cookies"):
            cookie_file = self.base_dir / name / "cookies.json"
            with open(cookie_file, "w") as f:
                json.dump(data["cookies"], f, indent=2)

        return config