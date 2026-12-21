"""
Phase 17 Advanced Browser & Web Automation Package

Modules:
- browser_profiles: Persistent browser profiles with user-data-dir, cookies, extensions
- cdp_injection: Chrome DevTools Protocol client for runtime evaluation and network interception
- dom_distillation: Anti-bloat DOM parsing using accessibility tree
- network_intercept: Request/response interception with Playwright + mitmproxy
- storage_persistence: Encrypted storage persistence for cookies, localStorage, sessionStorage
- multi_tab_scraper: Parallel tab scraping with resource pooling
- visual_grounding: Visual element detection using OmniParser/Florence-2
- captcha_simulation: Human-like behavior simulation (mouse curves, timing, fingerprint)
- auto_form_fill: Automatic form detection, filling, and submission
- extension_bridge: MV3 browser extension messaging bridge
- visual_browser: Visual browser automation with live view, screenshots, session sharing
"""

# Lazy imports to avoid circular import issues
from .browser_profiles import BrowserProfileManager
from .cdp_injection import CDPClient
from .dom_distillation import DOMDistiller
from .network_intercept import NetworkInterceptor
from .storage_persistence import StorageManager
from .multi_tab_scraper import MultiTabScraper
from .visual_grounding import VisualGrounding
from .captcha_simulation import HumanBehavior
from .auto_form_fill import AutoFormFill
from .extension_bridge import ExtensionBridge

# visual_browser imported lazily to avoid circular import
VisualBrowser = None
VisualSession = None

def _import_visual_browser():
    global VisualBrowser, VisualSession
    if VisualBrowser is None:
        from .visual_browser import VisualBrowser as _VB, VisualSession as _VS
        VisualBrowser = _VB
        VisualSession = _VS
    return VisualBrowser, VisualSession

# Override __getattr__ for lazy loading
def __getattr__(name):
    if name in ("VisualBrowser", "VisualSession"):
        _import_visual_browser()
        return globals()[name]
    raise AttributeError(f"module 'browser' has no attribute '{name}'")

__all__ = [
    "BrowserProfileManager",
    "CDPClient",
    "DOMDistiller",
    "NetworkInterceptor",
    "StorageManager",
    "MultiTabScraper",
    "VisualGrounding",
    "HumanBehavior",
    "AutoFormFill",
    "ExtensionBridge",
    "VisualBrowser",
    "VisualSession",
]

__version__ = "17.0.0"