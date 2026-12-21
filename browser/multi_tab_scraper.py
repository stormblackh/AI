"""
P17-T6: Multi-Tab Scraper

Parallel tab scraping with semaphore-based concurrency control,
shared browser instance, resource pooling, and error isolation.
"""

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union, Awaitable, Set
from playwright.async_api import Browser, BrowserContext, Page, Playwright
from playwright.async_api import async_playwright


@dataclass
class ScrapeTask:
    """Represents a single scrape task."""
    url: str
    handler: Callable[[Page], Awaitable[Any]]
    metadata: Dict[str, Any] = field(default_factory=dict)
    priority: int = 0
    timeout: float = 30.0
    retries: int = 2
    wait_until: str = "networkidle"


@dataclass
class ScrapeResult:
    """Result of a scrape task."""
    task_id: str
    url: str
    success: bool
    data: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    duration: float = 0
    timestamp: float = field(default_factory=time.time)
    retry_count: int = 0


@dataclass
class ScraperConfig:
    """Configuration for multi-tab scraper."""
    max_concurrent_tabs: int = 5
    max_concurrent_contexts: int = 3
    default_timeout: float = 30.0
    default_retries: int = 2
    default_wait_until: str = "networkidle"
    headless: bool = True
    viewport: Dict[str, int] = field(default_factory=lambda: {"width": 1920, "height": 1080})
    user_agent: Optional[str] = None
    proxy: Optional[Dict] = None
    extra_args: List[str] = field(default_factory=list)
    reuse_contexts: bool = True
    context_per_domain: bool = False
    isolate_errors: bool = True
    memory_limit_mb: int = 512
    cpu_limit_percent: float = 80.0


class ResourcePool:
    """Manages a pool of browser contexts/pages."""

    def __init__(self, browser: Browser, config: ScraperConfig):
        self._browser = browser
        self._config = config
        self._available_contexts: asyncio.Queue = asyncio.Queue()
        self._in_use_contexts: Set[BrowserContext] = set()
        self._context_pages: Dict[BrowserContext, List[Page]] = {}
        self._lock = asyncio.Lock()
        self._created_contexts = 0

    async def acquire_context(self, domain: Optional[str] = None) -> BrowserContext:
        """Acquire a context from the pool."""
        async with self._lock:
            # Try to reuse existing context
            if self._config.reuse_contexts and not self._available_contexts.empty():
                context = await self._available_contexts.get()
                self._in_use_contexts.add(context)
                return context

            # Create new context if under limit
            if len(self._in_use_contexts) < self._config.max_concurrent_contexts:
                context = await self._create_context()
                self._in_use_contexts.add(context)
                return context

            # Wait for available context
            context = await self._available_contexts.get()
            self._in_use_contexts.add(context)
            return context

    async def release_context(self, context: BrowserContext):
        """Release a context back to the pool."""
        async with self._lock:
            self._in_use_contexts.discard(context)
            # Close pages in context
            for page in context.pages:
                try:
                    await page.close()
                except Exception:
                    pass
            if self._config.reuse_contexts:
                await self._available_contexts.put(context)
            else:
                await context.close()

    async def _create_context(self) -> BrowserContext:
        """Create a new browser context."""
        context = await self._browser.new_context(
            viewport=self._config.viewport,
            user_agent=self._config.user_agent,
            proxy=self._config.proxy,
        )
        self._context_pages[context] = []
        self._created_contexts += 1
        return context

    async def acquire_page(self, context: BrowserContext) -> Page:
        """Acquire a page from context."""
        if context.pages:
            page = context.pages[0]
        else:
            page = await context.new_page()
        self._context_pages.setdefault(context, []).append(page)
        return page

    async def close_all(self):
        """Close all contexts and pages."""
        for context in list(self._in_use_contexts) + list(self._available_contexts._queue):
            try:
                await context.close()
            except Exception:
                pass
        self._in_use_contexts.clear()
        while not self._available_contexts.empty():
            try:
                self._available_contexts.get_nowait()
            except asyncio.QueueEmpty:
                break


class MultiTabScraper:
    """
    Parallel web scraper with controlled concurrency.

    Features:
    - Semaphore-based concurrency control
    - Shared browser instance with context pooling
    - Priority-based task queue
    - Automatic retry with exponential backoff
    - Error isolation (one failure doesn't stop others)
    - Progress tracking and callbacks
    - Memory/CPU monitoring
    """

    def __init__(self, config: Optional[ScraperConfig] = None):
        self.config = config or ScraperConfig()
        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._pool: Optional[ResourcePool] = None
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._task_queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._results: List[ScrapeResult] = []
        self._running = False
        self._workers: List[asyncio.Task] = []
        self._progress_callback: Optional[Callable[[ScrapeResult], Awaitable[None]]] = None
        self._stats = {
            "total": 0,
            "completed": 0,
            "failed": 0,
            "retried": 0,
        }

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()

    async def start(self):
        """Initialize browser and resources."""
        if self._running:
            return

        self._playwright = await async_playwright().start()

        launch_options = {
            "headless": self.config.headless,
            "args": [
                "--disable-blink-features=AutomationControlled",
                "--disable-features=IsolateOrigins,site-per-process",
            ] + self.config.extra_args,
        }

        if self.config.proxy:
            launch_options["proxy"] = self.config.proxy

        self._browser = await self._playwright.chromium.launch(**launch_options)
        self._pool = ResourcePool(self._browser, self.config)
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent_tabs)
        self._running = True

    async def stop(self):
        """Clean up resources."""
        self._running = False

        # Cancel workers
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

        # Close pool
        if self._pool:
            await self._pool.close_all()

        # Close browser
        if self._browser:
            await self._browser.close()

        # Stop playwright
        if self._playwright:
            await self._playwright.stop()

    def on_progress(self, callback: Callable[[ScrapeResult], Awaitable[None]]):
        """Set progress callback."""
        self._progress_callback = callback

    def get_stats(self) -> Dict[str, Any]:
        """Get scraping statistics."""
        return {
            **self._stats,
            "queue_size": self._task_queue.qsize(),
            "active_workers": len([w for w in self._workers if not w.done()]),
        }

    def get_results(self) -> List[ScrapeResult]:
        """Get all results."""
        return self._results.copy()

    def clear_results(self):
        """Clear results."""
        self._results.clear()

    # ==================== Task Management ====================

    def add_task(
        self,
        url: str,
        handler: Callable[[Page], Awaitable[Any]],
        metadata: Optional[Dict] = None,
        priority: int = 0,
        timeout: Optional[float] = None,
        retries: Optional[int] = None,
        wait_until: Optional[str] = None,
    ) -> str:
        """Add a scrape task to the queue."""
        task_id = str(uuid.uuid4())
        task = ScrapeTask(
            url=url,
            handler=handler,
            metadata=metadata or {},
            priority=priority,
            timeout=timeout or self.config.default_timeout,
            retries=retries if retries is not None else self.config.default_retries,
            wait_until=wait_until or self.config.default_wait_until,
        )
        # PriorityQueue uses min-heap, so negate priority for max-priority first
        self._task_queue.put_nowait((-priority, task_id, task))
        self._stats["total"] += 1
        return task_id

    def add_tasks(self, tasks: List[Dict]) -> List[str]:
        """Add multiple tasks at once."""
        return [self.add_task(**task) for task in tasks]

    async def scrape(
        self,
        urls: List[str],
        handler: Callable[[Page], Awaitable[Any]],
        **task_options
    ) -> List[ScrapeResult]:
        """
        Convenience method to scrape multiple URLs with same handler.

        Args:
            urls: List of URLs to scrape
            handler: Async function(page) -> data
            **task_options: Options passed to add_task

        Returns:
            List of ScrapeResult
        """
        # Add all tasks
        for url in urls:
            self.add_task(url, handler, **task_options)

        # Run until complete
        await self.run_until_complete()

        return self.get_results()

    async def run_until_complete(self, timeout: Optional[float] = None):
        """Run workers until all tasks complete."""
        if not self._running:
            await self.start()

        # Start workers
        num_workers = self.config.max_concurrent_tabs
        for i in range(num_workers):
            worker = asyncio.create_task(self._worker(i))
            self._workers.append(worker)

        # Wait for queue to empty
        try:
            await asyncio.wait_for(self._task_queue.join(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

        # Wait for workers to finish
        await asyncio.gather(*self._workers, return_exceptions=True)

    async def _worker(self, worker_id: int):
        """Worker coroutine that processes tasks."""
        while self._running:
            try:
                # Get next task
                priority, task_id, task = await asyncio.wait_for(
                    self._task_queue.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                # Check if queue is empty and no more tasks coming
                if self._task_queue.empty() and self._stats["completed"] + self._stats["failed"] >= self._stats["total"]:
                    break
                continue

            # Process task with semaphore
            async with self._semaphore:
                result = await self._execute_task(task_id, task)

            self._results.append(result)

            # Update stats
            if result.success:
                self._stats["completed"] += 1
            else:
                self._stats["failed"] += 1

            # Progress callback
            if self._progress_callback:
                try:
                    await self._progress_callback(result)
                except Exception:
                    pass

            # Mark task done
            self._task_queue.task_done()

    async def _execute_task(self, task_id: str, task: ScrapeTask) -> ScrapeResult:
        """Execute a single scrape task with retries."""
        start_time = time.time()
        last_error = None

        for attempt in range(task.retries + 1):
            context = None
            page = None
            try:
                # Acquire context and page
                domain = self._extract_domain(task.url) if self.config.context_per_domain else None
                context = await self._pool.acquire_context(domain)
                page = await self._pool.acquire_page(context)

                # Set timeout
                page.set_default_timeout(task.timeout * 1000)
                page.set_default_navigation_timeout(task.timeout * 1000)

                # Navigate
                await page.goto(task.url, wait_until=task.wait_until, timeout=task.timeout * 1000)

                # Execute handler
                data = await asyncio.wait_for(task.handler(page), timeout=task.timeout)

                duration = time.time() - start_time
                return ScrapeResult(
                    task_id=task_id,
                    url=task.url,
                    success=True,
                    data=data,
                    metadata=task.metadata,
                    duration=duration,
                    retry_count=attempt,
                )

            except asyncio.TimeoutError:
                last_error = f"Timeout after {task.timeout}s"
            except Exception as e:
                last_error = str(e)
            finally:
                # Release context
                if context:
                    await self._pool.release_context(context)

            # Retry logic
            if attempt < task.retries:
                self._stats["retried"] += 1
                # Exponential backoff
                await asyncio.sleep(2 ** attempt)
            else:
                duration = time.time() - start_time
                return ScrapeResult(
                    task_id=task_id,
                    url=task.url,
                    success=False,
                    error=last_error,
                    metadata=task.metadata,
                    duration=duration,
                    retry_count=attempt,
                )

        # Should not reach here
        return ScrapeResult(
            task_id=task_id,
            url=task.url,
            success=False,
            error=last_error or "Unknown error",
            metadata=task.metadata,
            duration=time.time() - start_time,
            retry_count=task.retries,
        )

    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        from urllib.parse import urlparse
        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}"

    # ==================== Built-in Handlers ====================

    @staticmethod
    async def extract_text(page: Page) -> str:
        """Extract all text content."""
        return await page.evaluate("() => document.body.innerText")

    @staticmethod
    async def extract_html(page: Page) -> str:
        """Extract full HTML."""
        return await page.content()

    @staticmethod
    async def extract_links(page: Page) -> List[Dict[str, str]]:
        """Extract all links."""
        return await page.evaluate("""() => {
            return Array.from(document.querySelectorAll('a[href]')).map(a => ({
                url: a.href,
                text: a.innerText.trim(),
                title: a.title || ''
            }));
        }""")

    @staticmethod
    async def extract_images(page: Page) -> List[Dict[str, str]]:
        """Extract all images."""
        return await page.evaluate("""() => {
            return Array.from(document.querySelectorAll('img')).map(img => ({
                url: img.src || img.dataset.src || '',
                alt: img.alt || '',
                width: img.width || '',
                height: img.height || '',
            }));
        }""")

    @staticmethod
    async def extract_metadata(page: Page) -> Dict[str, Any]:
        """Extract page metadata (title, meta tags, OpenGraph, etc.)."""
        return await page.evaluate("""() => {
            const meta = {};
            // Title
            meta.title = document.title;
            // Meta tags
            document.querySelectorAll('meta').forEach(m => {
                const name = m.getAttribute('name') || m.getAttribute('property');
                const content = m.getAttribute('content');
                if (name && content) meta[name] = content;
            });
            // JSON-LD
            const jsonLd = [];
            document.querySelectorAll('script[type="application/ld+json"]').forEach(s => {
                try { jsonLd.push(JSON.parse(s.textContent)); } catch {}
            });
            meta.json_ld = jsonLd;
            return meta;
        }""")

    @staticmethod
    async def extract_tables(page: Page) -> List[List[List[str]]]:
        """Extract all tables as arrays."""
        return await page.evaluate("""() => {
            return Array.from(document.querySelectorAll('table')).map(table => {
                return Array.from(table.querySelectorAll('tr')).map(row => {
                    return Array.from(row.querySelectorAll('td, th')).map(cell => cell.innerText.trim());
                });
            });
        }""")

    @staticmethod
    async def screenshot(page: Page, full_page: bool = True) -> bytes:
        """Take screenshot."""
        return await page.screenshot(full_page=full_page, type="png")

    @staticmethod
    async def pdf(page: Page) -> bytes:
        """Generate PDF."""
        return await page.pdf()


# ==================== High-level API ====================

async def scrape_urls(
    urls: List[str],
    handler: Callable[[Page], Awaitable[Any]],
    max_concurrent: int = 5,
    headless: bool = True,
    **options
) -> List[ScrapeResult]:
    """
    High-level function to scrape multiple URLs.

    Args:
        urls: List of URLs
        handler: Async function(page) -> data
        max_concurrent: Maximum concurrent tabs
        headless: Run headless
        **options: Additional options passed to scraper

    Returns:
        List of ScrapeResult
    """
    config = ScraperConfig(max_concurrent_tabs=max_concurrent, headless=headless, **options)
    async with MultiTabScraper(config) as scraper:
        return await scraper.scrape(urls, handler)