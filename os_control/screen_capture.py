"""
P16-T10: Screen Capture

Provides cross-platform screen capture and recording:
- mss for fast screenshots (cross-platform)
- ffmpeg-python for video recording
- Region/window/full-screen capture
- Overlay support

Dependencies: mss, pillow, ffmpeg-python (optional for video)
"""

import os
import sys
import platform
import time
import threading
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any, Generator, Callable
from dataclasses import dataclass
from enum import Enum
from contextlib import contextmanager

logger = logging.getLogger("screen_capture")

# Optional imports
try:
    import mss
    import mss.tools
    HAS_MSS = True
except ImportError:
    HAS_MSS = False
    logger.warning("mss not available")

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PILLOW = True
except ImportError:
    HAS_PILLOW = False
    logger.warning("Pillow not available")

try:
    import ffmpeg
    HAS_FFMPEG_PYTHON = True
except ImportError:
    HAS_FFMPEG_PYTHON = False
    logger.debug("ffmpeg-python not available")


class CaptureBackend(Enum):
    """Capture backend."""
    MSS = "mss"
    AUTO = "auto"


@dataclass
class MonitorInfo:
    """Monitor information."""
    index: int
    left: int
    top: int
    width: int
    height: int
    is_primary: bool = False


@dataclass
class CaptureRegion:
    """Screen capture region."""
    left: int
    top: int
    width: int
    height: int

    def to_mss(self) -> Dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (self.left, self.top, self.width, self.height)


@dataclass
class CaptureConfig:
    """Capture configuration."""
    format: str = "PNG"  # PNG, JPEG, BMP
    quality: int = 90  # For JPEG
    include_cursor: bool = False
    backend: CaptureBackend = CaptureBackend.AUTO


class ScreenCapture:
    """
    Cross-platform screen capture.

    Features:
    - Full screen capture
    - Region capture
    - Window capture (via window manager)
    - Multiple monitor support
    - Video recording with ffmpeg
    - Overlay drawing
    """

    def __init__(self, config: Optional[CaptureConfig] = None):
        self.config = config or CaptureConfig()
        self._mss_instance = None
        self._monitors: List[MonitorInfo] = []
        self._init_backend()

    def _init_backend(self):
        """Initialize capture backend."""
        if self.config.backend == CaptureBackend.MSS or self.config.backend == CaptureBackend.AUTO:
            if HAS_MSS:
                self._mss_instance = mss.mss()
                self._refresh_monitors()
                logger.info("ScreenCapture using mss backend")
                return

        raise RuntimeError("No screen capture backend available (need mss)")

    def _refresh_monitors(self):
        """Refresh monitor list."""
        if not self._mss_instance:
            return

        self._monitors = []
        for i, mon in enumerate(self._mss_instance.monitors[1:], 1):  # Skip "all monitors"
            self._monitors.append(MonitorInfo(
                index=i,
                left=mon["left"],
                top=mon["top"],
                width=mon["width"],
                height=mon["height"],
                is_primary=(i == 1),
            ))

    @property
    def monitors(self) -> List[MonitorInfo]:
        """Get list of monitors."""
        return self._monitors

    def get_monitor(self, index: int) -> Optional[MonitorInfo]:
        """Get monitor by index (1-based)."""
        for m in self._monitors:
            if m.index == index:
                return m
        return None

    def capture_full(self, monitor: int = 1) -> Optional["Image.Image"]:
        """
        Capture full screen.

        Args:
            monitor: Monitor index (1-based), 0 for all monitors

        Returns:
            PIL Image or None
        """
        if not self._mss_instance or not HAS_PILLOW:
            return None

        try:
            if monitor == 0:
                # All monitors combined
                mon = self._mss_instance.monitors[0]
            else:
                mon = self._mss_instance.monitors[monitor]

            screenshot = self._mss_instance.grab(mon)
            return Image.frombytes("RGB", screenshot.size, screenshot.rgb)
        except Exception as e:
            logger.error(f"Capture full error: {e}")
            return None

    def capture_region(self, region: CaptureRegion) -> Optional["Image.Image"]:
        """Capture specific region."""
        if not self._mss_instance or not HAS_PILLOW:
            return None

        try:
            screenshot = self._mss_instance.grab(region.to_mss())
            return Image.frombytes("RGB", screenshot.size, screenshot.rgb)
        except Exception as e:
            logger.error(f"Capture region error: {e}")
            return None

    def capture_window(self, window_id: str) -> Optional["Image.Image"]:
        """
        Capture specific window (requires window manager).

        Note: This is a placeholder - actual window capture requires
        platform-specific code or compositor support.
        """
        # Would need integration with window_manager to get window position
        logger.warning("Window capture not fully implemented - use capture_region")
        return None

    def capture_to_file(
        self,
        filepath: Union[str, Path],
        monitor: int = 1,
        region: Optional[CaptureRegion] = None,
    ) -> bool:
        """Capture directly to file."""
        if region:
            img = self.capture_region(region)
        else:
            img = self.capture_full(monitor)

        if not img:
            return False

        try:
            fmt = self.config.format.upper()
            if fmt == "JPEG":
                img.save(filepath, "JPEG", quality=self.config.quality)
            else:
                img.save(filepath, fmt)
            return True
        except Exception as e:
            logger.error(f"Save capture error: {e}")
            return False

    def capture_bytes(self, monitor: int = 1, region: Optional[CaptureRegion] = None) -> Optional[bytes]:
        """Capture to bytes."""
        if region:
            img = self.capture_region(region)
        else:
            img = self.capture_full(monitor)

        if not img:
            return None

        try:
            from io import BytesIO
            buf = BytesIO()
            fmt = self.config.format.upper()
            if fmt == "JPEG":
                img.save(buf, "JPEG", quality=self.config.quality)
            else:
                img.save(buf, fmt)
            return buf.getvalue()
        except Exception as e:
            logger.error(f"Capture bytes error: {e}")
            return None

    def capture_generator(
        self,
        monitor: int = 1,
        region: Optional[CaptureRegion] = None,
        fps: float = 30,
    ) -> Generator["Image.Image", None, None]:
        """Generator for continuous capture."""
        frame_time = 1.0 / fps
        while True:
            start = time.time()
            if region:
                img = self.capture_region(region)
            else:
                img = self.capture_full(monitor)

            if img:
                yield img

            elapsed = time.time() - start
            sleep_time = frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


class VideoRecorder:
    """Screen video recorder using ffmpeg."""

    def __init__(
        self,
        fps: int = 30,
        codec: str = "libx264",
        crf: int = 23,
        preset: str = "fast",
        pix_fmt: str = "yuv420p",
    ):
        """
        Initialize video recorder.

        Args:
            fps: Frames per second
            codec: Video codec (libx264, libx265, libvpx-vp9, etc.)
            crf: Constant Rate Factor (quality, lower=better, 0-51)
            preset: Encoding preset (ultrafast, fast, medium, slow, veryslow)
            pix_fmt: Pixel format
        """
        if not HAS_FFMPEG_PYTHON:
            raise RuntimeError("ffmpeg-python not available")

        self.fps = fps
        self.codec = codec
        self.crf = crf
        self.preset = preset
        self.pix_fmt = pix_fmt

        self._process = None
        self._recording = False
        self._frame_queue: "queue.Queue[bytes]" = None
        self._writer_thread: Optional[threading.Thread] = None
        self._width = 0
        self._height = 0

    def start(
        self,
        output_path: Union[str, Path],
        width: int,
        height: int,
        capture: Optional[ScreenCapture] = None,
        region: Optional[CaptureRegion] = None,
        monitor: int = 1,
        audio: bool = False,
        audio_device: Optional[str] = None,
    ) -> bool:
        """
        Start recording.

        Args:
            output_path: Output video file
            width: Video width
            height: Video height
            capture: ScreenCapture instance (optional, creates own if not provided)
            region: Capture region (optional)
            monitor: Monitor index (if no region)
            audio: Record audio
            audio_device: Audio input device
        """
        if self._recording:
            return False

        self._width = width
        self._height = height

        import queue
        self._frame_queue = queue.Queue(maxsize=100)

        # Build ffmpeg command
        input_args = {
            'format': 'rawvideo',
            'pix_fmt': 'rgb24',
            's': f'{width}x{height}',
            'r': str(self.fps),
        }

        output_args = {
            'c:v': self.codec,
            'crf': str(self.crf),
            'preset': self.preset,
            'pix_fmt': self.pix_fmt,
            'r': str(self.fps),
        }

        if audio:
            # Add audio input
            pass  # Would need platform-specific audio input

        try:
            self._process = (
                ffmpeg
                .input('pipe:', **input_args)
                .output(str(output_path), **output_args)
                .overwrite_output()
                .run_async(pipe_stdin=True, pipe_stdout=True, pipe_stderr=True)
            )
        except Exception as e:
            logger.error(f"FFmpeg start error: {e}")
            return False

        self._recording = True
        self._capture = capture or ScreenCapture()
        self._region = region
        self._monitor = monitor

        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer_thread.start()

        return True

    def _writer_loop(self):
        """Write frames to ffmpeg stdin."""
        while self._recording:
            try:
                frame_data = self._frame_queue.get(timeout=0.1)
                if frame_data is None:  # Sentinel
                    break
                self._process.stdin.write(frame_data)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Writer loop error: {e}")
                break

    def write_frame(self, frame: "Image.Image") -> bool:
        """Write a frame to the recording."""
        if not self._recording or not self._frame_queue:
            return False

        try:
            # Convert to RGB bytes
            if frame.mode != "RGB":
                frame = frame.convert("RGB")
            frame_data = frame.tobytes()
            self._frame_queue.put_nowait(frame_data)
            return True
        except queue.Full:
            logger.warning("Frame queue full, dropping frame")
            return False
        except Exception as e:
            logger.error(f"Write frame error: {e}")
            return False

    def stop(self) -> bool:
        """Stop recording."""
        if not self._recording:
            return False

        self._recording = False

        # Signal writer to finish
        if self._frame_queue:
            self._frame_queue.put(None)

        # Wait for writer
        if self._writer_thread:
            self._writer_thread.join(timeout=10.0)

        # Close ffmpeg
        if self._process:
            try:
                self._process.stdin.close()
                self._process.wait(timeout=10.0)
            except Exception:
                self._process.kill()

        self._process = None
        return True

    def record_screen(
        self,
        output_path: Union[str, Path],
        duration: float,
        monitor: int = 1,
        region: Optional[CaptureRegion] = None,
        fps: Optional[int] = None,
    ) -> bool:
        """
        Record screen for specified duration.

        Args:
            output_path: Output video file
            duration: Recording duration in seconds
            monitor: Monitor index
            region: Capture region
            fps: Override FPS

        Returns:
            True if successful
        """
        if fps:
            self.fps = fps

        capture = ScreenCapture()

        # Determine dimensions
        if region:
            width, height = region.width, region.height
        else:
            mon = capture.get_monitor(monitor)
            if not mon:
                return False
            width, height = mon.width, mon.height

        if not self.start(output_path, width, height, capture, region, monitor):
            return False

        frame_interval = 1.0 / self.fps
        end_time = time.time() + duration

        try:
            while time.time() < end_time:
                frame_start = time.time()

                if region:
                    frame = capture.capture_region(region)
                else:
                    frame = capture.capture_full(monitor)

                if frame:
                    self.write_frame(frame)

                # Maintain frame rate
                elapsed = time.time() - frame_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        finally:
            self.stop()

        return True


class Overlay:
    """Screen overlay for annotations."""

    def __init__(self, width: int, height: int):
        if not HAS_PILLOW:
            raise RuntimeError("Pillow required for overlay")
        self._image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        self._draw = ImageDraw.Draw(self._image)
        self._width = width
        self._height = height

    def clear(self):
        """Clear overlay."""
        self._image = Image.new("RGBA", (self._width, self._height), (0, 0, 0, 0))
        self._draw = ImageDraw.Draw(self._image)

    def draw_rect(
        self,
        x: int, y: int, width: int, height: int,
        outline: Tuple[int, int, int, int] = (255, 0, 0, 255),
        fill: Optional[Tuple[int, int, int, int]] = None,
        width_px: int = 2,
    ):
        """Draw rectangle."""
        self._draw.rectangle(
            [x, y, x + width, y + height],
            outline=outline,
            fill=fill,
            width=width_px,
        )

    def draw_circle(
        self,
        x: int, y: int, radius: int,
        outline: Tuple[int, int, int, int] = (255, 0, 0, 255),
        fill: Optional[Tuple[int, int, int, int]] = None,
        width_px: int = 2,
    ):
        """Draw circle."""
        self._draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            outline=outline,
            fill=fill,
            width=width_px,
        )

    def draw_line(
        self,
        x1: int, y1: int, x2: int, y2: int,
        color: Tuple[int, int, int, int] = (255, 0, 0, 255),
        width_px: int = 2,
    ):
        """Draw line."""
        self._draw.line([x1, y1, x2, y2], fill=color, width=width_px)

    def draw_text(
        self,
        x: int, y: int, text: str,
        color: Tuple[int, int, int, int] = (255, 255, 255, 255),
        font_size: int = 12,
        font_path: Optional[str] = None,
    ):
        """Draw text."""
        try:
            if font_path:
                font = ImageFont.truetype(font_path, font_size)
            else:
                font = ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()

        self._draw.text((x, y), text, fill=color, font=font)

    def draw_crosshair(
        self,
        x: int, y: int, size: int = 20,
        color: Tuple[int, int, int, int] = (255, 0, 0, 255),
        width_px: int = 2,
    ):
        """Draw crosshair at position."""
        self.draw_line(x - size, y, x + size, y, color, width_px)
        self.draw_line(x, y - size, x, y + size, color, width_px)

    def apply(self, base_image: "Image.Image") -> "Image.Image":
        """Apply overlay to base image."""
        if base_image.mode != "RGBA":
            base_image = base_image.convert("RGBA")
        result = Image.alpha_composite(base_image, self._image)
        return result.convert("RGB")

    def get_image(self) -> "Image.Image":
        """Get overlay image."""
        return self._image


# Convenience functions
def capture_screen(
    filepath: Optional[Union[str, Path]] = None,
    monitor: int = 1,
    region: Optional[Tuple[int, int, int, int]] = None,
) -> Optional["Image.Image"]:
    """Quick screen capture."""
    capture = ScreenCapture()
    if region:
        reg = CaptureRegion(*region)
        img = capture.capture_region(reg)
    else:
        img = capture.capture_full(monitor)

    if img and filepath:
        capture.capture_to_file(filepath, monitor, reg if region else None)

    return img


def record_screen(
    output_path: Union[str, Path],
    duration: float,
    fps: int = 30,
    monitor: int = 1,
    region: Optional[Tuple[int, int, int, int]] = None,
) -> bool:
    """Quick screen recording."""
    recorder = VideoRecorder(fps=fps)
    reg = CaptureRegion(*region) if region else None
    return recorder.record_screen(output_path, duration, monitor, reg)


def capture_window(window_title: str) -> Optional["Image.Image"]:
    """Capture window by title (requires window manager integration)."""
    # Would need window_manager to find window
    logger.warning("Window capture by title not implemented")
    return None