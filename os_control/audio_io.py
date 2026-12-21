"""
P16-T8: Audio I/O

Provides audio recording, playback, and voice activity detection (VAD).
Supports:
- pyaudio (cross-platform)
- sounddevice (cross-platform, lower latency)
- pvporcupine for wake-word detection

Features:
- Record to file or memory
- Play from file or memory
- Real-time streaming
- VAD (energy-based and WebRTC)
- Wake-word detection (Porcupine)
"""

import os
import sys
import platform
import wave
import threading
import logging
import time
from pathlib import Path
from typing import Optional, List, Callable, Union, Any, Generator
from dataclasses import dataclass
from enum import Enum
from collections import deque
import numpy as np

logger = logging.getLogger("audio_io")

# Optional imports
try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False
    logger.debug("pyaudio not available")

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False
    logger.debug("sounddevice not available")

try:
    import pvporcupine
    HAS_PORCUPINE = True
except ImportError:
    HAS_PORCUPINE = False
    logger.debug("pvporcupine not available")

try:
    import webrtcvad
    HAS_WEBRTC_VAD = True
except ImportError:
    HAS_WEBRTC_VAD = False
    logger.debug("webrtcvad not available")


class AudioBackend(Enum):
    """Audio backend."""
    PYAUDIO = "pyaudio"
    SOUNDDEVICE = "sounddevice"
    AUTO = "auto"


class AudioFormat(Enum):
    """Audio format."""
    INT16 = "int16"
    FLOAT32 = "float32"
    INT32 = "int32"


@dataclass
class AudioDevice:
    """Audio device info."""
    index: int
    name: str
    input_channels: int
    output_channels: int
    default_sample_rate: float
    is_default_input: bool = False
    is_default_output: bool = False


@dataclass
class AudioConfig:
    """Audio stream configuration."""
    sample_rate: int = 16000
    channels: int = 1
    format: AudioFormat = AudioFormat.INT16
    chunk_size: int = 1024
    device_index: Optional[int] = None


class AudioRecorder:
    """Audio recorder."""

    def __init__(self, config: AudioConfig, backend: AudioBackend = AudioBackend.AUTO):
        self.config = config
        self.backend = self._select_backend(backend)
        self._stream = None
        self._recording = False
        self._frames: List[bytes] = []
        self._callback: Optional[Callable[[bytes], None]] = None
        self._thread: Optional[threading.Thread] = None

    def _select_backend(self, backend: AudioBackend) -> str:
        if backend == AudioBackend.AUTO:
            if HAS_SOUNDDEVICE:
                return "sounddevice"
            elif HAS_PYAUDIO:
                return "pyaudio"
            else:
                raise RuntimeError("No audio backend available (need pyaudio or sounddevice)")
        return backend.value

    def list_devices(self) -> List[AudioDevice]:
        """List available audio devices."""
        devices = []

        if self.backend == "sounddevice" and HAS_SOUNDDEVICE:
            for i, dev in enumerate(sd.query_devices()):
                devices.append(AudioDevice(
                    index=i,
                    name=dev['name'],
                    input_channels=dev['max_input_channels'],
                    output_channels=dev['max_output_channels'],
                    default_sample_rate=dev['default_samplerate'],
                ))

        elif self.backend == "pyaudio" and HAS_PYAUDIO:
            pa = pyaudio.PyAudio()
            try:
                for i in range(pa.get_device_count()):
                    info = pa.get_device_info_by_index(i)
                    devices.append(AudioDevice(
                        index=i,
                        name=info['name'],
                        input_channels=int(info['maxInputChannels']),
                        output_channels=int(info['maxOutputChannels']),
                        default_sample_rate=info['defaultSampleRate'],
                    ))
            finally:
                pa.terminate()

        return devices

    def get_default_input(self) -> Optional[AudioDevice]:
        """Get default input device."""
        devices = self.list_devices()
        for d in devices:
            if d.input_channels > 0:
                return d
        return None

    def start(self, callback: Optional[Callable[[bytes], None]] = None) -> bool:
        """Start recording."""
        if self._recording:
            return False

        self._callback = callback
        self._frames = []
        self._recording = True

        if self.backend == "sounddevice":
            return self._start_sounddevice()
        elif self.backend == "pyaudio":
            return self._start_pyaudio()

        return False

    def _start_sounddevice(self) -> bool:
        if not HAS_SOUNDDEVICE:
            return False

        try:
            dtype_map = {
                AudioFormat.INT16: 'int16',
                AudioFormat.FLOAT32: 'float32',
                AudioFormat.INT32: 'int32',
            }

            def audio_callback(indata, frames, time_info, status):
                if status:
                    logger.debug(f"Sounddevice status: {status}")
                if self._recording:
                    data = indata.copy()
                    if self._callback:
                        self._callback(data.tobytes())
                    else:
                        self._frames.append(data.tobytes())

            self._stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype=dtype_map[self.config.format],
                blocksize=self.config.chunk_size,
                device=self.config.device_index,
                callback=audio_callback,
            )
            self._stream.start()
            return True
        except Exception as e:
            logger.error(f"Sounddevice start error: {e}")
            self._recording = False
            return False

    def _start_pyaudio(self) -> bool:
        if not HAS_PYAUDIO:
            return False

        try:
            format_map = {
                AudioFormat.INT16: pyaudio.paInt16,
                AudioFormat.FLOAT32: pyaudio.paFloat32,
                AudioFormat.INT32: pyaudio.paInt32,
            }

            self._pa = pyaudio.PyAudio()
            self._stream = self._pa.open(
                format=format_map[self.config.format],
                channels=self.config.channels,
                rate=self.config.sample_rate,
                input=True,
                input_device_index=self.config.device_index,
                frames_per_buffer=self.config.chunk_size,
                stream_callback=self._pyaudio_callback,
            )
            self._stream.start_stream()
            return True
        except Exception as e:
            logger.error(f"PyAudio start error: {e}")
            self._recording = False
            return False

    def _pyaudio_callback(self, in_data, frame_count, time_info, status):
        if self._recording:
            if self._callback:
                self._callback(in_data)
            else:
                self._frames.append(in_data)
        return (in_data, pyaudio.paContinue)

    def stop(self) -> bytes:
        """Stop recording and return audio data."""
        if not self._recording:
            return b""

        self._recording = False

        if self.backend == "sounddevice" and self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        elif self.backend == "pyaudio" and self._stream:
            self._stream.stop_stream()
            self._stream.close()
            self._stream = None
            if hasattr(self, '_pa'):
                self._pa.terminate()

        # Combine frames
        return b"".join(self._frames)

    def save(self, filepath: Union[str, Path], audio_data: Optional[bytes] = None) -> bool:
        """Save recorded audio to WAV file."""
        data = audio_data if audio_data is not None else b"".join(self._frames)
        if not data:
            return False

        try:
            with wave.open(str(filepath), 'wb') as wf:
                wf.setnchannels(self.config.channels)
                wf.setsampwidth(self._get_sample_width())
                wf.setframerate(self.config.sample_rate)
                wf.writeframes(data)
            return True
        except Exception as e:
            logger.error(f"Save audio error: {e}")
            return False

    def _get_sample_width(self) -> int:
        """Get sample width in bytes."""
        return {
            AudioFormat.INT16: 2,
            AudioFormat.FLOAT32: 4,
            AudioFormat.INT32: 4,
        }[self.config.format]

    @property
    def is_recording(self) -> bool:
        return self._recording


class AudioPlayer:
    """Audio player."""

    def __init__(self, config: AudioConfig, backend: AudioBackend = AudioBackend.AUTO):
        self.config = config
        self.backend = self._select_backend(backend)
        self._stream = None
        self._playing = False

    def _select_backend(self, backend: AudioBackend) -> str:
        if backend == AudioBackend.AUTO:
            if HAS_SOUNDDEVICE:
                return "sounddevice"
            elif HAS_PYAUDIO:
                return "pyaudio"
            else:
                raise RuntimeError("No audio backend available")
        return backend.value

    def play(self, audio_data: bytes, blocking: bool = True) -> bool:
        """Play audio data."""
        if self._playing:
            return False

        self._playing = True

        try:
            if self.backend == "sounddevice":
                return self._play_sounddevice(audio_data, blocking)
            elif self.backend == "pyaudio":
                return self._play_pyaudio(audio_data, blocking)
        except Exception as e:
            logger.error(f"Play error: {e}")
        finally:
            self._playing = False

        return False

    def _play_sounddevice(self, audio_data: bytes, blocking: bool) -> bool:
        if not HAS_SOUNDDEVICE:
            return False

        dtype_map = {
            AudioFormat.INT16: np.int16,
            AudioFormat.FLOAT32: np.float32,
            AudioFormat.INT32: np.int32,
        }

        dtype = dtype_map[self.config.format]
        audio_array = np.frombuffer(audio_data, dtype=dtype)

        if self.config.channels > 1:
            audio_array = audio_array.reshape(-1, self.config.channels)

        sd.play(audio_array, samplerate=self.config.sample_rate, device=self.config.device_index)
        if blocking:
            sd.wait()
        return True

    def _play_pyaudio(self, audio_data: bytes, blocking: bool) -> bool:
        if not HAS_PYAUDIO:
            return False

        format_map = {
            AudioFormat.INT16: pyaudio.paInt16,
            AudioFormat.FLOAT32: pyaudio.paFloat32,
            AudioFormat.INT32: pyaudio.paInt32,
        }

        pa = pyaudio.PyAudio()
        try:
            stream = pa.open(
                format=format_map[self.config.format],
                channels=self.config.channels,
                rate=self.config.sample_rate,
                output=True,
                output_device_index=self.config.device_index,
            )

            chunk_size = self.config.chunk_size * self._get_sample_width() * self.config.channels
            for i in range(0, len(audio_data), chunk_size):
                if not self._playing:
                    break
                stream.write(audio_data[i:i + chunk_size])

            stream.stop_stream()
            stream.close()
            return True
        finally:
            pa.terminate()

    def _get_sample_width(self) -> int:
        return {
            AudioFormat.INT16: 2,
            AudioFormat.FLOAT32: 4,
            AudioFormat.INT32: 4,
        }[self.config.format]

    def play_file(self, filepath: Union[str, Path], blocking: bool = True) -> bool:
        """Play WAV file."""
        try:
            with wave.open(str(filepath), 'rb') as wf:
                # Verify format matches
                if wf.getnchannels() != self.config.channels:
                    logger.warning(f"Channel mismatch: file={wf.getnchannels()}, config={self.config.channels}")
                if wf.getframerate() != self.config.sample_rate:
                    logger.warning(f"Sample rate mismatch: file={wf.getframerate()}, config={self.config.sample_rate}")

                audio_data = wf.readframes(wf.getnframes())
                return self.play(audio_data, blocking)
        except Exception as e:
            logger.error(f"Play file error: {e}")
            return False

    def stop(self):
        """Stop playback."""
        self._playing = False
        if self.backend == "sounddevice" and HAS_SOUNDDEVICE:
            sd.stop()


class VoiceActivityDetector:
    """Voice Activity Detection (VAD)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 30,
        mode: int = 3,  # 0-3, 3=most aggressive
        energy_threshold: float = 0.01,
    ):
        """
        Initialize VAD.

        Args:
            sample_rate: Sample rate (8000, 16000, 32000, 48000)
            frame_duration_ms: Frame duration (10, 20, 30 ms)
            mode: WebRTC VAD aggressiveness (0-3)
            energy_threshold: Energy threshold for simple VAD
        """
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self.mode = mode
        self.energy_threshold = energy_threshold

        self._webrtc_vad = None
        if HAS_WEBRTC_VAD:
            try:
                self._webrtc_vad = webrtcvad.Vad(mode)
            except Exception as e:
                logger.debug(f"WebRTC VAD init failed: {e}")

    def is_speech(self, audio_frame: bytes) -> bool:
        """
        Check if frame contains speech.

        Args:
            audio_frame: Audio frame (must be exactly frame_size samples, 16-bit PCM)

        Returns:
            True if speech detected
        """
        # Try WebRTC VAD first
        if self._webrtc_vad:
            try:
                return self._webrtc_vad.is_speech(audio_frame, self.sample_rate)
            except Exception:
                pass

        # Fallback to energy-based VAD
        return self._energy_vad(audio_frame)

    def _energy_vad(self, audio_frame: bytes) -> bool:
        """Simple energy-based VAD."""
        # Convert to float array
        audio = np.frombuffer(audio_frame, dtype=np.int16).astype(np.float32)
        audio = audio / 32768.0  # Normalize

        # Calculate RMS energy
        energy = np.sqrt(np.mean(audio ** 2))
        return energy > self.energy_threshold

    def process_stream(self, audio_chunks: Generator[bytes, None, None]) -> Generator[tuple[bytes, bool], None, None]:
        """
        Process audio stream with VAD.

        Yields:
            (audio_frame, is_speech)
        """
        buffer = bytearray()
        for chunk in audio_chunks:
            buffer.extend(chunk)

            while len(buffer) >= self.frame_size * 2:  # 2 bytes per sample (int16)
                frame = bytes(buffer[:self.frame_size * 2])
                buffer = buffer[self.frame_size * 2:]

                is_speech = self.is_speech(frame)
                yield frame, is_speech


class WakeWordDetector:
    """Wake word detection using Porcupine."""

    def __init__(
        self,
        access_key: str,
        keywords: Optional[List[str]] = None,
        keyword_paths: Optional[List[str]] = None,
        sensitivities: Optional[List[float]] = None,
    ):
        """
        Initialize wake word detector.

        Args:
            access_key: Picovoice access key
            keywords: Built-in keywords (e.g., ["picovoice", "hey google"])
            keyword_paths: Custom keyword .ppn file paths
            sensitivities: Sensitivity per keyword (0-1)
        """
        if not HAS_PORCUPINE:
            raise RuntimeError("pvporcupine not installed")

        self.access_key = access_key
        self._porcupine = None
        self._init_porcupine(keywords, keyword_paths, sensitivities)

    def _init_porcupine(
        self,
        keywords: Optional[List[str]],
        keyword_paths: Optional[List[str]],
        sensitivities: Optional[List[float]],
    ):
        try:
            self._porcupine = pvporcupine.create(
                access_key=self.access_key,
                keywords=keywords,
                keyword_paths=keyword_paths,
                sensitivities=sensitivities,
            )
            logger.info(f"Porcupine initialized: frame_length={self._porcupine.frame_length}, "
                       f"sample_rate={self._porcupine.sample_rate}")
        except Exception as e:
            logger.error(f"Porcupine init error: {e}")
            raise

    @property
    def frame_length(self) -> int:
        return self._porcupine.frame_length if self._porcupine else 512

    @property
    def sample_rate(self) -> int:
        return self._porcupine.sample_rate if self._porcupine else 16000

    def process(self, audio_frame: bytes) -> int:
        """
        Process audio frame for wake word.

        Args:
            audio_frame: Audio frame (int16, frame_length samples)

        Returns:
            Keyword index if detected, -1 otherwise
        """
        if not self._porcupine:
            return -1

        try:
            # Convert to int16 array
            pcm = np.frombuffer(audio_frame, dtype=np.int16)
            if len(pcm) != self.frame_length:
                logger.warning(f"Frame length mismatch: got {len(pcm)}, expected {self.frame_length}")
                return -1

            return self._porcupine.process(pcm)
        except Exception as e:
            logger.error(f"Porcupine process error: {e}")
            return -1

    def delete(self):
        """Clean up resources."""
        if self._porcupine:
            self._porcupine.delete()
            self._porcupine = None


class AudioIO:
    """
    High-level audio I/O manager.

    Combines recorder, player, VAD, and wake-word detection.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 1024,
        format: AudioFormat = AudioFormat.INT16,
        backend: AudioBackend = AudioBackend.AUTO,
    ):
        self.config = AudioConfig(
            sample_rate=sample_rate,
            channels=channels,
            format=format,
            chunk_size=chunk_size,
        )
        self.backend = backend

        self.recorder = AudioRecorder(self.config, backend)
        self.player = AudioPlayer(self.config, backend)
        self.vad = VoiceActivityDetector(sample_rate=sample_rate)
        self._wake_word: Optional[WakeWordDetector] = None

    @property
    def wake_word(self) -> Optional[WakeWordDetector]:
        return self._wake_word

    def init_wake_word(
        self,
        access_key: str,
        keywords: Optional[List[str]] = None,
        keyword_paths: Optional[List[str]] = None,
        sensitivities: Optional[List[float]] = None,
    ) -> WakeWordDetector:
        """Initialize wake word detector."""
        self._wake_word = WakeWordDetector(access_key, keywords, keyword_paths, sensitivities)
        return self._wake_word

    def record(
        self,
        duration: float,
        callback: Optional[Callable[[bytes], None]] = None,
    ) -> bytes:
        """
        Record audio for specified duration.

        Args:
            duration: Recording duration in seconds
            callback: Optional callback for streaming chunks

        Returns:
            Recorded audio data
        """
        self.recorder.start(callback)
        time.sleep(duration)
        return self.recorder.stop()

    def record_to_file(
        self,
        filepath: Union[str, Path],
        duration: float,
    ) -> bool:
        """Record audio directly to file."""
        audio_data = self.record(duration)
        return self.recorder.save(filepath, audio_data)

    def play(self, audio_data: bytes, blocking: bool = True) -> bool:
        """Play audio data."""
        return self.player.play(audio_data, blocking)

    def play_file(self, filepath: Union[str, Path], blocking: bool = True) -> bool:
        """Play audio file."""
        return self.player.play_file(filepath, blocking)

    def stream_record(
        self,
        callback: Callable[[bytes], None],
        stop_event: Optional[threading.Event] = None,
    ) -> threading.Thread:
        """
        Start continuous recording with callback.

        Args:
            callback: Called with each audio chunk
            stop_event: Event to signal stop

        Returns:
            Thread (call .join() to wait)
        """
        stop_event = stop_event or threading.Event()

        def record_loop():
            self.recorder.start(callback)
            stop_event.wait()
            self.recorder.stop()

        thread = threading.Thread(target=record_loop, daemon=True)
        thread.start()
        return thread

    def detect_wake_word(
        self,
        callback: Callable[[int], None],
        stop_event: Optional[threading.Event] = None,
    ) -> threading.Thread:
        """
        Continuous wake word detection.

        Args:
            callback: Called with keyword index when detected
            stop_event: Event to signal stop

        Returns:
            Thread
        """
        if not self._wake_word:
            raise RuntimeError("Wake word not initialized")

        stop_event = stop_event or threading.Event()

        def detect_loop():
            # Use recorder with callback
            def audio_callback(data: bytes):
                if not stop_event.is_set():
                    # Process in frames
                    frame_size = self._wake_word.frame_length * 2
                    for i in range(0, len(data), frame_size):
                        frame = data[i:i + frame_size]
                        if len(frame) == frame_size:
                            result = self._wake_word.process(frame)
                            if result >= 0:
                                callback(result)

            self.recorder.start(audio_callback)
            stop_event.wait()
            self.recorder.stop()

        thread = threading.Thread(target=detect_loop, daemon=True)
        thread.start()
        return thread


# Convenience functions
def record_audio(
    duration: float,
    sample_rate: int = 16000,
    filepath: Optional[Union[str, Path]] = None,
) -> bytes:
    """Quick audio recording."""
    audio = AudioIO(sample_rate=sample_rate)
    data = audio.record(duration)
    if filepath:
        audio.recorder.save(filepath, data)
    return data


def play_audio(
    audio_data: bytes,
    sample_rate: int = 16000,
) -> bool:
    """Quick audio playback."""
    audio = AudioIO(sample_rate=sample_rate)
    return audio.play(audio_data)


def play_file(filepath: Union[str, Path]) -> bool:
    """Quick file playback."""
    audio = AudioIO()
    return audio.play_file(filepath)