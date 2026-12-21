"""
P16-T6: System Telemetry

Provides system metrics monitoring:
- CPU usage (per-core, total, frequency)
- RAM/Swap usage
- GPU usage (NVIDIA via nvidia-ml-py, AMD/Intel via gpustat)
- Battery status
- Thermal sensors
- Network I/O
- Disk I/O
- Streaming with thresholds and callbacks
"""

import os
import sys
import platform
import time
import threading
import logging
from typing import Optional, List, Dict, Any, Callable, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from collections import deque

logger = logging.getLogger("system_telemetry")

# Optional imports
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    logger.warning("psutil not available, limited telemetry")

try:
    import gpustat
    HAS_GPUSTAT = True
except ImportError:
    HAS_GPUSTAT = False
    logger.debug("gpustat not available")

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False
    logger.debug("nvidia-ml-py not available")


class TelemetryType(Enum):
    """Telemetry metric types."""
    CPU = "cpu"
    MEMORY = "memory"
    GPU = "gpu"
    BATTERY = "battery"
    THERMAL = "thermal"
    NETWORK = "network"
    DISK = "disk"
    PROCESS = "process"


@dataclass
class CPUMetrics:
    """CPU metrics."""
    percent_total: float
    percent_per_core: List[float]
    freq_current: float
    freq_min: float
    freq_max: float
    count_logical: int
    count_physical: int
    load_avg_1m: float
    load_avg_5m: float
    load_avg_15m: float
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class MemoryMetrics:
    """Memory metrics."""
    total: int
    available: int
    used: int
    free: int
    percent: float
    swap_total: int
    swap_used: int
    swap_free: int
    swap_percent: float
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class GPUMetrics:
    """GPU metrics."""
    index: int
    name: str
    uuid: str
    memory_total: int
    memory_used: int
    memory_free: int
    memory_percent: float
    gpu_utilization: float
    memory_utilization: float
    temperature: Optional[float]
    power_draw: Optional[float]
    power_limit: Optional[float]
    fan_speed: Optional[float]
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class BatteryMetrics:
    """Battery metrics."""
    percent: float
    charging: bool
    plugged: bool
    time_remaining: Optional[float]  # seconds
    capacity: Optional[int]  # mAh
    voltage: Optional[float]  # volts
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ThermalMetrics:
    """Thermal sensor metrics."""
    sensors: Dict[str, float]  # name -> temperature (Celsius)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class NetworkMetrics:
    """Network I/O metrics."""
    bytes_sent: int
    bytes_recv: int
    packets_sent: int
    packets_recv: int
    errin: int
    errout: int
    dropin: int
    dropout: int
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class DiskMetrics:
    """Disk I/O metrics."""
    read_bytes: int
    write_bytes: int
    read_count: int
    write_count: int
    read_time: int
    write_time: int
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ProcessMetrics:
    """Process metrics."""
    pid: int
    name: str
    cpu_percent: float
    memory_percent: float
    memory_rss: int
    memory_vms: int
    threads: int
    status: str
    timestamp: datetime = field(default_factory=datetime.now)


class Threshold:
    """Threshold configuration for alerts."""

    def __init__(
        self,
        metric: str,
        warning: Optional[float] = None,
        critical: Optional[float] = None,
        callback: Optional[Callable[[str, float, str], None]] = None,
    ):
        """
        Initialize threshold.

        Args:
            metric: Metric name (e.g., "cpu.percent_total", "memory.percent", "gpu.0.temperature")
            warning: Warning threshold value
            critical: Critical threshold value
            callback: Callback(level, value, metric) when threshold crossed
        """
        self.metric = metric
        self.warning = warning
        self.critical = critical
        self.callback = callback
        self._last_level = "normal"

    def check(self, value: float) -> Optional[str]:
        """Check value against thresholds. Returns level if crossed."""
        level = "normal"
        if self.critical is not None and value >= self.critical:
            level = "critical"
        elif self.warning is not None and value >= self.warning:
            level = "warning"

        if level != self._last_level and level != "normal":
            self._last_level = level
            if self.callback:
                try:
                    self.callback(level, value, self.metric)
                except Exception as e:
                    logger.debug(f"Threshold callback error: {e}")
            return level
        elif level == "normal":
            self._last_level = "normal"
        return None


class SystemTelemetry:
    """
    System telemetry collector with streaming and threshold alerts.

    Features:
    - CPU, Memory, GPU, Battery, Thermal monitoring
    - Configurable polling interval
    - Threshold-based alerts with callbacks
    - History buffer
    - Async streaming support
    """

    def __init__(
        self,
        interval: float = 1.0,
        history_size: int = 1000,
        enable_gpu: bool = True,
        enable_battery: bool = True,
        enable_thermal: bool = True,
        enable_network: bool = True,
        enable_disk: bool = True,
        enable_processes: bool = False,
        top_processes: int = 10,
    ):
        """
        Initialize system telemetry.

        Args:
            interval: Polling interval in seconds
            history_size: Maximum history entries per metric
            enable_gpu: Enable GPU monitoring
            enable_battery: Enable battery monitoring
            enable_thermal: Enable thermal monitoring
            enable_network: Enable network I/O monitoring
            enable_disk: Enable disk I/O monitoring
            enable_processes: Enable process monitoring
            top_processes: Number of top processes to track
        """
        if not HAS_PSUTIL:
            raise RuntimeError("psutil is required for system telemetry")

        self.interval = interval
        self.history_size = history_size
        self.enable_gpu = enable_gpu
        self.enable_battery = enable_battery
        self.enable_thermal = enable_thermal
        self.enable_network = enable_network
        self.enable_disk = enable_disk
        self.enable_processes = enable_processes
        self.top_processes = top_processes

        # History buffers
        self._cpu_history: deque[CPUMetrics] = deque(maxlen=history_size)
        self._memory_history: deque[MemoryMetrics] = deque(maxlen=history_size)
        self._gpu_history: Dict[int, deque[GPUMetrics]] = {}
        self._battery_history: deque[BatteryMetrics] = deque(maxlen=history_size)
        self._thermal_history: deque[ThermalMetrics] = deque(maxlen=history_size)
        self._network_history: deque[NetworkMetrics] = deque(maxlen=history_size)
        self._disk_history: deque[DiskMetrics] = deque(maxlen=history_size)
        self._process_history: deque[List[ProcessMetrics]] = deque(maxlen=history_size)

        # Thresholds
        self._thresholds: List[Threshold] = []

        # Callbacks
        self._metric_callbacks: Dict[str, List[Callable]] = {}
        self._any_callback: List[Callable] = []

        # Monitoring
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitor = threading.Event()
        self._lock = threading.RLock()

        # Initialize GPU
        self._gpu_available = False
        self._gpu_count = 0
        self._init_gpu()

        # Previous network/disk stats for delta calculation
        self._prev_net_io = None
        self._prev_disk_io = None
        self._prev_cpu_times = None

    def _init_gpu(self):
        """Initialize GPU monitoring."""
        if not self.enable_gpu:
            return

        # Try NVML first (NVIDIA)
        if HAS_NVML:
            try:
                pynvml.nvmlInit()
                self._gpu_count = pynvml.nvmlDeviceGetCount()
                self._gpu_available = True
                logger.info(f"NVML initialized: {self._gpu_count} NVIDIA GPU(s)")
                return
            except Exception as e:
                logger.debug(f"NVML init failed: {e}")

        # Try gpustat
        if HAS_GPUSTAT:
            try:
                gpus = gpustat.GPUStatCollection.new_query()
                self._gpu_count = len(gpus)
                self._gpu_available = True
                logger.info(f"gpustat initialized: {self._gpu_count} GPU(s)")
                return
            except Exception as e:
                logger.debug(f"gpustat init failed: {e}")

        logger.info("No GPU monitoring available")

    def add_threshold(
        self,
        metric: str,
        warning: Optional[float] = None,
        critical: Optional[float] = None,
        callback: Optional[Callable[[str, float, str], None]] = None,
    ) -> Threshold:
        """Add a threshold alert."""
        threshold = Threshold(metric, warning, critical, callback)
        with self._lock:
            self._thresholds.append(threshold)
        return threshold

    def remove_threshold(self, threshold: Threshold) -> bool:
        """Remove a threshold."""
        with self._lock:
            if threshold in self._thresholds:
                self._thresholds.remove(threshold)
                return True
        return False

    def on_metric(self, metric_type: str, callback: Callable[[Any], None]) -> Callable[[], None]:
        """Register callback for specific metric type."""
        if metric_type not in self._metric_callbacks:
            self._metric_callbacks[metric_type] = []
        self._metric_callbacks[metric_type].append(callback)

        def unregister():
            if callback in self._metric_callbacks.get(metric_type, []):
                self._metric_callbacks[metric_type].remove(callback)
        return unregister

    def on_any(self, callback: Callable[[str, Any], None]) -> Callable[[], None]:
        """Register callback for any metric."""
        self._any_callback.append(callback)

        def unregister():
            if callback in self._any_callback:
                self._any_callback.remove(callback)
        return unregister

    def _collect_cpu(self) -> CPUMetrics:
        """Collect CPU metrics."""
        cpu_percent = psutil.cpu_percent(interval=None, percpu=True)
        cpu_freq = psutil.cpu_freq()
        load_avg = psutil.getloadavg() if hasattr(psutil, 'getloadavg') else (0, 0, 0)

        return CPUMetrics(
            percent_total=sum(cpu_percent) / len(cpu_percent) if cpu_percent else 0,
            percent_per_core=cpu_percent,
            freq_current=cpu_freq.current if cpu_freq else 0,
            freq_min=cpu_freq.min if cpu_freq else 0,
            freq_max=cpu_freq.max if cpu_freq else 0,
            count_logical=psutil.cpu_count(logical=True),
            count_physical=psutil.cpu_count(logical=False),
            load_avg_1m=load_avg[0],
            load_avg_5m=load_avg[1],
            load_avg_15m=load_avg[2],
        )

    def _collect_memory(self) -> MemoryMetrics:
        """Collect memory metrics."""
        mem = psutil.virtual_memory()
        swap = psutil.swap_memory()

        return MemoryMetrics(
            total=mem.total,
            available=mem.available,
            used=mem.used,
            free=mem.free,
            percent=mem.percent,
            swap_total=swap.total,
            swap_used=swap.used,
            swap_free=swap.free,
            swap_percent=swap.percent,
        )

    def _collect_gpu(self) -> List[GPUMetrics]:
        """Collect GPU metrics."""
        gpus = []

        if HAS_NVML and self._gpu_available:
            try:
                for i in range(self._gpu_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)

                    # Memory
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

                    # Utilization
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)

                    # Temperature
                    try:
                        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                    except Exception:
                        temp = None

                    # Power
                    try:
                        power_draw = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW to W
                    except Exception:
                        power_draw = None

                    try:
                        power_limit = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(handle)[1] / 1000.0
                    except Exception:
                        power_limit = None

                    # Fan speed
                    try:
                        fan_speed = pynvml.nvmlDeviceGetFanSpeed(handle)
                    except Exception:
                        fan_speed = None

                    # Name and UUID
                    name = pynvml.nvmlDeviceGetName(handle).decode('utf-8')
                    uuid = pynvml.nvmlDeviceGetUUID(handle).decode('utf-8')

                    gpus.append(GPUMetrics(
                        index=i,
                        name=name,
                        uuid=uuid,
                        memory_total=mem_info.total,
                        memory_used=mem_info.used,
                        memory_free=mem_info.free,
                        memory_percent=(mem_info.used / mem_info.total * 100) if mem_info.total else 0,
                        gpu_utilization=util.gpu,
                        memory_utilization=util.memory,
                        temperature=temp,
                        power_draw=power_draw,
                        power_limit=power_limit,
                        fan_speed=fan_speed,
                    ))
            except Exception as e:
                logger.debug(f"NVML GPU collect error: {e}")

        elif HAS_GPUSTAT and self._gpu_available:
            try:
                gpu_stats = gpustat.GPUStatCollection.new_query()
                for gpu in gpu_stats:
                    gpus.append(GPUMetrics(
                        index=gpu.index,
                        name=gpu.name,
                        uuid=gpu.uuid or "",
                        memory_total=gpu.memory_total * 1024 * 1024,  # MB to bytes
                        memory_used=gpu.memory_used * 1024 * 1024,
                        memory_free=(gpu.memory_total - gpu.memory_used) * 1024 * 1024,
                        memory_percent=gpu.memory_util,
                        gpu_utilization=gpu.utilization,
                        memory_utilization=gpu.memory_util,
                        temperature=gpu.temperature,
                        power_draw=None,
                        power_limit=None,
                        fan_speed=None,
                    ))
            except Exception as e:
                logger.debug(f"gpustat collect error: {e}")

        return gpus

    def _collect_battery(self) -> Optional[BatteryMetrics]:
        """Collect battery metrics."""
        if not self.enable_battery:
            return None

        try:
            battery = psutil.sensors_battery()
            if battery is None:
                return None

            return BatteryMetrics(
                percent=battery.percent,
                charging=battery.power_plugged,
                plugged=battery.power_plugged,
                time_remaining=battery.secsleft if battery.secsleft != psutil.POWER_TIME_UNLIMITED else None,
                capacity=None,  # Not available via psutil
                voltage=None,
            )
        except Exception as e:
            logger.debug(f"Battery collect error: {e}")
            return None

    def _collect_thermal(self) -> Optional[ThermalMetrics]:
        """Collect thermal sensor metrics."""
        if not self.enable_thermal:
            return None

        try:
            temps = psutil.sensors_temperatures()
            if not temps:
                return None

            sensors = {}
            for name, entries in temps.items():
                for entry in entries:
                    label = entry.label or name
                    sensors[f"{name}.{label}"] = entry.current

            return ThermalMetrics(sensors=sensors)
        except Exception as e:
            logger.debug(f"Thermal collect error: {e}")
            return None

    def _collect_network(self) -> Optional[NetworkMetrics]:
        """Collect network I/O metrics."""
        if not self.enable_network:
            return None

        try:
            net_io = psutil.net_io_counters()
            return NetworkMetrics(
                bytes_sent=net_io.bytes_sent,
                bytes_recv=net_io.bytes_recv,
                packets_sent=net_io.packets_sent,
                packets_recv=net_io.packets_recv,
                errin=net_io.errin,
                errout=net_io.errout,
                dropin=net_io.dropin,
                dropout=net_io.dropout,
            )
        except Exception as e:
            logger.debug(f"Network collect error: {e}")
            return None

    def _collect_disk(self) -> Optional[DiskMetrics]:
        """Collect disk I/O metrics."""
        if not self.enable_disk:
            return None

        try:
            disk_io = psutil.disk_io_counters()
            if disk_io is None:
                return None

            return DiskMetrics(
                read_bytes=disk_io.read_bytes,
                write_bytes=disk_io.write_bytes,
                read_count=disk_io.read_count,
                write_count=disk_io.write_count,
                read_time=disk_io.read_time,
                write_time=disk_io.write_time,
            )
        except Exception as e:
            logger.debug(f"Disk collect error: {e}")
            return None

    def _collect_processes(self) -> List[ProcessMetrics]:
        """Collect top process metrics."""
        if not self.enable_processes:
            return []

        processes = []
        try:
            for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent',
                                              'memory_info', 'num_threads', 'status']):
                try:
                    info = proc.info
                    mem_info = info['memory_info']
                    processes.append(ProcessMetrics(
                        pid=info['pid'],
                        name=info['name'] or "",
                        cpu_percent=info['cpu_percent'] or 0,
                        memory_percent=info['memory_percent'] or 0,
                        memory_rss=mem_info.rss if mem_info else 0,
                        memory_vms=mem_info.vms if mem_info else 0,
                        threads=info['num_threads'] or 0,
                        status=info['status'] or "",
                    ))
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            # Sort by CPU usage and take top N
            processes.sort(key=lambda p: p.cpu_percent, reverse=True)
            return processes[:self.top_processes]
        except Exception as e:
            logger.debug(f"Process collect error: {e}")
            return []

    def _check_thresholds(self, metrics: Dict[str, Any]):
        """Check all thresholds against collected metrics."""
        with self._lock:
            thresholds = list(self._thresholds)

        for threshold in thresholds:
            # Navigate metric path (e.g., "cpu.percent_total")
            value = metrics
            for part in threshold.metric.split('.'):
                if isinstance(value, dict):
                    value = value.get(part)
                elif hasattr(value, part):
                    value = getattr(value, part)
                else:
                    value = None
                    break

            if value is not None and isinstance(value, (int, float)):
                threshold.check(float(value))

    def collect_all(self) -> Dict[str, Any]:
        """Collect all metrics once."""
        metrics = {}

        # CPU
        cpu = self._collect_cpu()
        metrics['cpu'] = cpu
        self._cpu_history.append(cpu)

        # Memory
        memory = self._collect_memory()
        metrics['memory'] = memory
        self._memory_history.append(memory)

        # GPU
        gpus = self._collect_gpu()
        metrics['gpu'] = gpus
        for gpu in gpus:
            if gpu.index not in self._gpu_history:
                self._gpu_history[gpu.index] = deque(maxlen=self.history_size)
            self._gpu_history[gpu.index].append(gpu)

        # Battery
        battery = self._collect_battery()
        if battery:
            metrics['battery'] = battery
            self._battery_history.append(battery)

        # Thermal
        thermal = self._collect_thermal()
        if thermal:
            metrics['thermal'] = thermal
            self._thermal_history.append(thermal)

        # Network
        network = self._collect_network()
        if network:
            metrics['network'] = network
            self._network_history.append(network)

        # Disk
        disk = self._collect_disk()
        if disk:
            metrics['disk'] = disk
            self._disk_history.append(disk)

        # Processes
        processes = self._collect_processes()
        if processes:
            metrics['processes'] = processes
            self._process_history.append(processes)

        # Check thresholds
        self._check_thresholds(metrics)

        # Trigger callbacks
        for metric_type, value in metrics.items():
            for cb in self._metric_callbacks.get(metric_type, []):
                try:
                    cb(value)
                except Exception as e:
                    logger.debug(f"Metric callback error: {e}")
            for cb in self._any_callback:
                try:
                    cb(metric_type, value)
                except Exception as e:
                    logger.debug(f"Any callback error: {e}")

        return metrics

    def _monitor_loop(self):
        """Background monitoring loop."""
        while not self._stop_monitor.is_set():
            try:
                self.collect_all()
            except Exception as e:
                logger.error(f"Telemetry collect error: {e}")
            self._stop_monitor.wait(self.interval)

    def start(self):
        """Start background monitoring."""
        if self._monitor_thread and self._monitor_thread.is_alive():
            return

        self._stop_monitor.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("System telemetry monitoring started")

    def stop(self):
        """Stop background monitoring."""
        self._stop_monitor.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5.0)
        logger.info("System telemetry monitoring stopped")

    def get_cpu_history(self, limit: Optional[int] = None) -> List[CPUMetrics]:
        """Get CPU history."""
        with self._lock:
            history = list(self._cpu_history)
        return history[-limit:] if limit else history

    def get_memory_history(self, limit: Optional[int] = None) -> List[MemoryMetrics]:
        """Get memory history."""
        with self._lock:
            history = list(self._memory_history)
        return history[-limit:] if limit else history

    def get_gpu_history(self, gpu_index: int, limit: Optional[int] = None) -> List[GPUMetrics]:
        """Get GPU history for specific GPU."""
        with self._lock:
            history = list(self._gpu_history.get(gpu_index, []))
        return history[-limit:] if limit else history

    def get_battery_history(self, limit: Optional[int] = None) -> List[BatteryMetrics]:
        """Get battery history."""
        with self._lock:
            history = list(self._battery_history)
        return history[-limit:] if limit else history

    def get_thermal_history(self, limit: Optional[int] = None) -> List[ThermalMetrics]:
        """Get thermal history."""
        with self._lock:
            history = list(self._thermal_history)
        return history[-limit:] if limit else history

    def get_latest(self) -> Dict[str, Any]:
        """Get latest metrics snapshot."""
        return {
            'cpu': self._cpu_history[-1] if self._cpu_history else None,
            'memory': self._memory_history[-1] if self._memory_history else None,
            'gpu': [h[-1] for h in self._gpu_history.values() if h],
            'battery': self._battery_history[-1] if self._battery_history else None,
            'thermal': self._thermal_history[-1] if self._thermal_history else None,
            'network': self._network_history[-1] if self._network_history else None,
            'disk': self._disk_history[-1] if self._disk_history else None,
            'processes': self._process_history[-1] if self._process_history else None,
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


# Convenience functions
_default_telemetry: Optional[SystemTelemetry] = None


def get_telemetry(**kwargs) -> SystemTelemetry:
    """Get or create default telemetry instance."""
    global _default_telemetry
    if _default_telemetry is None:
        _default_telemetry = SystemTelemetry(**kwargs)
    return _default_telemetry


def get_system_info() -> Dict[str, Any]:
    """Get static system information."""
    if not HAS_PSUTIL:
        return {}

    return {
        'platform': platform.platform(),
        'system': platform.system(),
        'release': platform.release(),
        'version': platform.version(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'cpu_count_logical': psutil.cpu_count(logical=True),
        'cpu_count_physical': psutil.cpu_count(logical=False),
        'memory_total': psutil.virtual_memory().total,
        'disk_partitions': [
            {
                'device': p.device,
                'mountpoint': p.mountpoint,
                'fstype': p.fstype,
            }
            for p in psutil.disk_partitions()
        ],
        'network_interfaces': list(psutil.net_if_addrs().keys()),
        'boot_time': psutil.boot_time(),
    }