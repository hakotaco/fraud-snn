from __future__ import annotations

import re
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import psutil
except ModuleNotFoundError:
    psutil = None


@dataclass
class _GpuSample:
    util_percent: float
    memory_used_mb: float
    power_w: float


@dataclass
class _CpuEnergyDomain:
    name: str
    energy_uj_path: Path
    max_energy_uj: float | None


@dataclass
class _CpuEnergyReadResult:
    total_uj: float | None
    error: str | None


class PerformanceTracker:
    """Lightweight runtime sampler for model training observability.

    Captures host CPU metrics via psutil when available, CPU package energy via
    Linux RAPL when available, and GPU metrics via `nvidia-smi` when available,
    without touching model behavior.
    """

    def __init__(
        self,
        sample_interval_seconds: float = 1.0,
        enable_gpu_sampling: bool = True,
    ) -> None:
        if sample_interval_seconds <= 0.0:
            raise ValueError("sample_interval_seconds must be > 0")

        self.sample_interval_seconds = float(sample_interval_seconds)
        self.enable_gpu_sampling = bool(enable_gpu_sampling)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._started = False
        self._start_time: float | None = None
        self._end_time: float | None = None

        self._process = psutil.Process() if psutil is not None else None

        self._cpu_percent_total_samples: list[float] = []
        self._process_cpu_percent_samples: list[float] = []
        self._process_rss_mb_samples: list[float] = []

        self._cpu_metrics_available = psutil is not None
        self._cpu_metrics_unavailable_reason: str | None = (
            None if psutil is not None else "psutil not installed"
        )

        self._cpu_energy_domains = self._discover_cpu_energy_domains()
        initial_energy = self._read_cpu_energy_total_uj()
        self._cpu_power_available = initial_energy.total_uj is not None
        self._cpu_power_unavailable_reason: str | None = (
            None
            if self._cpu_power_available
            else (
                initial_energy.error
                or "RAPL energy counters unavailable"
            )
        )
        self._cpu_power_w_samples: list[float] = []
        self._cpu_power_timestamp_samples: list[float] = []
        self._cpu_energy_total_uj_last: float | None = initial_energy.total_uj
        self._cpu_energy_timestamp_last: float | None = None

        self._gpu_available = False
        self._gpu_unavailable_reason: str | None = None
        self._gpu_util_samples: list[float] = []
        self._gpu_memory_used_mb_samples: list[float] = []
        self._gpu_power_w_samples: list[float] = []
        self._gpu_power_timestamp_samples: list[float] = []

        self._phase_start_times: dict[str, float] = {}
        self._phase_durations_seconds: dict[str, float] = {}

    def start(self) -> None:
        if self._started:
            return

        self._started = True
        self._start_time = time.perf_counter()

        # Prime percent counters before sampling loop.
        if psutil is not None:
            psutil.cpu_percent(interval=None)
            if self._process is not None:
                self._process.cpu_percent(interval=None)

        if self._cpu_power_available:
            self._cpu_energy_timestamp_last = self._start_time

        if self.enable_gpu_sampling:
            self._gpu_available, self._gpu_unavailable_reason = self._probe_gpu_available()

        self._thread = threading.Thread(target=self._sampling_loop, name="performance-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._started:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sample_interval_seconds * 2.0))
        self._end_time = time.perf_counter()

        # Close any still-open phases at stop time.
        with self._lock:
            now = self._end_time
            for phase_name, phase_start in list(self._phase_start_times.items()):
                self._phase_durations_seconds[phase_name] = (
                    self._phase_durations_seconds.get(phase_name, 0.0) + (now - phase_start)
                )
                self._phase_start_times.pop(phase_name, None)

    def mark_phase_start(self, phase_name: str) -> None:
        now = time.perf_counter()
        with self._lock:
            if phase_name in self._phase_start_times:
                return
            self._phase_start_times[phase_name] = now

    def mark_phase_end(self, phase_name: str) -> None:
        now = time.perf_counter()
        with self._lock:
            phase_start = self._phase_start_times.pop(phase_name, None)
            if phase_start is None:
                return
            self._phase_durations_seconds[phase_name] = (
                self._phase_durations_seconds.get(phase_name, 0.0) + (now - phase_start)
            )

    def to_summary(self) -> dict[str, Any]:
        total_wall_clock_seconds = 0.0
        if self._start_time is not None:
            end = self._end_time if self._end_time is not None else time.perf_counter()
            total_wall_clock_seconds = end - self._start_time

        return {
            "sampling_interval_seconds": self.sample_interval_seconds,
            "availability": {
                "cpu_metrics": self._cpu_metrics_available,
                "cpu_metrics_unavailable_reason": self._cpu_metrics_unavailable_reason,
                "cpu_power_metrics": self._cpu_power_available,
                "cpu_power_unavailable_reason": self._cpu_power_unavailable_reason,
                "gpu_metrics": self._gpu_available,
                "gpu_unavailable_reason": self._gpu_unavailable_reason,
            },
            "samples_collected": {
                "cpu": len(self._cpu_percent_total_samples),
                "cpu_power": len(self._cpu_power_w_samples),
                "gpu": len(self._gpu_util_samples),
            },
            "wall_clock_seconds": {
                "total_run": total_wall_clock_seconds,
                "phases": dict(self._phase_durations_seconds),
            },
            "cpu_percent_total": self._summarize_series(self._cpu_percent_total_samples),
            "process_cpu_percent": self._summarize_series(self._process_cpu_percent_samples),
            "process_rss_mb": self._summarize_series(self._process_rss_mb_samples),
            "cpu_power_w": self._summarize_series(self._cpu_power_w_samples),
            "cpu_energy_wh": self._integrate_energy_wh(
                self._cpu_power_w_samples,
                self._cpu_power_timestamp_samples,
            ),
            "gpu_util_percent": self._summarize_series(self._gpu_util_samples),
            "gpu_memory_used_mb": self._summarize_series(self._gpu_memory_used_mb_samples),
            "gpu_power_w": self._summarize_series(self._gpu_power_w_samples),
            "gpu_energy_wh": self._integrate_energy_wh(
                self._gpu_power_w_samples,
                self._gpu_power_timestamp_samples,
            ),
        }

    def _sampling_loop(self) -> None:
        while not self._stop_event.is_set():
            now = time.perf_counter()

            cpu_percent_total = None
            process_cpu_percent = None
            process_rss_mb = None
            if psutil is not None:
                cpu_percent_total = float(psutil.cpu_percent(interval=None))
                if self._process is not None:
                    process_cpu_percent = float(self._process.cpu_percent(interval=None))
                    process_rss_mb = float(
                        self._process.memory_info().rss / (1024.0 * 1024.0)
                    )

            cpu_power_w = self._sample_cpu_power(now)

            gpu_sample = self._sample_gpu(now) if self._gpu_available else None

            with self._lock:
                if cpu_percent_total is not None:
                    self._cpu_percent_total_samples.append(cpu_percent_total)
                if process_cpu_percent is not None:
                    self._process_cpu_percent_samples.append(process_cpu_percent)
                if process_rss_mb is not None:
                    self._process_rss_mb_samples.append(process_rss_mb)
                if cpu_power_w is not None:
                    self._cpu_power_w_samples.append(cpu_power_w)
                    self._cpu_power_timestamp_samples.append(now)

                if gpu_sample is not None:
                    self._gpu_util_samples.append(gpu_sample.util_percent)
                    self._gpu_memory_used_mb_samples.append(gpu_sample.memory_used_mb)
                    self._gpu_power_w_samples.append(gpu_sample.power_w)
                    self._gpu_power_timestamp_samples.append(now)

            # Event-aware sleep to keep stop responsive.
            self._stop_event.wait(timeout=self.sample_interval_seconds)

    def _probe_gpu_available(self) -> tuple[bool, str | None]:
        ok, _, err = self._run_nvidia_smi([
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        if ok:
            return True, None
        return False, err or "nvidia-smi unavailable"

    def _sample_gpu(self, now: float) -> _GpuSample | None:
        ok, out, _ = self._run_nvidia_smi([
            "--query-gpu=utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
        ])
        if not ok:
            return None

        first_line = out.splitlines()[0].strip() if out else ""
        if not first_line:
            return None

        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return None

        try:
            util = float(parts[0])
            memory_used = float(parts[1])
            power_w = float(parts[2])
        except ValueError:
            return None

        # Reject clearly invalid power readings.
        if power_w < 0.0:
            power_w = 0.0

        return _GpuSample(util_percent=util, memory_used_mb=memory_used, power_w=power_w)

    def _discover_cpu_energy_domains(self) -> list[_CpuEnergyDomain]:
        powercap_root = Path("/sys/class/powercap")
        if not powercap_root.exists():
            return []

        preferred_roots = sorted(powercap_root.glob("intel-rapl:[0-9]*"))
        if not preferred_roots:
            preferred_roots = sorted(powercap_root.glob("intel-rapl-mmio:[0-9]*"))

        domains: list[_CpuEnergyDomain] = []
        top_level_pattern = re.compile(r"^(intel-rapl|intel-rapl-mmio):\d+$")
        for domain_dir in preferred_roots:
            if not top_level_pattern.match(domain_dir.name):
                continue

            energy_uj_path = domain_dir / "energy_uj"
            if not energy_uj_path.exists():
                continue

            name_path = domain_dir / "name"
            max_energy_path = domain_dir / "max_energy_range_uj"
            try:
                domain_name = (
                    name_path.read_text(encoding="utf-8").strip()
                    if name_path.exists()
                    else domain_dir.name
                )
                max_energy_uj = (
                    float(max_energy_path.read_text(encoding="utf-8").strip())
                    if max_energy_path.exists()
                    else None
                )
            except OSError:
                continue

            domains.append(
                _CpuEnergyDomain(
                    name=domain_name or domain_dir.name,
                    energy_uj_path=energy_uj_path,
                    max_energy_uj=max_energy_uj,
                )
            )

        return domains

    def _read_cpu_energy_total_uj(self) -> _CpuEnergyReadResult:
        if not self._cpu_energy_domains:
            return _CpuEnergyReadResult(
                total_uj=None,
                error="RAPL energy counters unavailable",
            )

        total = 0.0
        for domain in self._cpu_energy_domains:
            try:
                energy_uj = float(domain.energy_uj_path.read_text(encoding="utf-8").strip())
            except OSError as exc:
                return _CpuEnergyReadResult(
                    total_uj=None,
                    error=f"failed to read {domain.energy_uj_path}: {exc.strerror or exc}",
                )
            total += energy_uj
        return _CpuEnergyReadResult(total_uj=total, error=None)

    def _sample_cpu_power(self, now: float) -> float | None:
        if not self._cpu_power_available:
            return None

        energy_read = self._read_cpu_energy_total_uj()
        current_total_uj = energy_read.total_uj
        previous_total_uj = self._cpu_energy_total_uj_last
        previous_time = self._cpu_energy_timestamp_last
        self._cpu_energy_total_uj_last = current_total_uj
        self._cpu_energy_timestamp_last = now

        if current_total_uj is None or previous_total_uj is None or previous_time is None:
            if energy_read.error is not None:
                self._cpu_power_available = False
                self._cpu_power_unavailable_reason = energy_read.error
            return None

        elapsed_seconds = now - previous_time
        if elapsed_seconds <= 0.0:
            return None

        delta_uj = current_total_uj - previous_total_uj
        if delta_uj < 0.0:
            # Counter rollover.
            for domain in self._cpu_energy_domains:
                if domain.max_energy_uj is not None:
                    delta_uj += domain.max_energy_uj

        if delta_uj < 0.0:
            return None

        return delta_uj / 1_000_000.0 / elapsed_seconds

    def _run_nvidia_smi(self, args: list[str]) -> tuple[bool, str, str | None]:
        try:
            result = subprocess.run(
                ["nvidia-smi", *args],
                check=False,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            return False, "", "nvidia-smi command not found"

        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            return False, "", stderr or f"nvidia-smi failed with code {result.returncode}"

        return True, (result.stdout or "").strip(), None

    @staticmethod
    def _summarize_series(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {
                "count": 0,
                "avg": None,
                "min": None,
                "max": None,
                "p95": None,
            }

        sorted_vals = sorted(values)
        p95_idx = int(round(0.95 * (len(sorted_vals) - 1)))
        return {
            "count": len(values),
            "avg": float(statistics.fmean(values)),
            "min": float(sorted_vals[0]),
            "max": float(sorted_vals[-1]),
            "p95": float(sorted_vals[p95_idx]),
        }

    def _integrate_energy_wh(
        self,
        power_w_samples: list[float],
        timestamps: list[float],
    ) -> float | None:
        if len(power_w_samples) < 2 or len(timestamps) < 2:
            return None

        total_watt_seconds = 0.0
        for i in range(1, len(power_w_samples)):
            t0 = timestamps[i - 1]
            t1 = timestamps[i]
            if t1 <= t0:
                continue
            p0 = power_w_samples[i - 1]
            p1 = power_w_samples[i]
            total_watt_seconds += 0.5 * (p0 + p1) * (t1 - t0)

        return total_watt_seconds / 3600.0
