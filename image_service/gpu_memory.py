"""Sample device-wide VRAM, including allocations in the ComfyUI subprocess."""

import logging
from subprocess import SubprocessError, check_output
from threading import Event, Thread


class GpuMemorySampler:
    def __init__(self):
        self.samples: list[int] = []
        self.total = 0
        self.stop = Event()
        self.thread = Thread(target=self._poll, daemon=True)

    def _sample(self) -> bool:
        try:
            output = check_output(
                ["nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                text=True,
                timeout=1,
            )
            used, self.total = map(int, output.strip().split(","))
        except (OSError, SubprocessError, ValueError) as exc:
            logging.getLogger(__name__).warning("GPU memory sampling failed: %s", exc)
            return False
        self.samples.append(used)
        return True

    def _poll(self):
        while not self.stop.wait(0.2):
            if not self._sample():
                break

    def __enter__(self):
        if self._sample():
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.thread.ident is not None:
            self.stop.set()
            self.thread.join()

    def fields(self) -> dict:
        if not self.samples:
            return {}
        return {
            "gpu_memory_before_mib": self.samples[0],
            "gpu_memory_peak_sampled_mib": max(self.samples),
            "gpu_memory_total_mib": self.total,
            "gpu_memory_samples": len(self.samples),
        }
