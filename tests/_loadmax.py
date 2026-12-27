"""Node 1-min load max over a window (the timed waves), sampled every ``period`` s on a daemon thread."""

import threading


def load1() -> float:
    try:
        with open("/proc/loadavg") as f:
            return float(f.read().split()[0])
    except OSError:
        return -1.0


class LoadMax:
    def __init__(self, period: float = 2.0):
        self.period, self.max, self._stop, self._t = period, -1.0, threading.Event(), None

    def start(self) -> "LoadMax":
        self.max = load1()
        self._stop.clear()

        def run():
            while not self._stop.wait(self.period):
                self.max = max(self.max, load1())

        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        return self

    def stop(self) -> float:
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=5)
        self.max = max(self.max, load1())
        return self.max
