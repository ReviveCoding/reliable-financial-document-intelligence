from __future__ import annotations

import signal
import time

from rfdi_v3.runtime import RuntimeStore, Worker, service_root


root = service_root()
worker = Worker(RuntimeStore(root))
worker.start()
signal.signal(signal.SIGTERM, lambda *_: worker.stop())
signal.signal(signal.SIGINT, lambda *_: worker.stop())
while worker.thread.is_alive():
    time.sleep(1)
