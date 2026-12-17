"""Fail after both workers have retained their scheduler identity."""

import os
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
rank = int(os.environ["SLURM_PROCID"])
(root / f"ready-{rank}").write_text(os.environ["SLURMD_NODENAME"])
deadline = time.monotonic() + 10
while time.monotonic() < deadline:
    if all((root / f"ready-{i}").is_file() for i in range(2)):
        raise SystemExit(9)
    time.sleep(0.02)
raise SystemExit(10)
