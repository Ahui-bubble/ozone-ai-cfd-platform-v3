# -*- coding: utf-8 -*-
"""把 CFD 批处理从当前进程树里拆出去, 避免 Cursor 抓 Fluent 日志后卡死。"""

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import LOGS_DIR, PROJECT_ROOT, SRC_DIR, ensure_dir

DOE_DEFAULT = PROJECT_ROOT / "data" / "database" / "doe_flowfield_ml.csv"
BATCH_SCRIPT = Path(__file__).resolve().parent / "run_cfd_batch.py"
DETACHED = 0x00000008
NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000


def main() -> int:
    extra = sys.argv[1:]
    if not extra:
        extra = ["--doe", str(DOE_DEFAULT)]

    ensure_dir(LOGS_DIR)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"cfd_batch_{stamp}.log"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYFLUENT_LOGGING"] = "0"
    env["OZONATION_FILE_LOG_ONLY"] = "1"
    env["OZONATION_CLEAN_STALE"] = "1"
    env.setdefault("FLUENT_UI_MODE", "no_gui_or_graphics")
    env.setdefault("FLUENT_PROCESSOR_COUNT", "2")

    log_f = open(log_path, "a", encoding="utf-8")
    log_f.write(f"# start {datetime.now().isoformat()} cwd={PROJECT_ROOT}\n")
    log_f.flush()

    flags = DETACHED | NEW_PROCESS_GROUP
    if os.name == "nt":
        flags |= CREATE_NO_WINDOW

    proc = subprocess.Popen(
        [sys.executable, str(BATCH_SCRIPT), *extra],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        close_fds=True,
        creationflags=flags,
    )
    print(f"pid={proc.pid}")
    print(f"log={log_path}")
    print("批处理已脱离 Cursor, 进度看 logs/app.log 与预计算结果文件.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
