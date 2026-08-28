# -*- coding: utf-8 -*-
"""独立进程跑文献采集, 避免占住 Cursor 终端。"""

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import LOGS_DIR, PROJECT_ROOT, SRC_DIR, ensure_dir

SCRIPT = Path(__file__).resolve().parent / "literature_harvest.py"
DETACHED = 0x00000008
NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000


def _inject_openalex_key(env: dict) -> None:
    if (env.get("OPENALEX_API_KEY") or "").strip():
        return
    try:
        import winreg
        roots = (
            (winreg.HKEY_LOCAL_MACHINE,
             r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
            (winreg.HKEY_CURRENT_USER, "Environment"),
        )
        for hive, path in roots:
            try:
                with winreg.OpenKey(hive, path) as handle:
                    val, _ = winreg.QueryValueEx(handle, "OPENALEX_API_KEY")
                val = str(val or "").strip()
                if val:
                    env["OPENALEX_API_KEY"] = val
                    return
            except OSError:
                continue
    except Exception:
        return


def main() -> int:
    extra = sys.argv[1:]
    if not extra:
        extra = [
            "--industry", "coal_chemical", "healthcare_hospital",
            "--n-pollutants", "25", "--n-papers", "4",
            "--out", str(PROJECT_ROOT / "data" / "database" /
                         "kinetics_from_literature_coal_health.csv"),
        ]
    ensure_dir(LOGS_DIR)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"literature_harvest_{stamp}.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env["OZONATION_FILE_LOG_ONLY"] = "1"
    _inject_openalex_key(env)
    log_f = open(log_path, "a", encoding="utf-8")
    log_f.write(f"# start {datetime.now().isoformat()}\n")
    log_f.write(f"# openalex_key={'yes' if env.get('OPENALEX_API_KEY') else 'no'}\n")
    log_f.flush()
    flags = DETACHED | NEW_PROCESS_GROUP
    if os.name == "nt":
        flags |= CREATE_NO_WINDOW
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), *extra],
        cwd=str(PROJECT_ROOT), env=env,
        stdout=log_f, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, close_fds=True,
        creationflags=flags,
    )
    print(f"pid={proc.pid}")
    print(f"log={log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
