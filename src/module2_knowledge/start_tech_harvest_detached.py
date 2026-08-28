# -*- coding: utf-8 -*-
"""独立进程补齐 packing/bubble/catalyst 文献并建 k 值 RAG, 不占 Cursor 终端。"""

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import LOGS_DIR, PROJECT_ROOT, SRC_DIR, ensure_dir

SCRIPT = Path(__file__).resolve().parent / "tech_literature_harvest.py"
DETACHED = 0x00000008
NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000


def _inject_keys(env: dict) -> None:
    if os.name != "nt":
        return
    try:
        import winreg
        roots = (
            (winreg.HKEY_LOCAL_MACHINE,
             r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
            (winreg.HKEY_CURRENT_USER, "Environment"),
        )
        names = ("OPENALEX_API_KEY", "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY")
        for hive, path in roots:
            try:
                with winreg.OpenKey(hive, path) as handle:
                    for name in names:
                        if env.get(name):
                            continue
                        try:
                            val, _ = winreg.QueryValueEx(handle, name)
                        except OSError:
                            continue
                        val = str(val or "").strip()
                        if val:
                            env[name] = val
            except OSError:
                continue
    except Exception:
        return


def main() -> int:
    extra = sys.argv[1:]
    if not extra:
        extra = ["--target", "100"]
    ensure_dir(LOGS_DIR)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"tech_literature_{stamp}.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env["OZONATION_FILE_LOG_ONLY"] = "1"
    _inject_keys(env)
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
