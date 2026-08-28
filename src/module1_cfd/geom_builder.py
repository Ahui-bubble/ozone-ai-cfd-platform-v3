# -*- coding: utf-8 -*-
"""
模块1 通信接口: 几何建模调度 (geom_builder.py)

职责:
    把 CPython 侧的几何参数安全地送进 SpaceClaim 的 IronPython 环境, 并校验结果。

参数传递方式 (选择理由):
    采用 **临时 JSON 文件 + 环境变量指针** 的组合:
      - 命令行参数在 SpaceClaim 的 /RunScript 下无法可靠透传给脚本;
      - 纯环境变量传一堆浮点数容易被 Windows 编码/长度限制坑到;
      - JSON 文件可留档复现, 出问题能直接看当次输入, 是最稳妥的方式。
    环境变量 SCDM_PARAM_FILE 指向 JSON; 同时在几何目录写一份
    scdm_params.json 作为兜底 (脚本内也会去同目录找)。

离线模式:
    未安装 Ansys / 找不到 SpaceClaim.exe 时自动进入 mock 模式,
    只写出几何参数摘要与占位 STEP, 使批处理闭环在无 Ansys 环境下也能跑通。
"""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

# 支持 `python src/module1_cfd/geom_builder.py` 直接运行: 先把 src/ 放进 sys.path
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import GEOMETRY_DIR, ensure_dir, get_logger

logger = get_logger("geom_builder")

CUT_DEPTH_M = 0.05       # 出气凸台高度, 固定 5 cm (进气口不再挖凹腔)
NOZZLE_EXTRA_M = 0.05    # 进/出液接管伸出塔壁外 5 cm
SCDM_SCRIPT = Path(__file__).resolve().parent / "scdm_build_reactor.py"
SUCCESS_SENTINEL = "GEOM_BUILD_SUCCESS"


def find_scdm_exe() -> Optional[str]:
    """定位 SpaceClaim.exe: 环境变量 SCDM_EXE > AWP_ROOT252 > 常见安装路径。"""
    exe = os.environ.get("SCDM_EXE")
    if exe and os.path.exists(exe):
        return exe
    roots = [os.environ.get("AWP_ROOT252"),
             r"D:\Program Files\ANSYS Inc\v252",
             r"C:\Program Files\ANSYS Inc\v252"]
    for root in roots:
        if not root:
            continue
        cand = os.path.join(root, "scdm", "SpaceClaim.exe")
        if os.path.exists(cand):
            return cand
    return None


def validate_geometry_params(
    reactor_height: float,
    reactor_diameter: float,
    gas_inlet_diameter: float,
    liquid_inlet_diameter: float,
    has_catalyst: bool,
    catalyst_bed_height: float,
) -> None:
    """几何合法性校验, 避免把不可能的尺寸送进 SCDM 后拿到晦涩报错。"""
    if reactor_height <= 0 or reactor_diameter <= 0:
        raise ValueError("反应器高度与直径必须为正")
    # 进气口已改为整面底面, 直径强制等于塔径; 传入的 gas_inlet_diameter 仅作兼容
    if not 0 < liquid_inlet_diameter < reactor_diameter:
        raise ValueError(
            f"进/出液口直径需在 (0, D) 内: d_liq={liquid_inlet_diameter}, D={reactor_diameter}")
    # 进液口圆心在 d_liq/2, 出液口圆心在 H-d_liq, 两者不重叠至少要 H > 2.5 d_liq
    if reactor_height <= 3.0 * liquid_inlet_diameter:
        raise ValueError("反应器高度过小, 无法同时容纳上下液口")
    if has_catalyst:
        if catalyst_bed_height <= 0:
            raise ValueError("has_catalyst=True 时催化剂床层高度必须为正")
        if catalyst_bed_height >= reactor_height:
            raise ValueError("催化剂床层高度需小于反应器高度")


def build_geometry(
    reactor_height: float,
    reactor_diameter: float,
    gas_inlet_diameter: float,
    liquid_inlet_diameter: float,
    has_catalyst: bool = False,
    catalyst_bed_height: float = 0.0,
    case_id: str = "manual",
    output_dir=None,
    timeout_s: int = 1200,
    mock: Optional[bool] = None,
    split_catalyst: bool = True,
) -> Dict:
    """
    构建立式催化臭氧氧化反应器几何。

    参数 (长度单位均为 m):
        reactor_height        反应器总高
        reactor_diameter      反应器内径 (同时作为进气口 / 出气口直径)
        gas_inlet_diameter    兼容旧接口, 实际强制等于 reactor_diameter
        liquid_inlet_diameter 侧向进/出液口直径 (两者相等)
        has_catalyst          是否设置催化剂床层
        catalyst_bed_height   催化剂床层高度 (自顶部向下)
        case_id               工况编号, 用于输出文件命名
        output_dir            输出目录, 缺省 cfd_workspace/geometry
        mock                  None=自动 (无 SpaceClaim 则 mock), True/False 强制
        split_catalyst        是否把床层切成独立实体; CFD 流程需传 False,
                              见 scdm_build_reactor.py 中该参数的说明

    返回:
        dict: step / scdocx / png / log / params 等路径, 以及 mock 标记
    """
    validate_geometry_params(
        reactor_height, reactor_diameter, gas_inlet_diameter,
        liquid_inlet_diameter, has_catalyst, catalyst_bed_height)

    # 进气口 = 塔底整面, 直径与塔径相同
    if abs(float(gas_inlet_diameter) - float(reactor_diameter)) > 1e-9:
        logger.info("case %s: 进气口直径强制等于塔径 (%.3f -> %.3f)",
                    case_id, float(gas_inlet_diameter), float(reactor_diameter))
    gas_inlet_diameter = float(reactor_diameter)

    out_dir = Path(output_dir) if output_dir else GEOMETRY_DIR
    ensure_dir(out_dir)

    params = {
        "reactor_height": float(reactor_height),
        "reactor_diameter": float(reactor_diameter),
        "gas_inlet_diameter": gas_inlet_diameter,
        "liquid_inlet_diameter": float(liquid_inlet_diameter),
        # IronPython 侧按字符串判定, 与设计文档约定一致
        "has_catalyst": "True" if has_catalyst else "False",
        "split_catalyst": "True" if split_catalyst else "False",
        "catalyst_bed_height": float(catalyst_bed_height or 0.0),
        "cut_depth": CUT_DEPTH_M,
        "nozzle_extra": NOZZLE_EXTRA_M,
        "out_dir": str(out_dir),
        "case_id": str(case_id),
    }

    paths = {
        "step": out_dir / f"reactor_{case_id}.stp",
        # 原生格式自 2024R1 起是 .scdocx, 旧的 .scdoc 后缀 SCDM 存不出来
        "scdocx": out_dir / f"reactor_{case_id}.scdocx",
        "png": out_dir / f"reactor_{case_id}_iso.png",
        "log": out_dir / f"geom_scdm_{case_id}.log",
        "params": out_dir / f"scdm_params_{case_id}.json",
    }

    # 清理上次残留, 避免旧文件让校验误判成功
    for key in ("step", "scdocx", "png", "log"):
        try:
            if paths[key].exists():
                paths[key].unlink()
        except OSError:
            pass

    with open(paths["params"], "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    # 兜底副本: 脚本在环境变量丢失时会读取同目录的 scdm_params.json
    shutil.copyfile(paths["params"], out_dir / "scdm_params.json")

    exe = find_scdm_exe()
    use_mock = (mock is True) or (mock is None and exe is None)

    if use_mock:
        logger.warning("case %s: 未检测到 SpaceClaim, 进入 mock 建模模式", case_id)
        return _mock_geometry(params, paths)

    logger.info("case %s: SCDM 建模 H=%.3f D=%.3f d_gas=%.3f d_liq=%.3f catalyst=%s",
                case_id, reactor_height, reactor_diameter,
                gas_inlet_diameter, liquid_inlet_diameter, has_catalyst)

    env = os.environ.copy()
    env["SCDM_PARAM_FILE"] = str(paths["params"])
    cmd = [
        exe,
        f"/RunScript={SCDM_SCRIPT}",
        "/Headless=True",
        "/Splash=False",
        "/Welcome=False",
        "/ExitAfterScript=True",
    ]
    run_kwargs = dict(
        timeout=timeout_s, check=False, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        run_kwargs["startupinfo"] = si
        run_kwargs["creationflags"] = getattr(
            subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        subprocess.run(cmd, **run_kwargs)
    except subprocess.TimeoutExpired:
        logger.error("case %s: SCDM 执行超时 (%ss)", case_id, timeout_s)
        raise RuntimeError(f"SCDM 执行超时 ({timeout_s}s)")

    log_text = ""
    if paths["log"].exists():
        log_text = paths["log"].read_text(encoding="utf-8", errors="replace")
        tail = "\n".join(log_text.strip().splitlines()[-12:])
        logger.info("case %s SCDM 完成, 日志末尾:\n%s", case_id, tail)

    if SUCCESS_SENTINEL not in log_text:
        raise RuntimeError(
            f"case {case_id}: SCDM 建模未成功 (日志缺少成功标记)。日志:\n"
            + (log_text or "(空)"))
    if not paths["step"].exists() and not paths["scdocx"].exists():
        raise RuntimeError(f"case {case_id}: 日志成功但未找到几何文件 (stp/scdocx)")
    if not paths["scdocx"].exists():
        # 不致命 (下游读 STEP), 但原生文档缺失意味着文档没存盘,
        # SCDM 退出时可能弹保存提示卡住批处理, 值得警告。
        logger.warning("case %s: 未生成 scdocx 原生文档, 请检查 SCDM 保存日志",
                       case_id)
    _drop_blank_screenshot(paths["png"], case_id)

    result = {k: str(v) for k, v in paths.items()}
    result["mock"] = False
    result["volume_m3"] = estimate_volume(
        reactor_height, reactor_diameter, has_catalyst, catalyst_bed_height)
    logger.info("case %s: 建模完成 -> %s", case_id, paths["step"])
    return result


def estimate_volume(reactor_height, reactor_diameter,
                    has_catalyst=False, catalyst_bed_height=0.0) -> float:
    """
    反应器液相有效容积 (m³)。

    催化剂床层按 0.45 空隙率折算 (球形颗粒堆积典型值), 供下游 HRT 计算。
    """
    area = math.pi * (reactor_diameter / 2.0) ** 2
    total = area * reactor_height
    if has_catalyst and catalyst_bed_height > 0:
        bed_volume = area * min(catalyst_bed_height, reactor_height)
        total = total - bed_volume * (1.0 - 0.45)
    return round(total, 4)


def _drop_blank_screenshot(png_path: Path, case_id: str) -> None:
    """
    删掉 SCDM 在无界面模式下导出的空白截图。

    无界面时渲染管线不工作, Export 会成功返回一张纯背景渐变图。留着它比没有
    更糟, 因为看文件列表会以为截图可用。判据是颜色种类极少 (真实模型带明暗
    面与边线, 颜色数远超阈值)。Pillow 缺失时保留文件, 不因辅助功能中断建模。
    """
    if not png_path.exists():
        return
    try:
        from PIL import Image
    except ImportError:
        return
    try:
        with Image.open(png_path) as img:
            colors = img.convert("RGB").getcolors(maxcolors=256)
    except Exception as e:
        logger.debug("case %s: 截图检查失败: %s", case_id, e)
        return
    # getcolors 超过 maxcolors 返回 None, 说明色彩丰富, 是有效渲染
    if colors is None or len(colors) > 64:
        return
    try:
        png_path.unlink()
    except OSError:
        return
    logger.info("case %s: SCDM 无界面模式未渲染出模型, 已删除空白截图", case_id)


def _mock_geometry(params: Dict, paths: Dict) -> Dict:
    """
    离线占位几何: 写出参数摘要文本作为 STEP 占位, 并补齐日志成功标记。

    仅用于无 Ansys 环境下验证批处理流程, 不可用于真实网格划分。
    """
    summary = "\n".join(f"{k} = {v}" for k, v in params.items() if not k.startswith("_"))
    paths["step"].write_text(
        "MOCK GEOMETRY (no SpaceClaim available)\n" + summary + "\n",
        encoding="utf-8")
    paths["log"].write_text(
        "mock mode: geometry parameters recorded only\n" + summary
        + f"\n{SUCCESS_SENTINEL}\n", encoding="utf-8")
    result = {k: str(v) for k, v in paths.items()}
    result["mock"] = True
    result["volume_m3"] = estimate_volume(
        params["reactor_height"], params["reactor_diameter"],
        params["has_catalyst"] == "True", params["catalyst_bed_height"])
    return result


if __name__ == "__main__":
    from common.paths import add_src_to_syspath, ensure_project_dirs
    add_src_to_syspath()
    ensure_project_dirs()
    demo = build_geometry(4.0, 0.8, 0.25, 0.08,
                          has_catalyst=True, catalyst_bed_height=1.2,
                          case_id="demo")
    logger.info("建模结果: %s", json.dumps(demo, ensure_ascii=False, indent=2))
