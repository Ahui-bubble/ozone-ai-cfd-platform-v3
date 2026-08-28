# Python Script, API Version = V252
# -*- coding: utf-8 -*-
"""
模块1 底层建模脚本: 立式催化臭氧氧化反应器参数化建模 (IronPython / SpaceClaim)

运行环境:
    本文件不在 CPython 中执行, 而是由 geom_builder.py 通过
    `SpaceClaim.exe /RunScript=...` 在 SCDM 内置 IronPython 中执行。
    因此这里只用标准库 (os / json / math) 与 SCDM 全局 API,
    不导入任何项目内模块。

参数传递:
    geom_builder.py 先写出一个参数 JSON, 再把路径放进环境变量
    SCDM_PARAM_FILE; 本脚本启动后读取该 JSON。若环境变量丢失,
    退化为读取与本脚本同目录的 scdm_params.json (双保险)。

建模逻辑 (XZ 平面画圆, 沿 +Y 轴向上拉伸的立式塔):
    1. 主反应器  : 圆心 (0,0), 半径 D/2, 沿 +Y 拉伸 reactor_height
    2. 进气口    : 主柱底面 (Y=0, 直径=塔径 D) 整面命名 gasinlet, 不再挖凹腔
    3. 进液口    : XY 平面画圆, 半径 d_liq/2, 圆心高度 = d_liq/2,
                   向外拉伸 (D/2 + 0.05), 端面命名 liquidinlet
    4. 出液口    : 与进液口同直径, 圆心高度 = H - d_liq,
                   同样向外拉伸, 端面命名 liquidoutlet
    5. 出气口    : 顶面沿 +Y 拉伸 0.05 m (直径仍为塔径),
                   最顶面 (Y=H+0.05) 命名 gasoutlet
    6. 催化剂床层: has_catalyst 为真时以反应器顶部 (Y=H) 为基准下移
                   catalyst_bed_height, SplitBody 分割, 上体 catalyst、下体 fluid,
                   并执行 ShareTopology; 否则整体命名 fluid

面选取原则 (硬性要求):
    绝对禁止 Face1 / Face2 之类录制索引。所有面通过
    GetRootPart().Bodies 遍历 + 面中点坐标 (EvalMid) + 面积 + 法向量过滤,
    因此几何参数变化时脚本依然稳健。
"""

import json
import math
import os

# =====================================================================
# 0. 读取参数 (环境变量 JSON 优先, 同目录 JSON 兜底, 最后才用内置缺省)
# =====================================================================
DEFAULT_PARAMS = {
    "reactor_height": 4.0,
    "reactor_diameter": 0.8,
    "gas_inlet_diameter": 0.25,
    "liquid_inlet_diameter": 0.08,
    "has_catalyst": "False",
    "catalyst_bed_height": 0.0,
    "cut_depth": 0.05,
    "nozzle_extra": 0.05,
    "out_dir": "",
    "case_id": "manual",
}


def _script_dir():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except Exception:
        return os.getcwd()


def _load_params():
    """按 环境变量 -> 同目录 scdm_params.json -> 内置缺省 的顺序取参数。"""
    candidates = []
    env_path = os.environ.get("SCDM_PARAM_FILE")
    if env_path:
        candidates.append(env_path)
    candidates.append(os.path.join(_script_dir(), "scdm_params.json"))

    for path in candidates:
        try:
            if path and os.path.exists(path):
                f = open(path, "r")
                raw = f.read()
                f.close()
                data = json.loads(raw)
                merged = dict(DEFAULT_PARAMS)
                merged.update(data)
                merged["_param_file"] = path
                return merged
        except Exception:
            continue
    merged = dict(DEFAULT_PARAMS)
    merged["_param_file"] = "(内置缺省)"
    return merged


PARAMS = _load_params()

# 几何参数 (SCDM 内部长度单位为米, 直接使用米制数值)
H_M = float(PARAMS["reactor_height"])
R_M = float(PARAMS["reactor_diameter"]) / 2.0
# 进气口直径等于塔径, 底面整面作为 gasinlet; 参数里的 gas_inlet_diameter 忽略
RGAS_M = R_M
RLIQ_M = float(PARAMS["liquid_inlet_diameter"]) / 2.0
CUT_M = float(PARAMS.get("cut_depth", 0.05))  # 仅作出气凸台高度
EXT_M = R_M + float(PARAMS.get("nozzle_extra", 0.05))
BED_M = float(PARAMS.get("catalyst_bed_height") or 0.0)
# 上游可能传 bool 或字符串 "True"/"False", 统一按字符串判定
HAS_CATALYST = str(PARAMS.get("has_catalyst", "False")).strip().lower() == "true"
# 是否把床层切成独立实体。切分后的共享拓扑只有原生 scdocx 能携带, STEP 不行
# (界面会在网格中断成两层壁面使流体不连通)。当前 CFD 流程读的是 STEP,
# 故传 False, 床层阻力改由 Ergun 关联式承担; 若改走 scdocx 读入则可放开。
SPLIT_CATALYST = str(PARAMS.get("split_catalyst", "True")).strip().lower() == "true"

# 进液口圆心高度 = 进液口半径, 贴底侧壁
LIQIN_Y_M = RLIQ_M
# 出液口与进液口同直径, 圆心距塔顶一个直径
LIQOUT_Y_M = H_M - 2.0 * RLIQ_M

AREA_GAS = math.pi * RGAS_M * RGAS_M
AREA_LIQ = math.pi * RLIQ_M * RLIQ_M
AREA_BASE = math.pi * R_M * R_M
TOL = max(0.002, H_M * 0.002)

OUT_DIR = PARAMS.get("out_dir") or _script_dir()
CASE_ID = PARAMS.get("case_id") or "manual"

# 原生格式自 2024R1 起为 .scdocx; 传旧的 .scdoc 后缀时 SCDM 既不报错
# 也不写盘, 文档因此一直是 IsModified 状态, 退出时才会弹保存提示。
# .pmdb 属于 Discovery/Prime, SCDM 无法导出, 已不再尝试。
SCDOCX_PATH = os.path.join(OUT_DIR, "reactor_%s.scdocx" % CASE_ID)
STEP_PATH = os.path.join(OUT_DIR, "reactor_%s.stp" % CASE_ID)
PNG_PATH = os.path.join(OUT_DIR, "reactor_%s_iso.png" % CASE_ID)
LOG_PATH = os.path.join(OUT_DIR, "geom_scdm_%s.log" % CASE_ID)

try:
    if OUT_DIR and not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR)
except Exception:
    pass


def log(msg):
    """写建模日志。SCDM 无界面模式下这是唯一的排障手段, 故绝不抛异常。"""
    try:
        f = open(LOG_PATH, "a")
        f.write(str(msg) + "\n")
        f.close()
    except Exception:
        pass


log("script start | param_file=" + str(PARAMS.get("_param_file")))
log("H=%s R=%s RGAS=%s (equals R) RLIQ=%s BED=%s CATALYST=%s"
    % (H_M, R_M, RGAS_M, RLIQ_M, BED_M, HAS_CATALYST))


# =====================================================================
# 1. 通用查找工具: 一律按坐标/面积/法向量过滤, 不用面索引
# =====================================================================
def all_bodies():
    bl = []
    for b in GetRootPart().Bodies:
        bl.append(b)
    return bl


def _mid_point(face):
    try:
        return face.EvalMid().Point
    except Exception:
        return None


def find_face(y=None, z=None, area=None, area_rel=0.2, normal=None):
    """
    按面中点坐标 + 面积 + 法向量方向过滤定位唯一面。

    y / z    : 面中点的目标坐标 (米), 容差 TOL
    area     : 目标面积, 相对容差 area_rel
    normal   : 期望法向量方向 (Direction), 用于区分同高度的平面与曲面
    """
    for b in all_bodies():
        for f in b.Faces:
            p = _mid_point(f)
            if p is None:
                continue
            if y is not None and abs(p.Y - y) > TOL:
                continue
            if z is not None and abs(p.Z - z) > TOL:
                continue
            if area is not None and abs(f.Area - area) > area * area_rel:
                continue
            if normal is not None and not _normal_matches(f, normal):
                continue
            return f
    return None


def _normal_matches(face, direction, tol=0.1):
    """判断面法向量是否与给定方向 (近) 平行, 用于筛选水平/竖直端面。"""
    try:
        n = face.EvalMid().Normal
        dot = abs(n.X * direction.X + n.Y * direction.Y + n.Z * direction.Z)
        return dot > 1.0 - tol
    except Exception:
        # 取不到法向量时不作为否决条件, 交给坐标/面积判据
        return True


def find_sheet_face(area):
    """找草图生成的片体面 (只有一个面的 body), 按面积匹配。"""
    for b in all_bodies():
        faces = []
        for f in b.Faces:
            faces.append(f)
        if len(faces) == 1 and abs(faces[0].Area - area) < area * 0.2:
            return faces[0]
    return None


def find_main_body():
    """主体 = 面数最多的 body (接管/片体面数远少于主塔)。"""
    main, max_faces = None, -1
    for b in all_bodies():
        n = 0
        for _f in b.Faces:
            n += 1
        if n > max_faces:
            max_faces, main = n, b
    return main


def name_face(face, name):
    """为面创建 NamedSelection, 供下游网格/Fluent 识别边界。"""
    if face is None:
        log("ERROR: face not found for " + name)
        raise Exception("face not found: " + name)
    sel = Selection.Create(face)
    NamedSelection.Create(sel, Selection.Empty())
    NamedSelection.Rename("Group1", name)
    log("named selection created: " + name)


# =====================================================================
# 2. 主反应器: XZ 平面画圆, 沿 +Y 拉伸 H
# =====================================================================
ViewHelper.SetSketchPlane(Plane.PlaneZX)
SketchCircle.Create(Point2D.Create(0.0, 0.0), R_M)
ViewHelper.SetViewMode(InteractionMode.Solid)
f = find_face(y=0.0, area=AREA_BASE)
if f is None:
    log("ERROR: base disc not found")
    raise Exception("base disc not found")
options = ExtrudeFaceOptions()
ExtrudeFaces.Execute(Selection.Create(f), H_M, options)
log("main cylinder extruded H=" + str(H_M))

# =====================================================================
# 3. 进气口 gasinlet: 主柱底面整面 (直径=塔径), 不挖凹腔
# =====================================================================
name_face(find_face(y=0.0, area=AREA_BASE, normal=Direction.DirY), "gasinlet")
log("gasinlet = full bottom face, diameter=" + str(2.0 * R_M))

# =====================================================================
# 4. 进液口 liquidinlet: XY 平面画圆, 向外拉伸 (R + 0.05)
# =====================================================================
ViewHelper.SetSketchPlane(Plane.PlaneXY)
SketchCircle.Create(Point2D.Create(0.0, LIQIN_Y_M), RLIQ_M)
ViewHelper.SetViewMode(InteractionMode.Solid)
f = find_sheet_face(AREA_LIQ)
if f is None:
    log("ERROR: liquid inlet sketch sheet not found")
    raise Exception("liquid inlet sheet not found")
options = ExtrudeFaceOptions()
ExtrudeFaces.Execute(Selection.Create(f), EXT_M, options)
log("liquid inlet nozzle extruded, y=" + str(LIQIN_Y_M))
# 端面在 z=+EXT 或 z=-EXT (取决于拉伸方向), 两侧都试
f = find_face(y=LIQIN_Y_M, z=EXT_M, area=AREA_LIQ)
if f is None:
    f = find_face(y=LIQIN_Y_M, z=-EXT_M, area=AREA_LIQ)
name_face(f, "liquidinlet")

# =====================================================================
# 5. 出液口 liquidoutlet: 圆心高度 H - d_liq, 同样向外拉伸
# =====================================================================
ViewHelper.SetSketchPlane(Plane.PlaneXY)
SketchCircle.Create(Point2D.Create(0.0, LIQOUT_Y_M), RLIQ_M)
ViewHelper.SetViewMode(InteractionMode.Solid)
f = find_sheet_face(AREA_LIQ)
if f is None:
    log("ERROR: liquid outlet sketch sheet not found")
    raise Exception("liquid outlet sheet not found")
options = ExtrudeFaceOptions()
ExtrudeFaces.Execute(Selection.Create(f), EXT_M, options)
log("liquid outlet nozzle extruded, y=" + str(LIQOUT_Y_M))
f = find_face(y=LIQOUT_Y_M, z=EXT_M, area=AREA_LIQ)
if f is None:
    f = find_face(y=LIQOUT_Y_M, z=-EXT_M, area=AREA_LIQ)
name_face(f, "liquidoutlet")

# =====================================================================
# 6. 出气口 gasoutlet: 顶面沿 +Y 拉伸 0.05 m (直径=塔径)
# =====================================================================
f = find_face(y=H_M, area=AREA_BASE, normal=Direction.DirY)
if f is None:
    f = find_face(y=H_M, area=AREA_BASE)
if f is None:
    log("ERROR: top face not found for gas outlet stub")
    raise Exception("top face not found")
options = ExtrudeFaceOptions()
ExtrudeFaces.Execute(Selection.Create(f), CUT_M, options)
log("gas outlet stub extruded, height=" + str(CUT_M))
name_face(find_face(y=H_M + CUT_M, area=AREA_BASE, normal=Direction.DirY),
          "gasoutlet")

# =====================================================================
# 7. 催化剂床层: 顶面基准面下移 BED_M, SplitBody 后分别命名
# =====================================================================
if HAS_CATALYST and BED_M > 0.0 and SPLIT_CATALYST:
    log("catalyst split: bed=" + str(BED_M))
    # 出气凸台后最顶面在 Y=H+CUT; 床层从反应器顶部 Y=H 起算,
    # 故基准面下移 BED+CUT, 切面落在 Y=H-BED
    top_face = find_face(y=H_M + CUT_M, normal=Direction.DirY)
    if top_face is None:
        top_face = find_face(y=H_M + CUT_M)
    if top_face is None:
        log("ERROR: top face not found for datum plane")
        raise Exception("top face not found")

    result = DatumPlaneCreator.Create(Selection.Create(top_face), False)
    datum = None
    try:
        datum = result.CreatedPlanes[0]
    except Exception:
        planes = GetRootPart().DatumPlanes
        datum = planes[planes.Count - 1]

    dsel = Selection.Create(datum)
    direction = Move.GetDirection(dsel)
    Move.Translate(dsel, direction, -(BED_M + CUT_M), MoveOptions())
    log("datum plane moved down by " + str(BED_M + CUT_M))

    SplitBody.ByCutter(Selection.Create(find_main_body()),
                       Selection.Create(datum))
    log("split done, bodies=" + str(len(all_bodies())))
    Delete.Execute(Selection.Create(datum))

    # 分类: 面中点最高的体 (跨过分割面) 为催化剂床层, 其余为流体
    split_y = H_M - BED_M
    for b in all_bodies():
        max_y = -1.0e9
        for face in b.Faces:
            p = _mid_point(face)
            if p is not None and p.Y > max_y:
                max_y = p.Y
        if max_y > split_y + TOL * 2:
            RenameObject.Execute(Selection.Create(b), "catalyst")
            log("body renamed: catalyst (max_y=%s)" % max_y)
        else:
            RenameObject.Execute(Selection.Create(b), "fluid")
            log("body renamed: fluid (max_y=%s)" % max_y)

    # catalyst 与 fluid 必须共享拓扑, 否则界面在网格中不连通
    try:
        opts = ShareTopologyOptions()
        opts.Tolerance = MM(0.2)
        ShareTopology.FindAndFix(opts)
        log("share topology: FindAndFix done")
    except Exception as e:
        log("share topology FindAndFix failed: " + str(e))
        try:
            GetRootPart().ShareTopology = ShareTopologyType.Share
            log("share topology: root ShareTopologyType.Share")
        except Exception as e2:
            log("share topology fallback failed: " + str(e2))
            raise Exception("share topology failed: " + str(e2))
else:
    for b in all_bodies():
        RenameObject.Execute(Selection.Create(b), "fluid")
    if HAS_CATALYST and BED_M > 0.0:
        log("single body renamed: fluid (catalyst bed not split, bed=%s)" % BED_M)
    else:
        log("single body renamed: fluid")

# =====================================================================
# 8. 保存: 先导出 STEP, 再存原生 scdocx
# =====================================================================
def save_as(path, tag):
    """
    保存到 path, 以文件真的出现在磁盘上为成功判据。

    SCDM 的保存 API 对不认识的扩展名会静默返回而不落盘, 所以调用不抛异常
    并不代表存成功, 必须回查文件。DocumentSave.Execute 对 scdocx 与 step
    都有效; Document.SaveAs 仅对原生格式有效, 留作兜底。
    """
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass
    for name, fn in (
        ("DocumentSave", lambda: DocumentSave.Execute(path)),
        ("Document.SaveAs",
         lambda: Window.ActiveWindow.Document.SaveAs(path)),
    ):
        try:
            fn()
        except Exception as e:
            log("%s save via %s failed: %s" % (tag, name, e))
            continue
        if os.path.exists(path):
            log("saved %s via %s size=%d"
                % (tag, name, os.path.getsize(path)))
            return True
        log("%s via %s returned but no file" % (tag, name))
    log(tag + " MISSING after save")
    return False


# 顺序有讲究: STEP 是导出, 不会改写文档自身的存盘路径; 原生 scdocx 放在后面,
# 存完文档即为已保存状态, SCDM 退出时才不会弹"是否保存"对话框。
save_as(STEP_PATH, "step")
save_as(SCDOCX_PATH, "scdocx")

# 兜底: 若文档仍是已修改状态, 再存一次原生格式, 否则退出时会拦住批处理。
try:
    if Window.ActiveWindow.Document.IsModified:
        Window.ActiveWindow.Document.Save()
        log("document re-saved to clear modified flag")
    log("document IsModified=%s"
        % Window.ActiveWindow.Document.IsModified)
except Exception as e:
    log("clear modified flag failed (non-fatal): " + str(e))

if not os.path.exists(STEP_PATH):
    raise Exception("STEP file missing after DocumentSave")

# =====================================================================
# 9. 截图 (尽力而为)
#
# 无界面模式下渲染管线不工作, Export 会成功返回但导出的是一张纯背景色空图,
# 因此上层 geom_builder 会回查图像内容, 判定为空图时删除, 避免留下误导产物。
# =====================================================================
try:
    _win = Window.ActiveWindow
    _win.ZoomExtents()
    _win.RefreshRendering()
    _win.Export(WindowExportFormat.Png, PNG_PATH)
    log("saved png")
except Exception as e:
    log("png export failed (non-fatal): " + str(e))

log("GEOM_BUILD_SUCCESS")
