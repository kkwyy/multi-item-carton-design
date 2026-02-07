"""
Single-Box Diverse Packing — Multi-Z Layers, With Coordinates
=============================================================

本模块用于：给定多件货物（各自最小包络盒 MBB，允许任意旋转），
在 **一个箱子** 中生成 **多种差异显著**、**合法（无碰撞、无越界）** 的装箱方案。

特性
----
1) 任意旋转：通过三个“上方向策略” + 底面 90° 旋转，等价覆盖每件货 6 种朝向；
2) 多层 Z：可在 Z 方向建立多个“高度层”，每层内部用 2D 层架法排版（NFDH/FFDH/BFDH），并回传每件货的 (x,y,z) 与 (dx,dy,dz)；
3) 风格软约束：flat/slender/balanced 仅作为目标函数惩罚，不做硬比例拉伸；
4) 去重与多样性：尺寸公差 + 布局签名去重；质量预筛后进行 max–min 多样性选择；
5) 合法性检查：逐对 3D AABB 碰撞检测与越界检查，确保输出“可行”。

坐标系
------
箱体内部采用右手系：
  X：行方向（水平） —— 受 Wcand 限制
  Y：层堆方向（底面另一边） —— 由层架纵向叠加（多条货架）
  Z：竖直方向（高度） —— 多层 Z 堆叠，每层高度 = 该层内物品的 up 最大值

输出尺寸有两组：
  - (Lx, Wy, Hz)：对应 (X, Y, Z) 三轴的箱体外扩尺寸（考虑 padding，不做取整）
  - (L ≥ W ≥ H)：排序后的便于对比/选型格式
两者都提供，便于工程使用与展示。

作者提示
--------
- 如果你有平台/快递最大高度等约束，可以把 Y_limit 与 Z 层策略做更严格设定；
- 若希望 2D 排版采用 Skyline/Guillotine 等，也可基于当前接口替换；
- 性能：常规 n<=300、n_samples<=2000 的规模，纯 Python 下通常可在秒级～十余秒内完成（与参数相关）。

"""

from __future__ import annotations
import math, random
from dataclasses import dataclass
from typing import List, Tuple, Literal, Optional, Dict, Any, Callable

# ---------------------------- 基础类型与数据结构 ----------------------------

Style  = Literal["balanced","flat","slender"]
Policy = Literal["min_up","mid_up","max_up"]
Alg2D  = Literal["NFDH","FFDH","BFDH"]

@dataclass
class Placement:
    """
    单件货的放置信息（一个 3D AABB，与箱体坐标对齐）
    - item_index:   在输入 items 列表中的索引
    - x,y,z:        放置起点坐标（箱体内，非负）
    - dx,dy,dz:     在 X/Y/Z 轴方向的尺寸
    - rotated_on_base:  是否在底面做了 90° 旋转（仅对可视化/溯源有用）
    - policy:       该件在三维旋转中采用的“上方向策略” (min_up/mid_up/max_up)
    - z_layer_id:   该件位于第几个 Z 层（从 0 开始）
    """
    item_index: int
    x: float; y: float; z: float
    dx: float; dy: float; dz: float
    rotated_on_base: bool
    policy: Policy
    z_layer_id: int

@dataclass
class Solution:
    """
    一个完整方案（合法、已计算体积等指标）
    - Lx, Wy, Hz:   箱体沿 X/Y/Z 的边长（未排序视图：贴合内部坐标）
    - L,W,H:        排序后的尺寸（L≥W≥H），便于对比与选型
    - volume:       体积 L*W*H
    - fill:         装载率（sum(items_vol)/volume），上限 1.0
    - style, gamma, alpha: 风格与惩罚参数（软约束）
    - policy:       本方案使用的“上方向策略”
    - Wcand, Y_limit: 2D 侧的主控制参数（候选层宽/目标层堆深度）
    - seed:         随机种子（复现）
    - placements:   全部物品的 3D 放置信息（无碰撞、无越界）
    - meta:         其他元数据（订单策略、代价、Z 层统计等）
    """
    Lx: float; Wy: float; Hz: float
    L: float; W: float; H: float
    volume: float; fill: float
    style: Style; gamma: float; alpha: float
    policy: Policy
    Wcand: float
    Y_limit: float
    seed: int
    placements: List[Placement]
    meta: Dict[str, Any]

# ---------------------------- 工具函数（风格与惩罚） ----------------------------

def style_targets(style: Style, gamma: float) -> Tuple[float,float,float]:
    """返回风格目标比例（升序）。仅用于软约束惩罚，不强制等比。"""
    if style == "balanced": return (1.0, 1.0, 1.0)
    if style == "flat":     return (gamma, 1.0, 1.0)
    if style == "slender":  return (gamma, gamma, 1.0)
    raise ValueError("Unknown style")

def aspect_penalty(L: float, W: float, H: float, r_sorted: Tuple[float,float,float]) -> float:
    """
    形状偏离惩罚（对数比例差，尺度不敏感）
      目标：L/W ≈ r3/r2, W/H ≈ r2/r1
      惩罚 = |log((L/W)/(r3/r2))| + |log((W/H)/(r2/r1))|
    """
    r1, r2, r3 = r_sorted
    t1 = r3 / (r2 if r2>0 else 1e-9)
    t2 = r2 / (r1 if r1>0 else 1e-9)
    a1 = L / (W if W>0 else 1e-9)
    a2 = W / (H if H>0 else 1e-9)
    return abs(math.log(max(a1,1e-9)/t1)) + abs(math.log(max(a2,1e-9)/t2))

def orient_by_policy(d: Tuple[float,float,float], policy: Policy) -> Tuple[float,float,float]:
    """
    将原始尺寸 (x,y,z) 升序为 (a≤b≤c)，并按策略选择“up”（Z轴尺寸）。
      min_up: up=a,  底面=(b,c)
      mid_up: up=b,  底面=(a,c)
      max_up: up=c,  底面=(a,b)
    返回 (base1, base2, up)。底面后续仍允许 90° 旋转。
    """
    a,b,c = sorted(d)
    if policy=="min_up": return (b, c, a)
    if policy=="mid_up": return (a, c, b)
    if policy=="max_up": return (a, b, c)
    raise ValueError

# ---------------------------- 2D 层架排版（带坐标回传） ----------------------------

class Layer2DBase:
    """
    2D 层架基类：内部维护“多条货架”（rows）。每次插入一个底面矩形 (w,h)。
    - Wcand: 行方向的最大宽度（X 轴容量）
    - Y_limit: 允许的总层高（Y 方向）。当需要“开新层”导致总高>Y_limit 时，插入失败（用于触发新 Z 层）
    返回：(ok, x, y, rotated)；ok=False 表示本 2D 层无法再容纳该矩形。
    """
    def __init__(self, Wcand: float, Y_limit: float):
        self.Wcand = Wcand
        self.Y_limit = Y_limit
        self.rows: List[Dict[str,float]] = []  # 每条 row = {"used": float, "h": float, "y0": float}
        self.Lx_max = 0.0
        self.Wy_total = 0.0

    # 供子类调用：开新行
    def _open_new_row(self, init_w: float, init_h: float) -> Tuple[bool, float, float]:
        y0 = self.Wy_total
        # 如果开新行会超过 Y_limit，则判失败（除非 rows 为空，我们允许至少放下一行）
        if self.rows and (y0 + init_h > self.Y_limit + 1e-9):
            return False, 0.0, 0.0
        self.rows.append({"used": init_w, "h": init_h, "y0": y0})
        self.Wy_total = y0 + init_h
        self.Lx_max = max(self.Lx_max, init_w)
        return True, 0.0, y0

    def size(self) -> Tuple[float,float]:
        """返回当前 2D 层占用：Lx_max (X方向最大行宽), Wy_total (Y方向总层高)"""
        return self.Lx_max, self.Wy_total

    # 子类需实现：insert(w,h) -> (ok, x, y, rotated)
    def insert(self, w: float, h: float) -> Tuple[bool,float,float,bool]:
        raise NotImplementedError


class NFDHPacker(Layer2DBase):
    """Next-Fit Decreasing Height：当前行放不下就开新行。"""
    def insert(self, w: float, h: float) -> Tuple[bool,float,float,bool]:
        rot = False
        # 若无行，先开一行
        if not self.rows:
            # 如果 w>Wcand 但 h<=Wcand，允许底面旋转
            if w > self.Wcand and h <= self.Wcand:
                w, h = h, w; rot = True
            ok, x0, y0 = self._open_new_row(w, h)
            return (ok, x0, y0, rot) if ok else (False,0,0,False)

        # 尝试放在最后一行
        row = self.rows[-1]
        # 尝试旋转以适配
        if row["used"] > 0 and row["used"] + w > self.Wcand and row["used"] + h <= self.Wcand:
            w, h = h, w; rot = True

        if row["used"] == 0 and w > self.Wcand and h <= self.Wcand:
            w, h = h, w; rot = True

        # 放不下当前行 → 开新行
        if row["used"] > 0 and row["used"] + w > self.Wcand:
            ok, x0, y0 = self._open_new_row(w, h)
            if not ok:
                return False, 0.0, 0.0, False
            return True, 0.0, y0, rot

        # 放入当前行
        x = row["used"]; y = row["y0"]
        row["used"] += w
        row["h"] = max(row["h"], h)
        self.Lx_max = max(self.Lx_max, row["used"])
        self.Wy_total = row["y0"] + row["h"]
        return True, x, y, rot


class FFDHPacker(Layer2DBase):
    """First-Fit Decreasing Height：尝试放入第一条可容纳的行，否则开新行。"""
    def insert(self, w: float, h: float) -> Tuple[bool,float,float,bool]:
        # 先尝试不旋转，再尝试旋转，尽量放进已有行
        for try_rot in (False, True):
            ww, hh = (h,w) if try_rot else (w,h)
            for i,row in enumerate(self.rows):
                if row["used"] + ww <= self.Wcand and hh <= row["h"] + 1e-9:
                    x = row["used"]; y = row["y0"]
                    row["used"] += ww
                    self.Lx_max = max(self.Lx_max, row["used"])
                    return True, x, y, try_rot
        # 开新行
        for try_rot in (False, True):
            ww, hh = (h,w) if try_rot else (w,h)
            ok, x0, y0 = self._open_new_row(ww, hh)
            if ok:
                return True, x0, y0, try_rot
        return False, 0.0, 0.0, False


class BFDHPacker(Layer2DBase):
    """Best-Fit Decreasing Height：选择放入后行剩余宽度最小的那一行，否则开新行。"""
    def insert(self, w: float, h: float) -> Tuple[bool,float,float,bool]:
        best = None
        # 尝试所有行与两种旋转
        for try_rot in (False, True):
            ww, hh = (h,w) if try_rot else (w,h)
            for i,row in enumerate(self.rows):
                if row["used"] + ww <= self.Wcand and hh <= row["h"] + 1e-9:
                    gap = self.Wcand - (row["used"] + ww)
                    if (best is None) or (gap < best[0]):
                        best = (gap, i, try_rot, ww, hh)
        if best is not None:
            _, i, try_rot, ww, hh = best
            row = self.rows[i]
            x = row["used"]; y = row["y0"]
            row["used"] += ww
            self.Lx_max = max(self.Lx_max, row["used"])
            return True, x, y, try_rot
        # 开新行
        for try_rot in (False, True):
            ww, hh = (h,w) if try_rot else (w,h)
            ok, x0, y0 = self._open_new_row(ww, hh)
            if ok:
                return True, x0, y0, try_rot
        return False, 0.0, 0.0, False


PACKERS: Dict[Alg2D, Callable[[float,float], Layer2DBase]] = {
    "NFDH": lambda Wcand, Ylim: NFDHPacker(Wcand, Ylim),
    "FFDH": lambda Wcand, Ylim: FFDHPacker(Wcand, Ylim),
    "BFDH": lambda Wcand, Ylim: BFDHPacker(Wcand, Ylim),
}

# ---------------------------- 3D 多层 Z 布局（返回坐标） ----------------------------

def pack_3d_multilayer(
    items_base_up: List[Tuple[float,float,float,int,Policy]],
    Wcand: float,
    Y_limit: float,
    alg: Alg2D = "NFDH"
) -> Tuple[float,float,float,List[Placement],Dict[str,Any]]:
    """
    多层 Z 堆叠：按照 up 高度降序，将矩形依次插入当前 Z 层的 2D 层架。
    若某件放不下（会导致超出 Y_limit），则开启新 Z 层。

    参数
    ----
    items_base_up : [(base1,base2,up,item_index,policy), ...]
    Wcand         : X 方向候选宽度（每层共用）
    Y_limit       : 单层允许的 Y 方向高度和（货架叠加）。若为 inf，则单层不设限制（退化为单层）
    alg           : "NFDH"/"FFDH"/"BFDH"

    返回
    ----
    (Lx, Wy, Hz, placements, stats)
      Lx: 各 Z 层中 Lx_max 的最大值
      Wy: 各 Z 层中 Wy_total 的最大值（作为箱体 Y 尺寸）
      Hz: 各 Z 层高度之和（箱体 Z 尺寸）
      placements: 每件货的三维放置信息（无碰撞、无越界）
      stats: {"num_z_layers": int, "z_layer_heights": List[float], "alg": alg}
    """
    # Z 层集合
    z_layers: List[Dict[str,Any]] = []  # 每层：{"packer": Layer2DBase, "z0": float, "z_h": float, "items": [placements]}
    placements: List[Placement] = []

    # 先按 up 降序放置（高的优先）
    items_sorted = sorted(items_base_up, key=lambda t: t[2], reverse=True)

    def open_new_layer(z0: float) -> Dict[str,Any]:
        packer = PACKERS[alg](Wcand, Y_limit)
        return {"packer": packer, "z0": z0, "z_h": 0.0, "items": []}

    # 第 0 层
    z_layers.append(open_new_layer(0.0))

    for (b1,b2,up,iidx,pol) in items_sorted:
        placed = False
        # 尝试放到“当前层”
        layer = z_layers[-1]
        packer: Layer2DBase = layer["packer"]
        ok, x, y, rot = packer.insert(b1, b2)
        if ok:
            # 记录
            dx, dy = (b2,b1) if rot else (b1,b2)
            z = layer["z0"]
            placements.append(Placement(
                item_index=iidx, x=x, y=y, z=z,
                dx=dx, dy=dy, dz=up,
                rotated_on_base=rot, policy=pol, z_layer_id=len(z_layers)-1
            ))
            layer["z_h"] = max(layer["z_h"], up)
            placed = True
        else:
            # 开新 Z 层
            z0_new = z_layers[-1]["z0"] + z_layers[-1]["z_h"]
            z_layers.append(open_new_layer(z0_new))
            layer = z_layers[-1]
            packer = layer["packer"]
            ok2, x2, y2, rot2 = packer.insert(b1, b2)
            if not ok2:
                # 理论上只要 Wcand >= max min(b1,b2) 且 Y_limit >= min(b1,b2)，都应该能放下；
                # 若此处失败，说明 Y_limit 非常小。此时强制开行放置（忽略 Y_limit），以保证可行性。
                packer.Y_limit = float("inf")
                ok2, x2, y2, rot2 = packer.insert(b1, b2)
            dx, dy = (b2,b1) if rot2 else (b1,b2)
            z2 = layer["z0"]
            placements.append(Placement(
                item_index=iidx, x=x2, y=y2, z=z2,
                dx=dx, dy=dy, dz=up,
                rotated_on_base=rot2, policy=pol, z_layer_id=len(z_layers)-1
            ))
            layer["z_h"] = max(layer["z_h"], up)

    # 汇总尺寸
    Lx = max((layer["packer"].size()[0] for layer in z_layers), default=0.0)
    Wy = max((layer["packer"].size()[1] for layer in z_layers), default=0.0)
    Hz = sum((layer["z_h"] for layer in z_layers))

    stats = {
        "num_z_layers": len(z_layers),
        "z_layer_heights": [layer["z_h"] for layer in z_layers],
        "alg": alg
    }
    return Lx, Wy, Hz, placements, stats

# ---------------------------- 候选生成（含多层Z、带坐标） ----------------------------

def generate_candidates_with_layout(
    items: List[Tuple[float,float,float]],
    n_samples: int = 800,
    style_choices: List[Style] = ["balanced","flat","slender"],
    gamma_range=(0.45, 0.85),
    alpha_range=(0.05, 0.35),
    orders: List[str] = ["long","area","short","height","random"],
    alg_choices: List[Alg2D] = ["NFDH","FFDH","BFDH"],
    W_scale=(0.55, 1.70),
    Y_scale=(0.55, 1.70),
    pad: float = 0.0,
    seed: int = 2026
) -> List[Solution]:
    """
    生成大量候选解（含 Z 层与坐标），用于后续筛选与多样化选择。
    - W_scale/Y_scale：围绕 A0=√(总底面积) 的采样范围；flat 倾向更大底面、slender 倾向更小底面；
    - Y_limit：若为 inf，退化为单层 Z。建议设置为采样值，促生多层 Z 形态。
    """
    rng = random.Random(seed)
    items_vol = sum(x*y*z for (x,y,z) in items)

    def order_key(order: str):
        def key(r):  # r=(w,h,up,idx,policy)
            w,h,up,_,__ = r
            if order=="long":   return -max(w,h)
            if order=="area":   return -(w*h)
            if order=="short":  return -min(w,h)
            if order=="height": return -h
            return rng.random()
        return key

    cands: List[Solution] = []

    for _ in range(n_samples):
        # 旋转策略
        policy: Policy = rng.choice(["min_up","mid_up","max_up"])
        oriented = [orient_by_policy(d, policy) for d in items]  # (b1,b2,up)
        rects = [(min(b1,b2), max(b1,b2), up, i, policy) for i,(b1,b2,up) in enumerate(oriented)]
        total_area = sum(w*h for (w,h,*_) in rects)
        min_strip = max(min(w,h) for (w,h,*_) in rects)

        # 风格与宽度/深度采样
        style = rng.choice(style_choices)
        gamma = rng.uniform(*gamma_range)
        alpha = rng.uniform(*alpha_range)
        r_sorted = tuple(sorted(style_targets(style, gamma)))
        A0 = math.sqrt(max(total_area, 1e-9))
        bias = 1.15 if style=="flat" else (0.9 if style=="slender" else 1.0)
        Wcand = max(rng.uniform(*W_scale)*A0*bias, min_strip)

        # Y_limit 决定是否会分多层 Z；取较大的也会造成“厚底面、少 Z 层”
        Y_limit = max(rng.uniform(*Y_scale)*A0*bias, min_strip)

        # 排序以形成不同形态
        order = rng.choice(orders)
        rects_sorted = sorted(rects, key=order_key(order))

        # 2D 算法变体
        alg = rng.choice(alg_choices)

        # 多层 Z 布局
        Lx, Wy, Hz, placements, stats = pack_3d_multilayer(
            rects_sorted, Wcand, Y_limit, alg=alg
        )

        # 加 padding（不做取整）
        Lx_p, Wy_p, Hz_p = Lx + pad, Wy + pad, Hz + pad
        L, W, H = sorted((Lx_p, Wy_p, Hz_p), reverse=True)
        volume = L*W*H
        fill = min(1.0, items_vol/max(volume,1e-9))
        pen = aspect_penalty(L, W, H, r_sorted)
        cost = volume * (1.0 + alpha * pen)

        cands.append(Solution(
            Lx=Lx_p, Wy=Wy_p, Hz=Hz_p,
            L=L, W=W, H=H,
            volume=volume, fill=fill,
            style=style, gamma=gamma, alpha=alpha,
            policy=policy, Wcand=Wcand, Y_limit=Y_limit,
            seed=rng.randrange(1<<30),
            placements=placements,
            meta={"order": order, "pen": pen, "cost": cost, **stats}
        ))

    return cands

# ---------------------------- 合法性校验（碰撞 + 越界） ----------------------------

def check_solution_legality(sol: Solution, eps: float = 1e-9) -> Tuple[bool, Optional[str]]:
    """逐对检查 3D AABB 碰撞 + 越界。"""
    Lx, Wy, Hz = sol.Lx, sol.Wy, sol.Hz
    P = sol.placements
    # 越界
    for p in P:
        if p.x < -eps or p.y < -eps or p.z < -eps:
            return False, f"negative coordinate at item {p.item_index}"
        if p.x + p.dx > Lx + eps: return False, f"overflow X at item {p.item_index}"
        if p.y + p.dy > Wy + eps: return False, f"overflow Y at item {p.item_index}"
        if p.z + p.dz > Hz + eps: return False, f"overflow Z at item {p.item_index}"
    # 碰撞（严格分离轴）
    def overlap(a0,a1,b0,b1):
        return (a0 < b1 - eps) and (b0 < a1 - eps)
    n = len(P)
    for i in range(n):
        for j in range(i+1, n):
            A, B = P[i], P[j]
            if (overlap(A.x, A.x+A.dx, B.x, B.x+B.dx)
                and overlap(A.y, A.y+A.dy, B.y, B.y+B.dy)
                and overlap(A.z, A.z+A.dz, B.z, B.z+B.dz)):
                return False, f"collision between items {A.item_index} and {B.item_index}"
    return True, None

# ---------------------------- 去重：尺寸 + 布局签名（含 Z 层） ----------------------------

def layout_signature(sol: Solution, grid: float = 1.0) -> Tuple:
    """
    生成布局签名（粗粒度）：
      - 量化后的 (Lx, Wy, Hz)
      - Z 层高度分布（量化）
      - 每层的“行起点 x”分布（量化后排序），近似反映形态
    """
    def q(x): return round(x / grid)
    sig_layers = {}
    for p in sol.placements:
        z0 = q(p.z); z1 = q(p.z + p.dz)
        key = (z0, z1)
        sig_layers.setdefault(key, []).append(q(p.x))
    layers_sorted = tuple(sorted((k, tuple(sorted(v))) for k,v in sig_layers.items()))
    return (q(sol.Lx), q(sol.Wy), q(sol.Hz), layers_sorted)

def is_similar(a: Solution, b: Solution, tol: float = 0.03) -> bool:
    """尺寸相对公差 + 布局签名一致 → 判为相似（去重）。"""
    def close_rel(x,y):
        return abs(x - y) <= tol * max(1.0, (x+y)/2.0)
    dims_ok = close_rel(a.L,b.L) and close_rel(a.W,b.W) and close_rel(a.H,b.H)
    if not dims_ok: return False
    return layout_signature(a) == layout_signature(b)

def deduplicate(solutions: List[Solution], tol: float = 0.03) -> List[Solution]:
    uniq: List[Solution] = []
    for s in solutions:
        if not any(is_similar(s, t, tol=tol) for t in uniq):
            uniq.append(s)
    return uniq

# ---------------------------- 多样性选择（质量预筛 + max–min） ----------------------------

def select_diverse_legal(
    cands: List[Solution],
    K: int = 20,
    quality_top_ratio: float = 0.35,
    dedup_tol: float = 0.03,
    legality_eps: float = 1e-9
) -> List[Solution]:
    """
    - 合法性过滤（无碰撞、越界）；
    - 质量预筛：按 cost=volume*(1+alpha*pen)；
    - 去重：尺寸公差+布局签名；
    - max–min：在特征空间（logL,logW,logH,fill,L/W,W/H）做远离选择。
    """
    legal = []
    for s in cands:
        ok, _ = check_solution_legality(s, eps=legality_eps)
        if ok: legal.append(s)
    if not legal: return []

    scored = sorted(legal, key=lambda s: s.meta["cost"])
    pool = scored[:max(1, int(len(scored)*quality_top_ratio))]
    pool = deduplicate(pool, tol=dedup_tol)
    if not pool: return []

    def feat(s: Solution):
        return [
            math.log(max(s.L,1e-9)),
            math.log(max(s.W,1e-9)),
            math.log(max(s.H,1e-9)),
            s.fill,
            s.L/max(s.W,1e-9),
            s.W/max(s.H,1e-9),
        ]
    F = [feat(s) for s in pool]
    mins = [min(v[i] for v in F) for i in range(len(F[0]))]
    maxs = [max(v[i] for v in F) for i in range(len(F[0]))]
    def norm(v): return [(v[i]-mins[i])/(max(maxs[i]-mins[i],1e-9)) for i in range(len(v))]
    NF = [norm(v) for v in F]

    chosen_idx = [min(range(len(pool)), key=lambda i: pool[i].volume)]
    def dist(i,j):
        a,b = NF[i], NF[j]
        return math.sqrt(sum((a[t]-b[t])**2 for t in range(len(a))))
    while len(chosen_idx) < min(K, len(pool)):
        best_j, best_d = None, -1.0
        for j in range(len(pool)):
            if j in chosen_idx: continue
            d = min(dist(j,i) for i in chosen_idx)
            if d > best_d:
                best_d, best_j = d, j
        chosen_idx.append(best_j)
    return [pool[i] for i in chosen_idx]

# ---------------------------- 最小可运行示例 ----------------------------

if __name__ == "__main__":
    # 1) 你的 MBB 列表（单位自定，输入/输出同单位）
    items = [
        (23.4, 17.2,  8.0),
        (10.0, 10.0, 10.0),
        (40.0, 12.0,  6.0),
        (18.0,  9.0,  5.0),
        (16.0, 14.0,  7.0),
        (22.0,  8.0,  8.0),
        (12.0, 12.0,  4.0),
    ]

    # 2) 生成候选（多层Z + 三种2D算法 + 多排序 + 风格软约束）
    cands = generate_candidates_with_layout(
        items,
        n_samples=1200,         # 候选越多 → 形态越丰富
        pad=0.0,
        seed=42
    )

    # 3) 选择差异显著且合法的 K 个方案
    diverse = select_diverse_legal(
        cands,
        K=20,
        quality_top_ratio=0.35,
        dedup_tol=0.03
    )

    # 4) 打印输出（含坐标细节）
    for k, s in enumerate(diverse, 1):
        print(f"\n[方案{k:02d}] 盒内坐标(Lx,Wy,Hz) = {s.Lx:.2f}, {s.Wy:.2f}, {s.Hz:.2f}  "
              f"→ 排序(L≥W≥H) = {s.L:.2f} × {s.W:.2f} × {s.H:.2f}  "
              f"| V={s.volume:.1f}  fill={s.fill:.3f}  "
              f"| z_layers={s.meta['num_z_layers']}  alg={s.meta['alg']}  "
              f"style={s.style}(γ={s.gamma:.2f}, α={s.alpha:.2f}) policy={s.policy} "
              f"Wcand={s.Wcand:.2f} Y_limit={s.Y_limit:.2f}")

        print("  放置明细：item  zL  x     y     z   |   dx    dy    dz  | base_rot policy")
        for p in s.placements:
            print(f"    {p.item_index:>4d}  {p.z_layer_id:>2d}  "
                  f"{p.x:>6.2f} {p.y:>6.2f} {p.z:>6.2f}  | "
                  f"{p.dx:>6.2f} {p.dy:>6.2f} {p.dz:>6.2f}  | "
                  f"{int(p.rotated_on_base):>7d}   {p.policy}")
