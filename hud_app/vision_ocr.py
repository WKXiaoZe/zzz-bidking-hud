# -*- coding: utf-8 -*-
"""
迷宫诡域：拍卖大亨 (ZenkovBidKing) 纯外部视觉与 OCR 识别模块
安全边界声明：
- 严禁读取任何游戏进程内存、严禁调用 OpenProcess / ReadProcessMemory / VirtualAlloc 等进程句柄或内存 API
- 仅使用桌面窗口坐标查询 (GetClientRect/ClientToScreen) + 桌面截屏 (PIL.ImageGrab.grab) + 本地 OpenCV / RapidOCR
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageGrab

DATA_ROOT = Path(__file__).resolve().parent.parent
ALL_IN_ONE_JSON = DATA_ROOT / "01_structured_json" / "bidking_all_in_one.json"
CALIBRATION_JSON = Path(__file__).resolve().parent / "calibration.json"

# 16:9 标准游戏客户区下各个 UI 区块的归一化坐标 (实测自正式服 3.4.0 教程实机图 568x320)
NORM_16_9_GRID = (79.0 / 568.0, 71.0 / 320.0, 319.0 / 568.0, 271.0 / 320.0)
NORM_16_9_RIGHT_PANEL = (332.0 / 568.0, 42.0 / 320.0, 545.0 / 568.0, 308.0 / 320.0)
NORM_16_9_BOTTOM_FLASH = (165.0 / 568.0, 286.0 / 320.0, 325.0 / 568.0, 315.0 / 320.0)
NORM_16_9_TOP_COINS = (450.0 / 568.0, 5.0 / 320.0, 530.0 / 568.0, 28.0 / 320.0)

VALID_SHAPES = {
    (1, 1): 11,
    (1, 2): 12,
    (2, 1): 21,
    (2, 2): 22,
    (2, 3): 23,
    (3, 2): 32,
    (3, 3): 33,
    (3, 4): 34,
    (4, 3): 43,
}

RARITY_BGR_BG = {
    "C": np.array([72, 128, 62], dtype=np.float32),
    "B": np.array([155, 98, 40], dtype=np.float32),
    "A": np.array([138, 48, 108], dtype=np.float32),
    "S": np.array([12, 102, 131], dtype=np.float32),
    "Z": np.array([12, 16, 145], dtype=np.float32),
}


@dataclass
class RecognizedGridItem:
    slot_index: int
    row: int
    col: int
    rows_h: int
    cols_w: int
    shape_known: bool
    shape_id: Optional[int]          # None 表示虚线1x1占位(轮廓未知)
    rarity_code: Optional[str]       # 'C','B','A','S','Z' 或 None(灰色未知)
    category_id: Optional[int]       # 1..6 或 None
    category_name: Optional[str] = None
    revealed_item_id: Optional[int] = None
    revealed_item_name: Optional[str] = None
    revealed_item_value: Optional[int] = None
    confidence: float = 1.0


@dataclass
class ParsedStatClue:
    clue_id: int
    name_cn: str
    metric: str                      # max_rarity, mean_cell_value, sum_cells, count_items, sum_value, mean_item_value
    filter_type: str                 # all_items, rarity, category, exact_cells, highest_rarity_item, largest_cells_item
    target_value: Any                # int 或 rarity_code ('C'..'Z')
    rarity_code: Optional[str] = None
    category_id: Optional[int] = None
    exact_cells: Optional[int] = None
    is_single_sample: bool = False
    raw_text: str = ""


@dataclass
class CandidateClueOption:
    slot_pos: int                    # 1=上卡, 2=中卡, 3=下卡
    slot_label: str                  # "上卡 #1" | "中卡 #2" | "下卡 #3"
    clue_id: int
    star: int
    name_cn: str
    preview_desc_cn: str
    button_price: int
    available: bool = True
    my_leading: bool = False


@dataclass
class WarehouseSlotInfo:
    """获拍入库页（7列×2行=14格）单个物品槽位识别结果"""
    slot_idx: int                        # 0..13 (row*7 + col)
    row: int                             # 0 | 1
    col: int                             # 0..6
    empty: bool = True
    rarity_code: Optional[str] = None    # 'Z'(红) | 'S'(金) | 'A'(紫) | 'B'(蓝) | 'C'(绿) | None
    checked: bool = False                # 右上角圆圈内是否已打亮黄绿 ✓
    focused: bool = False                # 当前手柄绿黄外框是否聚焦在此格


@dataclass
class ScreenScanResult:
    stage_id: Optional[int] = None   # 1=大众场, 2=新贵场, 3=富豪场
    round_num: Optional[int] = None  # 1..4
    # lobby | role_select | matching | match_ready | transition | clue_buy | clue_public | clue_auction
    # flash_confirm | flash_bid | clue_phase | final_auction | settlement | warehouse_pick | clue_or_unknown
    phase: str = "clue_or_unknown"
    sunk_cost: Optional[int] = None
    flash_bid_fee: Optional[int] = None
    ref_min_value: Optional[int] = None
    ref_max_value: Optional[int] = None
    highest_bid: Optional[int] = None
    my_bid: Optional[int] = None
    wallet_coins: Optional[int] = None
    countdown_sec: Optional[int] = None
    round_purchased_done: bool = False
    purchases_left: Optional[int] = None
    my_phase_ready: bool = False             # 1P 头像右上角已打绿色对勾 ✓（我方已按继续锁定，正等其他玩家）
    flash_bidder_seat: Optional[str] = None  # '1P' | '2P' | '3P' | '4P' (左侧头像金色抢拍铃铛徽章检测)
    opponent_flash_bid: bool = False         # 2P/3P/4P 发起了提前抢拍（握有「仅抢拍者可查看」私密线索）
    my_flash_bid: bool = False               # 1P(我方) 发起了提前抢拍
    grid_animating: bool = False             # 线索揭晓扫光/翻牌瞬态帧标记（命中时保持上一帧稳定网格防跳变）
    # 手柄 UI 视觉闭环定位字段
    lobby_focus_stage: Optional[int] = None      # 大厅亮黄框当前焦点场次: 1 | 2 | 3
    lobby_agent_skill: Optional[str] = None      # 大厅右下角胶囊当前已选代理人技能短名 (12个唯一)
    match_ready_focus: Optional[str] = None      # 'ready' | 'reject'
    flash_confirm_focus: Optional[str] = None    # 'confirm' | 'cancel'
    focus_card_slot: Optional[int] = None        # 线索购买/拍卖右侧亮黄框当前焦点卡: 1 | 2 | 3
    focus_raise_idx: Optional[int] = None        # 终局拍卖底部3个调价按钮焦点: 0(-) | 1(+) | 2(++)
    my_rank_final: Optional[int] = None          # 终局拍卖我方红标当前排名: 1..4
    my_leading_final: bool = False               # 终局拍卖我方是否为有效最高价领先 (highest_bid>0且排1st或按钮显示已领先)
    final_bids_left: Optional[int] = None        # 终局拍卖剩余可出价次数 (0..5)
    final_cannot_bid_reason: Optional[str] = None  # 'leading' | 'no_count' | 'no_funds' | 'price_low'
    final_opponent_bids: List[int] = field(default_factory=list)  # 终局 1st~4th 榜中除我方外所有有效对手报价 (>0)
    warehouse_confirm_popup: bool = False        # 获拍后入库页弹出的二次确认弹窗
    warehouse_slots: List[WarehouseSlotInfo] = field(default_factory=list)  # 获拍入库页 7x2 槽位状态
    warehouse_focus_idx: Optional[int] = None    # 获拍入库页当前手柄绿黄焦点所在槽位 (0..13)
    reward_confirm_focused: bool = True          # 获得奖励弹窗(如获拍折算竞拍硬币)下方「确认」按钮是否高亮
    notice_popup_text: str = ""                  # 通用提示/竞价过低确认弹窗摘要文案
    notice_confirm_focused: Optional[bool] = None  # 提示弹窗「确认」按钮是否已高亮聚焦
    notice_popup_has_cancel: bool = False        # 提示弹窗是否同时含取消按钮
    exit_confirm_focus: Optional[str] = None     # 中途退出确认弹窗焦点: 'cancel' | 'confirm'
    is_black_screen: bool = False                # 纯黑屏切场标记（防卡死探测区分纯黑载入与静态未知弹窗）
    settle_box_value: Optional[int] = None
    settle_winner_spend: Optional[int] = None
    settle_winner_profit: Optional[int] = None
    settle_winner_name: Optional[str] = None
    settle_my_won: Optional[bool] = None
    settle_my_profit: Optional[int] = None
    grid_bbox_in_image: Optional[Tuple[int, int, int, int]] = None
    grid_items: List[RecognizedGridItem] = field(default_factory=list)
    stat_clues: List[ParsedStatClue] = field(default_factory=list)
    candidate_clues: List[CandidateClueOption] = field(default_factory=list)
    ocr_lines: List[Tuple[str, float]] = field(default_factory=list)
    # 「已有线索」右侧抽屉状态与全揭示硬约束（叶瞬光/品类探光/全品质/全轮廓）
    clue_history_tab: Optional[str] = None           # 'record' | 'table'
    clue_history_row_count: int = 0                  # 「记录」页可见有效线索行数
    clue_history_under_phase: Optional[str] = None   # 抽屉底层对局阶段 (如 'final_auction')
    exhausted_categories: List[int] = field(default_factory=list)  # 已全部揭示在盘面上的品类 ID (1..6)
    exhausted_rarities: List[str] = field(default_factory=list)    # 已全部揭示在盘面上的品质码 ('C'..'Z')
    all_shapes_revealed_clue: bool = False                         # 已触发全库透视（全部藏品轮廓精确已知）
    all_rarities_revealed_clue: bool = False                       # 已触发明镜之眼/蕾米埃尔品质全显（盘面无隐藏物品但虚线轮廓未知）


class BidKingVisionRecognizer:
    """外部截图 + 12x10 盲盒网格解析 + RapidOCR 文本解析器"""

    def __init__(self, data_bundle: Optional[Dict[str, Any]] = None):
        if data_bundle is None:
            with open(ALL_IN_ONE_JSON, "r", encoding="utf-8") as f:
                data_bundle = json.load(f)
        self.data = data_bundle
        self.cat_id_to_name = {c["category_id"]: c["name_cn"] for c in self.data["categories"]}
        self.cat_templates: Dict[int, np.ndarray] = {}
        self._load_category_templates()

        # 按 (shape_id, rarity_code) 索引藏品图标，供完整现身藏品匹配
        self.items_by_sr: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
        self._icon_rgba_cache: Dict[str, np.ndarray] = {}
        self._icon_rot_cache: Dict[Tuple[str, int], Optional[np.ndarray]] = {}
        for it in self.data["collectibles"]:
            key = (it["shape_id"], it["rarity_code"])
            self.items_by_sr.setdefault(key, []).append(it)

        self._ocr_engine = None
        self._clue_regexes = self._compile_stat_clue_regexes()
        self._preview_clue_index = self._build_preview_clue_index()
        self._agent_skill_names: List[str] = [
            a["skill"]["name_cn"] for a in self.data.get("agents", []) if a.get("skill", {}).get("name_cn")
        ]

    def _load_category_templates(self) -> None:
        for c in self.data["categories"]:
            p = DATA_ROOT / c["icon_path"]
            ic = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if ic is not None and ic.shape[2] == 4:
                alpha = ic[:, :, 3]
                ys, xs = np.where(alpha > 30)
                if len(ys) > 0:
                    self.cat_templates[c["category_id"]] = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    def _get_item_rgba(self, rel_path: str) -> Optional[np.ndarray]:
        if rel_path not in self._icon_rgba_cache:
            p = DATA_ROOT / rel_path
            ic = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if ic is not None and ic.ndim == 3 and ic.shape[2] == 4:
                self._icon_rgba_cache[rel_path] = ic
            else:
                return None
        return self._icon_rgba_cache[rel_path]

    def _get_item_rgba_rot(self, rel_path: str, angle_deg: int = 0) -> Optional[np.ndarray]:
        """返回紧致裁剪 alpha>20 并按 angle_deg 预旋转缓存的 RGBA 藏品原画（免疫动态呼吸微转）"""
        key = (rel_path, int(angle_deg))
        if key in self._icon_rot_cache:
            return self._icon_rot_cache[key]
        ic = self._get_item_rgba(rel_path)
        if ic is None:
            self._icon_rot_cache[key] = None
            return None
        ys, xs = np.where(ic[:, :, 3] > 20)
        if len(ys) == 0:
            self._icon_rot_cache[key] = None
            return None
        cropped = ic[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        if angle_deg == 0:
            self._icon_rot_cache[key] = cropped
            return cropped
        h, w = cropped.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        M = cv2.getRotationMatrix2D((cx, cy), float(angle_deg), 1.0)
        cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
        nw = max(4, int(np.ceil(h * sin_a + w * cos_a)))
        nh = max(4, int(np.ceil(h * cos_a + w * sin_a)))
        M[0, 2] += (nw / 2.0) - cx
        M[1, 2] += (nh / 2.0) - cy
        rot = cv2.warpAffine(
            cropped,
            M,
            (nw, nh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        rys, rxs = np.where(rot[:, :, 3] > 20)
        if len(rys) > 0:
            rot = rot[rys.min() : rys.max() + 1, rxs.min() : rxs.max() + 1]
        self._icon_rot_cache[key] = rot
        return rot

    def get_ocr(self):
        if self._ocr_engine is None:
            from rapidocr import RapidOCR
            self._ocr_engine = RapidOCR()
        return self._ocr_engine

    # ------------------------------------------------------------------
    # 纯外部桌面截屏与校准配置读写
    # ------------------------------------------------------------------
    @staticmethod
    def load_calibration() -> Dict[str, Any]:
        if CALIBRATION_JSON.exists():
            try:
                with open(CALIBRATION_JSON, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    @staticmethod
    def save_calibration(cfg: Dict[str, Any]) -> None:
        with open(CALIBRATION_JSON, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)

    @staticmethod
    def find_zzz_client_bbox(require_foreground: bool = True) -> Tuple[Optional[Tuple[int, int, int, int]], str]:
        """
        纯桌面窗口管理器坐标查询 (仅调 user32 EnumWindows / GetForegroundWindow / GetClientRect / ClientToScreen)：
        不打开任何进程句柄 (零 OpenProcess)、不读任何进程内存。
        当 require_foreground=True 时，若用户 Alt+Tab 切到了 QQ/浏览器等其他前台软件，自动暂停抓屏防误识别聊天截图。
        返回: (bbox_or_None, status_reason)
        """
        if os.name != "nt":
            return None, "non_windows"
        u32 = ctypes.windll.user32
        fg_hwnd = u32.GetForegroundWindow()
        fg_title_buf = ctypes.create_unicode_buffer(256)
        if fg_hwnd:
            u32.GetWindowTextW(fg_hwnd, fg_title_buf, 256)
        fg_title = fg_title_buf.value.strip()

        found_rects: List[Tuple[int, int, Tuple[int, int, int, int]]] = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _enum_cb(hwnd, _lparam):
            if not u32.IsWindowVisible(hwnd) or u32.IsIconic(hwnd):
                return True
            title_buf = ctypes.create_unicode_buffer(256)
            cls_buf = ctypes.create_unicode_buffer(256)
            u32.GetWindowTextW(hwnd, title_buf, 256)
            u32.GetClassNameW(hwnd, cls_buf, 256)
            title = title_buf.value.strip()
            cls = cls_buf.value.strip()
            if not title or "拍卖大亨" in title or "HUD" in title:
                return True
            is_unity_zzz = (cls == "UnityWndClass") and (
                title in ("绝区零", "ZenlessZoneZero", "Zenless Zone Zero")
                or title.startswith("绝区零")
                or "zenless" in title.lower()
            )
            is_title_zzz = title in ("绝区零", "ZenlessZoneZero", "Zenless Zone Zero")
            if is_unity_zzz or is_title_zzz:
                rc = wintypes.RECT()
                pt = wintypes.POINT(0, 0)
                if u32.GetClientRect(hwnd, ctypes.byref(rc)) and u32.ClientToScreen(hwnd, ctypes.byref(pt)):
                    cw, ch = int(rc.right - rc.left), int(rc.bottom - rc.top)
                    if cw >= 480 and ch >= 270:
                        prio = 2 if is_unity_zzz else 1
                        found_rects.append((prio * cw * ch, int(hwnd), (int(pt.x), int(pt.y), int(pt.x + cw), int(pt.y + ch))))
            return True

        u32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        if not found_rects:
            return None, "not_found"
        found_rects.sort(key=lambda x: -x[0])
        _, zzz_hwnd, zzz_bbox = found_rects[0]

        if require_foreground and fg_hwnd:
            is_zzz_fg = (int(fg_hwnd) == zzz_hwnd) or (fg_title in ("绝区零", "ZenlessZoneZero", "Zenless Zone Zero"))
            is_hud_fg = ("拍卖大亨" in fg_title) or ("决策HUD" in fg_title)
            if not (is_zzz_fg or is_hud_fg):
                return None, f"background({fg_title[:18]})"

        return zzz_bbox, "ok"

    @staticmethod
    def grab_desktop_region(
        bbox: Optional[Tuple[int, int, int, int]] = None,
        mask_rect_screen: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """仅使用 PIL.ImageGrab.grab 截取桌面像素，并自动涂黑本 HUD 自身悬浮窗重叠区，彻底杜绝自截屏污染"""
        try:
            pil_img = ImageGrab.grab(bbox=bbox, all_screens=(bbox is not None))
        except OSError:
            pil_img = ImageGrab.grab(bbox=bbox)
        rgb = np.array(pil_img)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if mask_rect_screen is not None:
            ox = bbox[0] if bbox is not None else 0
            oy = bbox[1] if bbox is not None else 0
            hx0, hy0, hx1, hy1 = mask_rect_screen
            ix0 = max(0, hx0 - ox)
            iy0 = max(0, hy0 - oy)
            ix1 = min(bgr.shape[1], hx1 - ox)
            iy1 = min(bgr.shape[0], hy1 - oy)
            if ix1 > ix0 and iy1 > iy0:
                bgr[iy0:iy1, ix0:ix1] = 0
        return bgr

    @staticmethod
    def strip_window_titlebar(bgr: np.ndarray) -> Tuple[np.ndarray, int]:
        """若截图包含顶部桌面背景 + 白色/浅色 Windows 窗口标题栏(如 '绝区零  - □ ×')，自动定位标题栏下沿裁出纯净客户区"""
        h, w = bgr.shape[:2]
        if h < 200 or w < 300:
            return bgr, 0
        scan_h = min(160, h // 4)
        gray = cv2.cvtColor(bgr[:scan_h, :], cv2.COLOR_BGR2GRAY)
        row_means = gray.mean(axis=1)
        # 查找连续 >= 12 行亮度 > 175 的浅色窗口标题栏带，且其正下方紧邻游戏黑底 (< 55)
        bright = row_means > 175.0
        best_cut = 0
        r = 0
        while r < scan_h:
            if bright[r]:
                r_end = r
                while r_end < scan_h and bright[r_end]:
                    r_end += 1
                if (r_end - r) >= 10 and r_end + 2 < scan_h and float(row_means[r_end + 2]) < 60.0:
                    best_cut = r_end
                r = r_end
            else:
                r += 1
        if best_cut > 0:
            return bgr[best_cut:, :], best_cut
        return bgr, 0

    # ------------------------------------------------------------------
    # 12x10 盲盒网格定位（支持校准框、16:9 窗口自适应微调、全图自动轮廓搜索）
    # ------------------------------------------------------------------
    def locate_12x10_grid(
        self,
        bgr: np.ndarray,
        explicit_grid_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[int, int, int, int]:
        h, w = bgr.shape[:2]
        if explicit_grid_bbox is not None:
            x0, y0, x1, y1 = explicit_grid_bbox
            return (max(0, x0), max(0, y0), min(w, x1), min(h, y1))

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # 1) 若输入画面接近 16:9 (如 1920x1080, 2560x1440, 1600x900, 568x320)，直接使用标准归一化坐标并做微米级内边梯度对齐
        aspect = w / max(1.0, float(h))
        if 1.68 <= aspect <= 1.82:
            gx0 = int(round(w * NORM_16_9_GRID[0]))
            gy0 = int(round(h * NORM_16_9_GRID[1]))
            gx1 = int(round(w * NORM_16_9_GRID[2]))
            gy1 = int(round(h * NORM_16_9_GRID[3]))
            return (gx0, gy0, gx1, gy1)

        # 2) 非标准比例桌面截图：查找宽高比约 1.20 (12:10) 的大面积暗色矩形容器
        dark_mask = (gray < 40).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_bbox = None
        best_area = 0
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < 120 or ch < 100:
                continue
            ar = cw / float(ch)
            if 1.12 <= ar <= 1.28 and cw * ch > best_area:
                best_area = cw * ch
                best_bbox = (x, y, x + cw, y + ch)
        if best_bbox is not None:
            return best_bbox

        # 兜底按 16:9 居中映射
        return (
            int(w * NORM_16_9_GRID[0]),
            int(h * NORM_16_9_GRID[1]),
            int(w * NORM_16_9_GRID[2]),
            int(h * NORM_16_9_GRID[3]),
        )

    # ------------------------------------------------------------------
    # 12x10 盲盒内部单格/多格切分、虚实线判定、品质颜色与图标匹配
    # ------------------------------------------------------------------
    def parse_grid_image(self, grid_bgr: np.ndarray) -> List[RecognizedGridItem]:
        """输入紧贴 12x10 盲盒内框的 BGR 图像，输出识别出的所有非空槽位"""
        gh, gw = grid_bgr.shape[:2]
        if gh < 50 or gw < 60:
            return []

        # 精确区分「终局竞拍半透明黑幕压暗」与「仅有暗蓝/暗紫小格子的正常线索期画面」
        raw_gray = cv2.cvtColor(grid_bgr, cv2.COLOR_BGR2GRAY)
        bg_med_raw = float(np.percentile(raw_gray, 25.0))
        p99 = float(np.percentile(grid_bgr, 99.2))
        if bg_med_raw < 14.0 and 20.0 < p99 < 168.0:
            gain = min(2.2, 210.0 / p99)
            work_grid_bgr = np.clip(grid_bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        else:
            work_grid_bgr = grid_bgr

        # 归一化缩放到标准高分辨率 480x400 (每格精确 40x40 px)，消除不同分辨率像素取整误差
        CELL = 40
        norm_bgr = cv2.resize(work_grid_bgr, (12 * CELL, 10 * CELL), interpolation=cv2.INTER_CUBIC)
        norm_gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)
        norm_hsv = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2HSV)
        bg_med = float(np.percentile(norm_gray, 25.0))

        # Step 1: 判定每个格子是否非空 (基于相对空格底色的对比度 + 饱和度双重判据)
        occupied = np.zeros((10, 12), dtype=bool)
        for r in range(10):
            for c in range(12):
                y0, x0 = r * CELL, c * CELL
                sub_v = norm_hsv[y0 + 3 : y0 + CELL - 3, x0 + 3 : x0 + CELL - 3, 2]
                sub_s = norm_hsv[y0 + 3 : y0 + CELL - 3, x0 + 3 : x0 + CELL - 3, 1]
                v80 = float(np.percentile(sub_v, 80))
                s80 = float(np.percentile(sub_s, 80))
                if v80 > max(38.0, bg_med + 25.0) or (v80 > bg_med + 14.0 and s80 > 65.0):
                    occupied[r, c] = True

        # Step 2: 检测相邻两个非空格之间是否存在“盒子外框分割缝”
        # 同一多格藏品内部跨格处：平滑过渡或连续贴图，不会出现 [高亮边框 -> 深黑缝隙 -> 高亮边框] 的三明治结构
        def has_vertical_wall(r: int, c_left: int) -> bool:
            """检查 (r, c_left) 与 (r, c_left+1) 之间是否有盒子边界墙（要求贯穿暗缝覆盖率防动态图标劈裂）"""
            x_seam = (c_left + 1) * CELL
            y0, y1 = r * CELL + 6, (r + 1) * CELL - 6
            band_v = norm_gray[y0:y1, x_seam - 5 : x_seam + 5].astype(np.float32)
            col_profile = band_v.mean(axis=0)  # 长度 10
            center_min = float(col_profile[3:7].min())
            left_max = float(col_profile[0:4].max())
            right_max = float(col_profile[6:10].max())
            # 贯穿暗缝率：真正相邻盒子间暗缝几乎 100% 贯穿整条格线 (1.00)，动态图标内部黑轮廓线通常仅 0.06~0.66
            seam_strip = norm_gray[r * CELL + 4 : (r + 1) * CELL - 4, x_seam - 2 : x_seam + 2]
            dark_frac = float((seam_strip.min(axis=1) < 58).mean()) if seam_strip.size > 0 else 0.0
            if dark_frac < 0.82:
                return False
            # 典型分界墙：中间有贯穿暗缝(<55)且两侧均有边框峰
            if center_min < 55.0 and (left_max > center_min + 22.0 and right_max > center_min + 22.0):
                return True
            # 若两侧品质不同，仍必须存在真实贯穿暗缝低谷(<62，防动态大尺寸现身藏品内部黑边把 3x2 劈成两半！)
            if center_min < 62.0 and left_max >= center_min + 16.0 and right_max >= center_min + 16.0:
                r_left = self._classify_cell_edge_rarity(norm_hsv[r * CELL : (r + 1) * CELL, c_left * CELL : (c_left + 1) * CELL])
                r_right = self._classify_cell_edge_rarity(norm_hsv[r * CELL : (r + 1) * CELL, (c_left + 1) * CELL : (c_left + 2) * CELL])
                if r_left != r_right:
                    return True
            return False

        def has_horizontal_wall(r_top: int, c: int) -> bool:
            """检查 (r_top, c) 与 (r_top+1, c) 之间是否有盒子边界墙（要求贯穿暗缝覆盖率防动态图标劈裂）"""
            y_seam = (r_top + 1) * CELL
            x0, x1 = c * CELL + 6, (c + 1) * CELL - 6
            band_v = norm_gray[y_seam - 5 : y_seam + 5, x0:x1].astype(np.float32)
            row_profile = band_v.mean(axis=1)
            center_min = float(row_profile[3:7].min())
            top_max = float(row_profile[0:4].max())
            bot_max = float(row_profile[6:10].max())
            seam_strip = norm_gray[y_seam - 2 : y_seam + 2, c * CELL + 4 : (c + 1) * CELL - 4]
            dark_frac = float((seam_strip.min(axis=0) < 58).mean()) if seam_strip.size > 0 else 0.0
            if dark_frac < 0.82:
                return False
            if center_min < 55.0 and (top_max > center_min + 22.0 and bot_max > center_min + 22.0):
                return True
            if center_min < 62.0 and top_max >= center_min + 16.0 and bot_max >= center_min + 16.0:
                r_up = self._classify_cell_edge_rarity(norm_hsv[r_top * CELL : (r_top + 1) * CELL, c * CELL : (c + 1) * CELL])
                r_dn = self._classify_cell_edge_rarity(norm_hsv[(r_top + 1) * CELL : (r_top + 2) * CELL, c * CELL : (c + 1) * CELL])
                if r_up != r_dn:
                    return True
            return False

        # Step 3: 连通矩形提取 (贪心扩展合法形状 1x1 ~ 4x3)
        visited = np.zeros((10, 12), dtype=bool)
        items: List[RecognizedGridItem] = []
        slot_idx = 0

        for r in range(10):
            for c in range(12):
                if not occupied[r, c] or visited[r, c]:
                    continue
                # 向右最大可扩展列数 (最多4列)
                max_w = 1
                while c + max_w < 12 and max_w < 4 and occupied[r, c + max_w] and not visited[r, c + max_w]:
                    if has_vertical_wall(r, c + max_w - 1):
                        break
                    max_w += 1

                # 向下最大可扩展行数 (最多4行)，需保证矩形内每一列都连通且无横墙/竖墙
                max_h = 1
                while r + max_h < 10 and max_h < 4:
                    ok_row = True
                    for cc in range(c, c + max_w):
                        if not occupied[r + max_h, cc] or visited[r + max_h, cc]:
                            ok_row = False
                            break
                        if has_horizontal_wall(r + max_h - 1, cc):
                            ok_row = False
                            break
                        if cc > c and has_vertical_wall(r + max_h, cc - 1):
                            ok_row = False
                            break
                    if not ok_row:
                        break
                    max_h += 1

                # 校验是否在 9 种合法形状内；若超出则回退到最大合法子形状
                if (max_h, max_w) not in VALID_SHAPES:
                    best_hw = (1, 1)
                    for hh in range(max_h, 0, -1):
                        for ww in range(max_w, 0, -1):
                            if (hh, ww) in VALID_SHAPES and hh * ww > best_hw[0] * best_hw[1]:
                                best_hw = (hh, ww)
                    max_h, max_w = best_hw

                visited[r : r + max_h, c : c + max_w] = True
                box_bgr = norm_bgr[r * CELL : (r + max_h) * CELL, c * CELL : (c + max_w) * CELL]
                box_hsv = norm_hsv[r * CELL : (r + max_h) * CELL, c * CELL : (c + max_w) * CELL]
                box_gray = norm_gray[r * CELL : (r + max_h) * CELL, c * CELL : (c + max_w) * CELL]

                # Step 4: 判定 1x1 槽位究竟是“真实 1x1 实线轮廓”还是“轮廓未知的 1x1 虚线占位符”
                if max_h == 1 and max_w == 1:
                    shape_known = self._is_solid_1x1_border(box_gray)
                    shape_id = 11 if shape_known else None
                else:
                    shape_known = True
                    shape_id = VALID_SHAPES[(max_h, max_w)]

                # Step 5: 判定品质颜色 (采样盒子四周内边框环，不受中心藏品原画干扰)
                rarity_code = self._classify_box_rarity(box_hsv)

                # Step 6: 判定品类图标或完整现身藏品原画
                cat_id, cat_score = self._match_category_icon(box_gray, orig_cell_px=gw / 12.0)
                rev_id, rev_name, rev_val = None, None, None
                conf = 0.92

                inner_gray = box_gray[7:-7, 7:-7]
                inner_std = float(inner_gray.std()) if inner_gray.size > 0 else 0.0

                if cat_score >= 0.67:
                    # 明确匹配到 6 大品类剪影图标（_match_category_icon 内部已校验中心 34x34 区域对比度，不再用大框整体 std 稀释 3x3/4x3 大灰格！）
                    category_id = cat_id
                    category_name = self.cat_id_to_name.get(cat_id)
                    conf = round(min(0.99, cat_score), 3)
                elif inner_std > 15.0 and rarity_code is not None:
                    # 内部彩色纹理丰富且非单色品类剪影 -> 匹配已现身藏品原画（1x1 彩色原画贴边时偶发影响实虚线框检测，若高置信命中原画则必为真实 1x1 实格！）
                    cand_shape = shape_id if shape_id is not None else (11 if (max_h == 1 and max_w == 1) else None)
                    matched_item, item_score = (None, -1.0)
                    if cand_shape is not None:
                        orig_patch = work_grid_bgr[
                            int(round(r * gh / 10.0)) : int(round((r + max_h) * gh / 10.0)),
                            int(round(c * gw / 12.0)) : int(round((c + max_w) * gw / 12.0)),
                        ]
                        matched_item, item_score = self._match_revealed_collectible(orig_patch, cand_shape, rarity_code)
                    min_accept = 0.28 if shape_id is not None else 0.42
                    if matched_item is not None and item_score >= min_accept:
                        if shape_id is None:
                            shape_known = True
                            shape_id = 11
                        rev_id = matched_item["item_id"]
                        rev_name = matched_item["name_cn"]
                        rev_val = matched_item["value"]
                        category_id = matched_item["category_id"]
                        category_name = matched_item["category_name"]
                        conf = round(min(0.99, item_score), 3)
                    else:
                        category_id = None
                        category_name = None
                else:
                    category_id = None
                    category_name = None

                items.append(
                    RecognizedGridItem(
                        slot_index=slot_idx,
                        row=r,
                        col=c,
                        rows_h=max_h,
                        cols_w=max_w,
                        shape_known=shape_known,
                        shape_id=shape_id,
                        rarity_code=rarity_code,
                        category_id=category_id,
                        category_name=category_name,
                        revealed_item_id=rev_id,
                        revealed_item_name=rev_name,
                        revealed_item_value=rev_val,
                        confidence=conf,
                    )
                )
                slot_idx += 1

        return items

    @staticmethod
    def _is_solid_1x1_border(box_gray_40: np.ndarray) -> bool:
        """在 40x40 单格灰度图上判断四边是连续实线(True)还是虚线占位符(False)"""
        top = box_gray_40[2:6, 6:34].max(axis=0).astype(np.float32)
        bot = box_gray_40[34:38, 6:34].max(axis=0).astype(np.float32)
        left = box_gray_40[6:34, 2:6].max(axis=1).astype(np.float32)
        right = box_gray_40[6:34, 34:38].max(axis=1).astype(np.float32)
        edges = np.concatenate([top, bot, left, right])
        mx = float(edges.max())
        mn = float(edges.min())
        mean = float(edges.mean())
        if mx < 40.0 or mean < 25.0:
            return False
        rel_std = float(edges.std()) / mean
        # 实线边框四边平坦 (rel_std ~ 0.03-0.08, mn/mx > 0.72)；虚线边框有周期性缺口 (rel_std > 0.13, mn/mx <= 0.62)
        return (rel_std < 0.105) and (mn / mx > 0.66)

    @staticmethod
    def _classify_hsv_pixels(hsv_pixels: np.ndarray) -> Optional[str]:
        """根据 HSV 像素集合判定品质: None(未知灰), C(绿), B(蓝), A(紫), S(金), Z(红)"""
        valid = hsv_pixels[hsv_pixels[:, 2] > 45]
        if len(valid) == 0:
            return None
        med_s = float(np.median(valid[:, 1]))
        if med_s < 42.0:
            return None  # 灰色品质未知框
        colored = valid[valid[:, 1] >= 40]
        if len(colored) == 0:
            return None
        # 处理红色色相环绕 (0..10 与 168..180)
        h = colored[:, 0].astype(np.float32)
        red_ratio = float(np.mean((h <= 11) | (h >= 166)))
        if red_ratio >= 0.45:
            return "Z"
        med_h = float(np.median(h))
        if 14.0 <= med_h <= 34.0:
            return "S"
        if 35.0 < med_h <= 86.0:
            return "C"
        if 86.0 < med_h <= 122.0:
            return "B"
        if 122.0 < med_h < 166.0:
            return "A"
        return "Z"

    def _classify_cell_edge_rarity(self, cell_hsv_40: np.ndarray) -> Optional[str]:
        ring_mask = np.zeros((40, 40), dtype=bool)
        ring_mask[2:8, 2:38] = True
        ring_mask[32:38, 2:38] = True
        ring_mask[2:38, 2:8] = True
        ring_mask[2:38, 32:38] = True
        return self._classify_hsv_pixels(cell_hsv_40[ring_mask])

    def _classify_box_rarity(self, box_hsv: np.ndarray) -> Optional[str]:
        bh, bw = box_hsv.shape[:2]
        ring_mask = np.zeros((bh, bw), dtype=bool)
        ring_mask[2:9, 2 : bw - 2] = True
        ring_mask[bh - 9 : bh - 2, 2 : bw - 2] = True
        ring_mask[2 : bh - 2, 2:9] = True
        ring_mask[2 : bh - 2, bw - 9 : bw - 2] = True
        return self._classify_hsv_pixels(box_hsv[ring_mask])

    def _match_category_icon(self, box_gray_40x: np.ndarray, orig_cell_px: float) -> Tuple[Optional[int], float]:
        """在归一化盒子中心 34x34 区域匹配 6 大品类剪影图标"""
        bh, bw = box_gray_40x.shape[:2]
        cx, cy = bw // 2, bh // 2
        half = 17
        roi = box_gray_40x[max(0, cy - half) : min(bh, cy + half), max(0, cx - half) : min(bw, cx + half)].astype(np.float32)
        if roi.shape[0] < 20 or roi.shape[1] < 20 or float(roi.std()) < 8.0:
            return None, 0.0

        best_cid, best_score = None, -1.0
        # 在 40px/格 的尺度下，品类图标高度约 21~27px
        for cid, tmpl in self.cat_templates.items():
            th, tw = tmpl.shape[:2]
            for target_sz in (20, 22, 24, 26, 28):
                scale = target_sz / float(max(th, tw))
                nw = max(6, int(round(tw * scale)))
                nh = max(6, int(round(th * scale)))
                if nh <= roi.shape[0] and nw <= roi.shape[1]:
                    rs = cv2.resize(tmpl, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
                    res = cv2.matchTemplate(roi, rs, cv2.TM_CCOEFF_NORMED)
                    sc = float(res.max())
                    if sc > best_score:
                        best_score = sc
                        best_cid = cid
        return best_cid, best_score

    def _match_revealed_collectible(
        self, orig_box_bgr: np.ndarray, shape_id: int, rarity_code: str
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        """
        对完整现身的格子，在同 (shape_id, rarity_code) 候选池中匹配原画：
        - 使用紧致 alpha 前景掩码 + 中心限定滑动窗口 TM_CCOEFF_NORMED，彻底免疫红/金渐变流光扫光背景与上下呼吸漂移；
        - 支持小角度预旋转缓存 (0, -15, +15, -30, +30)，精准锁定带悬浮微转动画的高阶动态藏品（如 S 级机密资料）。
        """
        cands = self.items_by_sr.get((shape_id, rarity_code), [])
        if not cands:
            return None, 0.0
        bh, bw = orig_box_bgr.shape[:2]
        pad_y = max(1, int(round(bh * 0.05)))
        pad_x = max(1, int(round(bw * 0.05)))
        patch = orig_box_bgr[pad_y : bh - pad_y, pad_x : bw - pad_x]
        ph, pw = patch.shape[:2]
        if ph < 8 or pw < 8:
            return None, 0.0

        # 缩放到统一比较尺寸兼顾速度与清晰度
        scale_cmp = min(1.0, 80.0 / max(ph, pw))
        if scale_cmp < 1.0:
            patch = cv2.resize(
                patch,
                (max(8, int(round(pw * scale_cmp))), max(8, int(round(ph * scale_cmp)))),
                interpolation=cv2.INTER_AREA,
            )
            ph, pw = patch.shape[:2]

        # 仅在 S/Z 高阶或候选较少时启用小角度旋转搜索，普通低阶藏品快速 0° 滑窗即可
        angles = (0, -15, 15, -30, 30) if (rarity_code in ("S", "Z") and len(cands) <= 14) else (0,)
        fill_ratios = (0.58, 0.70, 0.82) if len(angles) > 1 else (0.64, 0.76, 0.88)
        my_r = max(2, int(round(ph * 0.18)))
        mx_r = max(2, int(round(pw * 0.16)))

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for it in cands:
            best_it_score = -1.0
            for ang in angles:
                ic_r = self._get_item_rgba_rot(it["icon_path"], ang)
                if ic_r is None:
                    continue
                ih, iw = ic_r.shape[:2]
                for fr in fill_ratios:
                    sc_f = min(pw * fr / iw, ph * fr / ih)
                    nw = min(pw - 1, max(6, int(round(iw * sc_f))))
                    nh = min(ph - 1, max(6, int(round(ih * sc_f))))
                    if nw < 6 or nh < 6 or nw >= pw or nh >= ph:
                        continue
                    ric = cv2.resize(ic_r, (nw, nh), interpolation=cv2.INTER_AREA)
                    tpl = ric[:, :, :3]
                    msk = (ric[:, :, 3] > 128).astype(np.uint8) * 255
                    if int(msk.sum()) < 255 * 14:
                        continue
                    res = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED, mask=msk)
                    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                    rh, rw = res.shape
                    cy_c, cx_c = rh // 2, rw // 2
                    sub = res[
                        max(0, cy_c - my_r) : min(rh, cy_c + my_r + 1),
                        max(0, cx_c - mx_r) : min(rw, cx_c + mx_r + 1),
                    ]
                    if sub.size == 0:
                        continue
                    corr = float(sub.max())
                    if corr > best_it_score:
                        best_it_score = corr
            if best_it_score > -0.5:
                scored.append((best_it_score, it))

        if not scored:
            return None, 0.0
        scored.sort(key=lambda x: -x[0])
        best_score, best_item = scored[0]
        # 若最佳分偏低 (<0.34) 且与第二名几乎粘连 (差 <0.025)，说明可能只是未知噪点纹理而非真现身原画
        if len(scored) >= 2 and best_score < 0.34 and (best_score - scored[1][0]) < 0.025:
            return None, best_score
        return best_item, best_score

    # ------------------------------------------------------------------
    # RapidOCR 画面数值与 39 条中文统计线索解析
    # ------------------------------------------------------------------
    def _build_preview_clue_index(self) -> List[Tuple[str, Dict[str, Any]]]:
        """构建全部 121 条线索卡片预览文案索引，供线索购买/线索拍卖三选一识别"""
        idx: List[Tuple[str, Dict[str, Any]]] = []
        for cl in self.data["clues"]:
            norm_p = self._norm_clue_desc(cl["preview_desc_cn"])
            if norm_p:
                idx.append((norm_p, cl))
        idx.sort(key=lambda x: -len(x[0]))
        return idx

    @staticmethod
    def _norm_clue_desc(s: str) -> str:
        s = s.replace("？", "?").replace("类藏品", "藏品")
        return re.sub(r"[\s，,。、·:：\"'“”]", "", s)

    @staticmethod
    def is_valid_final_bid_amount(val: Optional[int], stage_id: Optional[int] = None, allow_zero: bool = False) -> bool:
        """
        校验终局拍卖裸出价是否落在官方场次合法价梯与物理上限内，
        拦截 OCR 粘字幻觉（如 2,600,000 前粘 9 读成 92,600,000，或 1,250,000 尾粘 3 读成 12,500,003）。
        官方规则（stages.json + 实盘验证）：
        - S1 大众场：起拍/步长 20,000，大步 100,000 → 必为 10,000 整倍数，上限 3,000,000
        - S2 新贵场：起拍 200,000/250,000，步长 250,000，大步 1,000,000 → 必为 50,000 整倍数，上限 15,000,000
        - S3 富豪场：首口 600,000/1,000,000，步长 500,000，大步 2,000,000 → val % 500,000 in (0, 100,000)，上限 25,000,000
        """
        if val is None:
            return False
        v = int(val)
        if v == 0:
            return bool(allow_zero)
        if v < 0:
            return False
        if stage_id == 1:
            return (20_000 <= v <= 3_000_000) and (v % 10_000 == 0)
        if stage_id == 2:
            return (200_000 <= v <= 15_000_000) and (v % 50_000 == 0)
        if stage_id == 3:
            return (500_000 <= v <= 25_000_000) and ((v % 500_000) in (0, 100_000))
        return (20_000 <= v <= 25_000_000) and (v % 10_000 == 0)

    def _parse_right_candidate_cards(
        self,
        bgr: np.ndarray,
        txts: Any,
        boxes: Any,
        stage_id: Optional[int],
        phase: str,
        round_purchased_done: bool,
        my_phase_ready: bool = False,
    ) -> List[CandidateClueOption]:
        """识别右侧上/中/下 3 张候选线索卡（支持「线索购买」与「线索拍卖」）"""
        h, w = bgr.shape[:2]
        slot_bands = [
            (1, "上卡 #1", 0.215, 0.425, 0.384),
            (2, "中卡 #2", 0.425, 0.622, 0.585),
            (3, "下卡 #3", 0.622, 0.825, 0.786),
        ]
        stage_key = f"stage_{stage_id or 1}"
        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        found: List[CandidateClueOption] = []

        for slot_pos, slot_lbl, y0, y1, btn_cy in slot_bands:
            desc_parts: List[Tuple[float, float, str]] = []
            price_candidates: List[Tuple[float, int]] = []
            unavailable_flag = round_purchased_done or (my_phase_ready and phase == "clue_buy")

            for i, t in enumerate(txts):
                if i >= len(boxes):
                    continue
                bx = np.array(boxes[i])
                cx = float(bx[:, 0].mean()) / max(1.0, float(w))
                cy = float(bx[:, 1].mean()) / max(1.0, float(h))
                if cx < 0.66 or not (y0 <= cy <= y1):
                    continue
                ts = t.strip()
                if any(k in ts for k in ("已达上限", "已购买", "已售", "流拍", "GIVEN")):
                    unavailable_flag = True
                    continue
                if ts in ("竞价", "竟价", "购买", "选购", "1P", "2P", "3P", "4P") or ts.upper() in ("A", "B", "X", "Y", "BUY", "BU", "BID"):
                    continue
                if re.match(r"^[\d,，]+$", ts):
                    val = self._parse_int_token(ts)
                    if val is not None and val >= 200:
                        price_candidates.append((cy, val))
                    continue
                # 排除按钮行右侧杂字，只收集卡片文案区文本
                if cy > btn_cy - 0.025 and cx > 0.80 and len(ts) <= 2:
                    continue
                desc_parts.append((cy, cx, ts))

            if not desc_parts:
                continue
            # 按视觉行聚类（同行 |Δcy| <= 0.014 严格按 cx 从左到右排序！），杜绝同行左右两截因 1px 误差排反导致整卡失踪
            desc_parts.sort(key=lambda x: x[0])
            visual_rows: List[List[Tuple[float, float, str]]] = []
            for item in desc_parts:
                if visual_rows and abs(item[0] - visual_rows[-1][0][0]) <= 0.014:
                    visual_rows[-1].append(item)
                else:
                    visual_rows.append([item])
            ordered_texts: List[str] = []
            for vrow in visual_rows:
                vrow.sort(key=lambda x: x[1])
                ordered_texts.extend(p[2] for p in vrow)
            joined_desc = "".join(ordered_texts)
            norm_j = self._norm_clue_desc(joined_desc)

            matched_cl = None
            for norm_p, cl in self._preview_clue_index:
                # 兼容长句折行到第3行末尾单个「为?」偶发漏框（全服 121 条线索去尾后 0 碰撞）
                core_p = norm_p.rstrip("?").rstrip("为")
                if core_p and core_p in norm_j:
                    matched_cl = cl
                    break

            if matched_cl is None:
                continue

            if price_candidates:
                price_candidates.sort(key=lambda x: x[0])
                btn_price = price_candidates[-1][1]
            else:
                shop_defaults = {1: 1000, 2: 3000, 3: 6000}
                btn_price = (
                    shop_defaults.get(stage_id or 1, 1000)
                    if phase == "clue_buy"
                    else matched_cl["prices_by_stage"].get(stage_key, 1000)
                )

            # 检测卡片右下角 [购买 / 竞价] 按钮是否已变灰禁用
            # 1) 严格收窄按钮内部采样框 [0.822..0.928, btn_cy±0.017]，避开外围亮黄选中边框擦边
            # 2) 兼容 4K 截屏与手柄亮黄按钮呼吸脉冲暗相（V >= 105）
            # 3) 实测真灰化禁用按钮 p98=84..99；4K 拍卖暗相可点白字 p98=113..254 -> 阈值 106.0 精准分隔
            bx0, bx1 = int(w * 0.822), int(w * 0.928)
            by0, by1 = int(h * (btn_cy - 0.017)), int(h * (btn_cy + 0.017))
            btn_patch = gray_full[max(0, by0) : min(h, by1), max(0, bx0) : min(w, bx1)]
            btn_hsv = hsv_full[max(0, by0) : min(h, by1), max(0, bx0) : min(w, bx1)]
            btn_yellow = 0.0
            if btn_hsv.size > 0:
                ym = (
                    (btn_hsv[:, :, 0] >= 18)
                    & (btn_hsv[:, :, 0] <= 42)
                    & (btn_hsv[:, :, 1] >= 145)
                    & (btn_hsv[:, :, 2] >= 105)
                )
                btn_yellow = float(ym.mean())
            if btn_patch.size > 0 and float(np.percentile(btn_patch, 98.0)) < 106.0 and btn_yellow < 0.15:
                unavailable_flag = True

            # 在线索拍卖阶段，检测该卡报价行左侧是否存在我方红色 1P 徽章（兼容单行/双行描述高度）
            my_lead = False
            if phase == "clue_auction":
                px0, px1 = int(w * 0.695), int(w * 0.742)
                py0, py1 = int(h * (y0 + 0.065)), int(h * (y1 - 0.035))
                badge_hsv = hsv_full[max(0, py0) : min(h, py1), max(0, px0) : min(w, px1)]
                if badge_hsv.size > 0:
                    red_mask = (
                        ((badge_hsv[:, :, 0] <= 10) | (badge_hsv[:, :, 0] >= 168))
                        & (badge_hsv[:, :, 1] > 125)
                        & (badge_hsv[:, :, 2] > 115)
                    )
                    if float(red_mask.mean()) > 0.025:
                        my_lead = True

            # 同步利用拍卖卡起拍价/加价阶梯辅助反推场次（如新贵场 1,800 / 2,600）
            found.append(
                CandidateClueOption(
                    slot_pos=slot_pos,
                    slot_label=slot_lbl,
                    clue_id=matched_cl["clue_id"],
                    star=matched_cl["star"],
                    name_cn=matched_cl["name_cn"],
                    preview_desc_cn=matched_cl["preview_desc_cn"],
                    button_price=btn_price,
                    available=(not unavailable_flag),
                    my_leading=my_lead,
                )
            )
        return found

    def _compile_stat_clue_regexes(self) -> List[Tuple[re.Pattern, Dict[str, Any]]]:
        """直接根据正式服 clues 表中的 39 条数值线索模板自动编译正则匹配器"""
        patterns: List[Tuple[re.Pattern, Dict[str, Any]]] = []
        for cl in self.data["clues"]:
            rp = cl.get("rule_parsed") or {}
            kind = rp.get("kind", "")
            if not kind.startswith("stat_"):
                continue
            tmpl = cl["desc_template_cn"].rstrip("。")
            escaped = re.escape(tmpl)
            escaped = escaped.replace("类藏品", "类?藏品").replace("总数量", "总?数量").replace("，", "[,，]?")
            if rp.get("metric") == "max_rarity":
                regex_str = escaped.replace(r"\{0\}", r"\s*([CBASZ])\s*")
            else:
                # 支持带小数点的均价(如 29,833.33)，强制首尾为数字，彻底杜绝跨行折行在尾随逗号处截断误匹配
                regex_str = escaped.replace(r"\{0\}", r"\s*(\d(?:[\d,，]*\d)?(?:\.\d+)?)(?![,，\d])\s*")
            patterns.append((re.compile(regex_str, re.IGNORECASE), cl))
        return patterns

    @staticmethod
    def is_valid_stat_clue_value(metric: str, raw_val: str, val: Any) -> bool:
        """校验解析出的统计线索数值是否符合游戏物理边界与千分位格式，拦截 OCR 截断残值"""
        if metric == "max_rarity":
            return isinstance(val, str) and val in ("C", "B", "A", "S", "Z")
        if not isinstance(val, (int, float)):
            return False
        # 含逗号时校验标准千分位分组（防相邻两行数字误拼如 320,0001,000）
        norm_comma = raw_val.replace("，", ",")
        if "," in norm_comma:
            int_part = norm_comma.split(".", 1)[0]
            segs = int_part.split(",")
            if not (1 <= len(segs[0]) <= 3) or any(len(s) != 3 for s in segs[1:]):
                return False
        if val < 0:
            return False
        # 全服 355 件藏品最低单件价值为 300，最低每格均价为 33.33；(0, 300) 的价值类均为截断脏值
        if metric in ("sum_value", "mean_item_value"):
            if 0 < val < 300:
                return False
        elif metric == "mean_cell_value":
            if 0 < val < 30:
                return False
        elif metric in ("sum_cells", "count_items"):
            if val > 120:
                return False
        return True

    @staticmethod
    def is_truncated_number_prefix(short_val: Any, long_val: Any) -> bool:
        """判断 short_val 是否是 long_val 的 OCR 截断数字前缀（如 34 vs 34671.43、1250 vs 1250000）"""
        if not isinstance(short_val, (int, float)) or not isinstance(long_val, (int, float)):
            return False
        if short_val <= 0 or long_val <= short_val:
            return False
        s_short = str(int(short_val)) if float(short_val).is_integer() else f"{short_val:.2f}".rstrip("0").rstrip(".")
        s_long = str(int(long_val)) if float(long_val).is_integer() else f"{long_val:.2f}".rstrip("0").rstrip(".")
        return len(s_long) > len(s_short) and s_long.startswith(s_short)

    @staticmethod
    def _clue_completeness_score(sc: ParsedStatClue) -> Tuple[int, int, int]:
        """评估同一 clue_id 两个解析候选的完整度（优先更大/更长/带小数的完整数值）"""
        v = sc.target_value
        if isinstance(v, (int, float)):
            is_float = 1 if (isinstance(v, float) and not float(v).is_integer()) else 0
            digits = len(str(int(abs(v))))
            has_punct = 1 if ("，" in sc.raw_text or "," in sc.raw_text or "。" in sc.raw_text) else 0
            return (digits, is_float, has_punct)
        return (len(str(v)), 0, 1 if "。" in sc.raw_text else 0)

    _CLUE_NOISE_EXACT = frozenset({
        "CLUE", "BUY", "BID", "GIVEN", "A", "B", "X", "Y", "LT", "RT", "LB", "RB",
        "购买", "竞价", "竟价", "已达上限", "获得重要线索", "已有线索", "继续", "线索", "图鉴", "记录", "表格",
    })

    @classmethod
    def _is_clue_ui_noise_line(cls, text: str) -> bool:
        s = text.strip().replace(" ", "")
        if not s:
            return True
        if s.upper() in cls._CLUE_NOISE_EXACT or s in cls._CLUE_NOISE_EXACT:
            return True
        if s.startswith("本轮已购") or s.startswith("本局投入") or s.upper().startswith("UID"):
            return True
        return False

    def parse_clue_texts(self, texts: List[str]) -> List[ParsedStatClue]:
        """从 OCR 文本行或用户粘贴/录入文本中解析结构化数值统计线索（剥离按钮/水印杂框 + 支持最多 3 行折行拼接）"""
        best_by_id: Dict[int, ParsedStatClue] = {}
        order_ids: List[int] = []
        joined_candidates: List[str] = []

        # 先剥离 CLUE/BUY/BID/已达上限 等 UI 杂框，避免夹在折行两行中间打断拼接
        clean_seq = [t.strip() for t in texts if t and t.strip() and not self._is_clue_ui_noise_line(t)]

        # 安全拼接相邻 3 行折行与相邻 2 行折行（禁止纯数字/金额行打头拼接、禁止两独立数字行无缝粘连）
        for i in range(len(clean_seq) - 2):
            a, b, c = clean_seq[i], clean_seq[i + 1], clean_seq[i + 2]
            if a.endswith("。") or b.endswith("。"):
                continue
            if not re.search(r"[\u4e00-\u9fff]", a):
                continue
            if (a[-1].isdigit() and b[0].isdigit()) or (b[-1].isdigit() and c[0].isdigit()):
                continue
            joined_candidates.append(a + b + c)

        for i in range(len(clean_seq) - 1):
            a = clean_seq[i]
            b = clean_seq[i + 1]
            if a.endswith("。"):
                continue
            # 若上一行不含汉字（如右上角「本局投入 7,800」），绝不是被折断的中文线索前半句
            if not re.search(r"[\u4e00-\u9fff]", a):
                continue
            if a[-1].isdigit() and b[0].isdigit():
                continue
            joined_candidates.append(a + b)
        joined_candidates.extend(clean_seq)

        for line in joined_candidates:
            clean = line.strip().replace(" ", "")
            if not clean:
                continue
            # 严防自截屏污染：排除任何包含 UI 说明词/示例词的文本行
            if any(bad_kw in clean for bad_kw in ("示例", "RapidOCR", "自动抓取", "支持手动", "输入原文", "统计数字线索栏")):
                continue
            for regex, cl in self._clue_regexes:
                m = regex.search(clean)
                if not m:
                    continue
                raw_val = m.group(1)
                rp = cl["rule_parsed"]
                if rp["metric"] == "max_rarity":
                    val: Any = raw_val.upper()
                else:
                    norm_num = raw_val.replace("，", ",").replace(",", "")
                    if not re.match(r"^\d+(?:\.\d+)?$", norm_num):
                        continue
                    fval = float(norm_num)
                    val = int(round(fval)) if abs(fval - round(fval)) < 1e-4 else round(fval, 2)
                if not self.is_valid_stat_clue_value(rp["metric"], raw_val, val):
                    continue
                matched_text = m.group(0).strip()
                if not matched_text.endswith("。"):
                    matched_text += "。"
                cand = ParsedStatClue(
                    clue_id=cl["clue_id"],
                    name_cn=cl["name_cn"],
                    metric=rp["metric"],
                    filter_type=rp["filter"],
                    target_value=val,
                    rarity_code=rp.get("rarity_code"),
                    category_id=rp.get("category_id"),
                    exact_cells=rp.get("cells"),
                    is_single_sample=(rp["kind"] == "stat_single_sample"),
                    raw_text=matched_text,
                )
                cid = cl["clue_id"]
                if cid not in best_by_id:
                    best_by_id[cid] = cand
                    order_ids.append(cid)
                else:
                    prev = best_by_id[cid]
                    if self.is_truncated_number_prefix(prev.target_value, cand.target_value) or (
                        not self.is_truncated_number_prefix(cand.target_value, prev.target_value)
                        and self._clue_completeness_score(cand) > self._clue_completeness_score(prev)
                    ):
                        best_by_id[cid] = cand
        return [best_by_id[cid] for cid in order_ids]

    _CAT_NAME_TO_ID: Dict[str, int] = {
        "战术装备": 1,
        "工业物资": 2,
        "珠宝饰品": 3,
        "音像文件": 4,
        "收藏纪念": 5,
        "日用服饰": 6,
        "服饰日用": 6,
    }

    def parse_exhausted_constraints(
        self,
        texts: List[str],
        allow_all_reveal_phrases: bool = False,
    ) -> Tuple[List[int], List[str], bool, bool]:
        """
        从已获取的线索原文中解析「全品类/全品质/全轮廓/全物品可见」硬约束：
        - 过去时「已揭示{品类}品类下全部藏品...」（叶瞬光/妮可/品类探光/品类开箱）在任何画面都可安全提取；
        - 通用揭示句式（「显示珠宝饰品类藏品的轮廓」「显示所有S级藏品的轮廓」「显示所有藏品的轮廓/品质」）
          仅在「已有线索→记录」抽屉中开启 (allow_all_reveal_phrases=True)，严防未购买候选卡预览文本误触发；
        - 严格区分 all_shapes_revealed（全库透视：轮廓全知）与 all_rarities_revealed（明镜之眼/蕾米埃尔：全物品可见但虚线占格未知）。
        """
        cats: set = set()
        rars: set = set()
        all_shapes = False
        all_rarities = False

        clean_seq = [t.strip().replace(" ", "") for t in texts if t and t.strip() and not self._is_clue_ui_noise_line(t)]
        cand_lines: List[str] = list(clean_seq)
        for i in range(len(clean_seq) - 1):
            a, b = clean_seq[i], clean_seq[i + 1]
            if not a.endswith("。") and re.search(r"[\u4e00-\u9fff]", a):
                cand_lines.append(a + b)

        for ln in cand_lines:
            if not ln or any(bad in ln for bad in ("示例", "RapidOCR", "自动抓取")):
                continue
            # 1) 过去时全品类揭示（叶瞬光/妮可/品类探光一类·两类/品类开箱）
            m_done = re.search(r"已揭示(.{2,20}?)品类下全部藏品", ln)
            if m_done:
                seg = m_done.group(1)
                for cname, cid in self._CAT_NAME_TO_ID.items():
                    if cname in seg:
                        cats.add(cid)

            if not allow_all_reveal_phrases:
                continue

            # 2) 「专类鉴影」/ 南宫羽 / 艾莲全品类揭示（排除含「随机」「1/3」等局部揭示句）
            if ("随机" not in ln) and ("1/3" not in ln) and ("三分之一" not in ln):
                m_cat = re.search(r"显示(.{2,10}?)类?藏品的(?:轮廓|品质)", ln)
                if m_cat:
                    seg = m_cat.group(1)
                    for cname, cid in self._CAT_NAME_TO_ID.items():
                        if cname in seg:
                            cats.add(cid)
                # 3) 全品质揭示（星见雅被动 / 红金紫蓝绿鉴影）
                m_rar = re.search(r"显示(?:所有|全部)([CBASZ])级藏品的(?:轮廓|品质)", ln, re.IGNORECASE)
                if m_rar:
                    rars.add(m_rar.group(1).upper())
                # 4) 严格区分：全库透视(轮廓) vs 明镜之眼/蕾米埃尔(品质)
                if re.search(r"显示(?:所有|全部)藏品的轮廓", ln):
                    all_shapes = True
                if re.search(r"显示(?:所有|全部)藏品的品质", ln):
                    all_rarities = True

        return sorted(cats), sorted(rars), all_shapes, all_rarities

    def _detect_clue_history_drawer(
        self,
        res: ScreenScanResult,
        bgr: np.ndarray,
        txts: List[str],
        boxes: List[Any],
        w: int,
        h: int,
        top_pill_joined: str,
        all_joined: str,
    ) -> bool:
        """
        检测右侧滑出的「已有线索」汇总抽屉（顶栏右半屏同时出现「记录」+「表格」胶囊）。
        命中后直接设为 phase='clue_history'，抽取记录页全部统计线索与全品类/全品质揭示约束，
        并短路后续终局/网格流程，彻底避免遮挡右侧报价榜导致误判！
        """
        rec_box = None
        tab_box = None
        for i, t in enumerate(txts):
            if i >= len(boxes):
                continue
            s = t.strip().replace(" ", "")
            if s not in ("记录", "表格"):
                continue
            bx = np.array(boxes[i])
            cx = float(bx[:, 0].mean()) / max(1.0, float(w))
            cy = float(bx[:, 1].mean()) / max(1.0, float(h))
            if 0.50 <= cx <= 0.88 and 0.01 <= cy <= 0.14:
                if s == "记录" and rec_box is None:
                    rec_box = (cx, cy)
                elif s == "表格" and tab_box is None:
                    tab_box = (cx, cy)
        if rec_box is None or tab_box is None:
            return False

        res.phase = "clue_history"

        # 通过两胶囊区域的荧光黄绿底色占比判定当前激活页签 ('record' | 'table')
        def _lime_ratio(cx_n: float, cy_n: float) -> float:
            x0 = max(0, int((cx_n - 0.045) * w))
            x1 = min(w, int((cx_n + 0.045) * w))
            y0 = max(0, int((cy_n - 0.028) * h))
            y1 = min(h, int((cy_n + 0.028) * h))
            patch = bgr[y0:y1, x0:x1]
            if patch.size == 0:
                return 0.0
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            m = (hsv[:, :, 0] >= 22) & (hsv[:, :, 0] <= 55) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 140)
            return float(m.mean())

        r_rec = _lime_ratio(*rec_box)
        r_tab = _lime_ratio(*tab_box)
        if r_tab > r_rec + 0.05 and r_tab >= 0.12:
            res.clue_history_tab = "table"
        else:
            res.clue_history_tab = "record"

        # 记录抽屉底层所处的游戏阶段
        if any(k in top_pill_joined for k in ("最终拍卖", "出价阶段")) or "最终拍卖" in all_joined:
            res.clue_history_under_phase = "final_auction"
        elif "线索拍卖" in top_pill_joined or "线索拍卖" in all_joined:
            res.clue_history_under_phase = "clue_auction"
        elif "公共线索" in top_pill_joined or "公共线索" in all_joined:
            res.clue_history_under_phase = "clue_public"
        elif "线索购买" in top_pill_joined or "线索购买" in all_joined:
            res.clue_history_under_phase = "clue_buy"

        # 仅在「记录」页提取右半屏完整单行线索列表
        if res.clue_history_tab == "record":
            drawer_items: List[Tuple[float, str]] = []
            for i, t in enumerate(txts):
                if i >= len(boxes):
                    continue
                bx = np.array(boxes[i])
                cx = float(bx[:, 0].mean()) / max(1.0, float(w))
                cy = float(bx[:, 1].mean()) / max(1.0, float(h))
                if cx >= 0.52 and 0.13 <= cy <= 0.94:
                    if not t.strip().upper().startswith("UID"):
                        drawer_items.append((cy, t.strip()))
            drawer_items.sort(key=lambda x: x[0])
            drawer_lines = [t for _, t in drawer_items]
            res.stat_clues = self.parse_clue_texts(drawer_lines)
            ex_cats, ex_rars, all_sh, all_ra = self.parse_exhausted_constraints(
                drawer_lines, allow_all_reveal_phrases=True
            )
            res.exhausted_categories = ex_cats
            res.exhausted_rarities = ex_rars
            res.all_shapes_revealed_clue = all_sh
            res.all_rarities_revealed_clue = all_ra
            res.clue_history_row_count = sum(
                1 for ln in drawer_lines if len(re.findall(r"[\u4e00-\u9fff]", ln)) >= 4
            )
        return True

    @staticmethod
    def _parse_int_token(s: str) -> Optional[int]:
        m = re.search(r"([+-]?\d[\d,]{2,}|\d+)", s.replace("，", ","))
        if not m:
            return None
        raw = m.group(1).replace(",", "")
        try:
            return int(raw)
        except ValueError:
            return None

    @staticmethod
    def _parse_signed_int_token(s: str) -> Optional[int]:
        """解析允许任意位数及前导正负号的数字（如 '-58,200' / '+82,600' / '0' / '-50'）"""
        cleaned = s.replace("，", ",").replace("−", "-").replace("—", "-").replace("＋", "+")
        m = re.search(r"([+-]?\s*\d[\d,]*)", cleaned)
        if not m:
            return None
        raw = re.sub(r"[\s,]", "", m.group(1))
        try:
            return int(raw)
        except ValueError:
            return None

    def analyze_full_frame(
        self,
        bgr: np.ndarray,
        explicit_grid_bbox: Optional[Tuple[int, int, int, int]] = None,
        run_ocr: bool = True,
    ) -> ScreenScanResult:
        """完整分析一帧游戏画面（自动剥离窗口标题栏 + 网格视觉识别 + 右侧候选卡/报价/统计线索 OCR）"""
        res = ScreenScanResult()
        if explicit_grid_bbox is None:
            bgr, cut_top = self.strip_window_titlebar(bgr)
        else:
            cut_top = 0

        gx0, gy0, gx1, gy1 = self.locate_12x10_grid(bgr, explicit_grid_bbox=explicit_grid_bbox)
        res.grid_bbox_in_image = (gx0, gy0 + cut_top, gx1, gy1 + cut_top)

        if not run_ocr:
            res.grid_items = self.parse_grid_image(bgr[gy0:gy1, gx0:gx1])
            return res

        ocr = self.get_ocr()
        ocr_out = ocr(bgr)
        txts = ocr_out.txts if (ocr_out is not None and ocr_out.txts is not None) else ()
        scores = ocr_out.scores if (ocr_out is not None and ocr_out.scores is not None) else ()
        boxes = ocr_out.boxes if (ocr_out is not None and ocr_out.boxes is not None) else ()

        h, w = bgr.shape[:2]

        # 先剔除任何残留在本图中的本 HUD 自身浮窗文本框（兼容用户直接导入带 HUD 浮窗的历史截图！）
        hud_self_kws = (
            "决策HUD", "拍卖大亨", "拍卖大享", "展开大面板", "开始新局", "结束本局",
            "对局记录中", "防挡盲盒", "防挡言盒", "自动每", "稳赚买价", "超这价别跟",
            "生死红线", "别人买贵", "不跟白拿", "不跟白掌", "已自动计入", "已读入",
            "这箱大概值", "终局出价线", "闭眼买稳赚", "立刻停手别跟", "尚未进入最终",
            "立即识别", "自动连刷", "虚拟手柄", "手柄挂机",
        )
        # 注意：游戏大厅左上角标题本身也写着 "拍卖大亨"，排除游戏左半区 (cx < 0.45) 的 "拍卖大亨" 误剔除
        hud_xs: List[float] = []
        hud_ys: List[float] = []
        for i, t in enumerate(txts):
            if i >= len(boxes):
                continue
            bx = np.array(boxes[i])
            cx = float(bx[:, 0].mean()) / max(1.0, float(w))
            cy = float(bx[:, 1].mean()) / max(1.0, float(h))
            matched_kw = [kw for kw in hud_self_kws if kw in t]
            if not matched_kw:
                continue
            if set(matched_kw).issubset({"拍卖大亨", "拍卖大享"}) and cx < 0.45 and cy < 0.12:
                continue
            hud_xs.extend([float(bx[:, 0].min()) / max(1.0, float(w)), float(bx[:, 0].max()) / max(1.0, float(w))])
            hud_ys.extend([float(bx[:, 1].min()) / max(1.0, float(h)), float(bx[:, 1].max()) / max(1.0, float(h))])
        hud_env = (
            (max(0.0, min(hud_xs) - 0.015), min(1.0, max(hud_xs) + 0.025), max(0.0, min(hud_ys) - 0.015), min(1.0, max(hud_ys) + 0.02))
            if len(hud_xs) >= 4
            else None
        )

        clean_txts: List[str] = []
        clean_boxes: List[Any] = []
        raw_lines: List[str] = []
        top_pill_texts: List[str] = []
        for i, t in enumerate(txts):
            sc = float(scores[i]) if i < len(scores) else 0.0
            if i < len(boxes):
                bx = np.array(boxes[i])
                cx = float(bx[:, 0].mean()) / max(1.0, float(w))
                cy = float(bx[:, 1].mean()) / max(1.0, float(h))
                matched_kw = [kw for kw in hud_self_kws if kw in t]
                if matched_kw and not (set(matched_kw).issubset({"拍卖大亨", "拍卖大享"}) and cx < 0.45 and cy < 0.12):
                    continue
                if hud_env is not None and (hud_env[0] <= cx <= hud_env[1]) and (hud_env[2] <= cy <= hud_env[3]):
                    continue
                if 0.31 <= cx <= 0.69 and 0.015 <= cy <= 0.115:
                    top_pill_texts.append(t)
                clean_boxes.append(boxes[i])
            else:
                if any(kw in t for kw in hud_self_kws):
                    continue
                clean_boxes.append([[0, 0], [0, 0], [0, 0], [0, 0]])
            clean_txts.append(t)
            res.ocr_lines.append((t, sc))
            raw_lines.append(t)

        txts = clean_txts
        boxes = clean_boxes
        all_joined = " | ".join(raw_lines)
        top_pill_joined = " | ".join(top_pill_texts)

        # 读取顶部中央倒计时秒数 (cx ~ 0.46..0.54, cy ~ 0.02..0.11)
        for i, t in enumerate(txts):
            if i >= len(boxes):
                continue
            bx = np.array(boxes[i])
            cx = float(bx[:, 0].mean()) / max(1.0, float(w))
            cy = float(bx[:, 1].mean()) / max(1.0, float(h))
            if 0.46 <= cx <= 0.54 and 0.02 <= cy <= 0.11 and re.fullmatch(r"\d{1,2}", t.strip()):
                res.countdown_sec = int(t.strip())
                break

        # 0A) 优先识别高优先级交互弹窗（匹配成功确认 / 抢拍二次确认 / 正在匹配中 / 选代理人 / 获拍入库）
        if ("匹配成功" in all_joined) and (
            "准备" in all_joined or "拒绝" in all_joined or "全员准备后将进入" in all_joined
        ):
            res.phase = "match_ready"
            if "富豪场" in all_joined:
                res.stage_id = 3
            elif "新贵场" in all_joined:
                res.stage_id = 2
            elif "大众场" in all_joined:
                res.stage_id = 1
            res.match_ready_focus = self._detect_popup_focus(
                bgr, y0=0.69, y1=0.77, left_x=(0.34, 0.495), right_x=(0.505, 0.66), left_lbl="reject", right_lbl="ready"
            )
            return res

        if ("确认支付" in all_joined and "抢拍" in all_joined) or (
            "额外获得一条线索" in all_joined and "确认" in all_joined and "取消" in all_joined
        ):
            res.phase = "flash_confirm"
            m_rnd_fc = re.search(r"第\s*([1234])\s*回合", top_pill_joined) or re.search(r"第\s*([1234])\s*回合", all_joined)
            if m_rnd_fc:
                res.round_num = int(m_rnd_fc.group(1))
            m_fee = re.search(r"确认支付\s*([\d,，]+)", all_joined)
            if m_fee:
                res.flash_bid_fee = int(re.sub(r"[^\d]", "", m_fee.group(1)))
            res.flash_confirm_focus = self._detect_popup_focus(
                bgr, y0=0.56, y1=0.64, left_x=(0.34, 0.495), right_x=(0.505, 0.66), left_lbl="cancel", right_lbl="confirm"
            )
            return res

        # 获拍入库按 X 折算硬币后弹出的通用「获得 xxx 竞拍硬币 -> 确认」奖励横幅弹窗
        if (
            ("确认" in all_joined)
            and ("取消" not in all_joined)
            and ("退出" not in all_joined)
            and ("参考估值" not in all_joined)
            and ("本局投入" not in all_joined)
            and (("获得" in all_joined) or ("竞拍卡已转化" in all_joined) or ("竞拍硬币" in all_joined))
        ):
            res.phase = "reward_popup"
            btn_hsv = cv2.cvtColor(
                bgr[int(h * 0.62) : int(h * 0.73), int(w * 0.41) : int(w * 0.59)],
                cv2.COLOR_BGR2HSV,
            )
            if btn_hsv.size > 0:
                ym = (
                    (btn_hsv[:, :, 0] >= 22)
                    & (btn_hsv[:, :, 0] <= 55)
                    & (btn_hsv[:, :, 1] >= 140)
                    & (btn_hsv[:, :, 2] >= 160)
                )
                res.reward_confirm_focused = float(ym.mean()) >= 0.22
            return res

        # 0A-2) 优先保护：拦截「是否确认退出游戏」弹窗（严防误点确认退出受惩罚）
        if (
            ("是否确认退出" in all_joined)
            or ("确认退出游戏" in all_joined)
            or ("本局投入不会返还" in all_joined)
        ):
            res.phase = "exit_confirm"
            res.exit_confirm_focus = self._detect_popup_focus(
                bgr, y0=0.54, y1=0.68, left_x=(0.30, 0.495), right_x=(0.505, 0.70), left_lbl="cancel", right_lbl="confirm"
            )
            return res

        # 0A-3) 通用提示/竞价过低确认弹窗（如「竞价过低」「出价过低，请按最新价格重新出价」「出价失败，出价需高于当前价格」等）
        # 必须早于 0B 的 len(raw_lines)<=2 和 0G 的暗幕拦截，彻底杜绝弹窗遮罩被判为 transition 卡死整晚！
        if self._detect_notice_popup(res, bgr, txts, boxes, w, h, all_joined):
            return res

        # 0A-4) 「已有线索」右侧抽屉（顶栏同时见「记录」+「表格」胶囊）：直接读取完整线索记录并短路常规阶段判定
        if self._detect_clue_history_drawer(res, bgr, txts, boxes, w, h, top_pill_joined, all_joined):
            return res

        # 0B) 拦截黑屏切场 / 跨回合金色横幅 / 抢拍者即将进入终拍横幅动画
        is_black = float(bgr.mean()) < 10.0
        if (
            is_black
            or len(raw_lines) <= 2
            or "线索公示" in all_joined
            or "即将进入终拍环节" in all_joined
            or "即将进入最终拍卖环节" in all_joined
            or ("抢拍者" in all_joined and "即将进入" in all_joined)
            or re.search(r"第\s*[1-4]\s*/\s*4\s*回合", all_joined)
            or (
                "参考估值" not in all_joined
                and "本局投入" not in all_joined
                and sum(1 for k in ("线索购买", "公共线索", "线索拍卖") if k in all_joined) >= 2
            )
        ):
            res.phase = "transition"
            res.is_black_screen = is_black
            return res

        m_rnd = re.search(r"第\s*([1234])\s*回合", top_pill_joined) or re.search(r"第\s*([1234])\s*回合", all_joined)
        if m_rnd:
            res.round_num = int(m_rnd.group(1))

        # 0C) 正在匹配排队状态 (绝不可判成 lobby 以免重复按 START 取消匹配)
        if (
            any(kw in all_joined for kw in ("正在匹配", "匹配中", "取消匹配"))
            and ("参考估值" not in all_joined)
            and ("本局投入" not in all_joined)
        ):
            res.phase = "matching"
            return res

        # 0D) 获拍后「选择物品放入研究站仓库」界面 (与主结算弹窗分离，排除「竞拍限购/常驻商店」商城页！)
        # 注意：主界面顶部自带常驻提示「非研究站所需物品已转化为竞拍硬币，未选择的物品也转化为竞拍硬币」，
        # 绝不能把「未选择的物品」当成二次确认弹窗！只有画面出现「确认+取消」按钮时才属于二次确认弹窗。
        is_shop_page = any(kw in all_joined for kw in ("常驻商店", "珍品专柜", "赛季限购", "周期限购"))
        if is_shop_page:
            res.phase = "clue_or_unknown"
            return res
        if (
            any(
                kw in all_joined
                for kw in (
                    "放入研究站仓库",
                    "放入仓库",
                    "前往仓库",
                    "非研究站所需",
                    "转化为竞拍硬币",
                    "未选择的物品",
                )
            )
            or ("选择物品" in all_joined and "仓库" in all_joined)
            or ("物品" in all_joined and "转化" in all_joined)
        ):
            res.phase = "warehouse_pick"
            if ("确认" in all_joined) and ("取消" in all_joined):
                res.warehouse_confirm_popup = True
            else:
                res.warehouse_slots, res.warehouse_focus_idx = self.parse_warehouse_slots(bgr)
            return res

        # 0E) 结算账单弹窗 (BID WON / BID LOST / 盲盒价值 / 获拍者花费)
        settle_anchors = sum(
            1 for kw in ("获拍者", "盲盒价值", "获拍者花费", "获拍者收益", "慈善拍手", "失之交臂", "满载而归", "焉知非福", "无人问津", "物有所值", "等价交换", "下一步")
            if kw in all_joined
        )
        if settle_anchors >= 2 or any(k in all_joined.upper() for k in ("BID WON", "BIDWON", "BID LOST", "BIDLOST", "BID IOST")):
            res.phase = "settlement"
            self._extract_settlement_scorecard(res, txts, boxes, w, h, bgr=bgr)
            return res

        # 0F) 角色选择（选代理人）界面 vs 场次大厅界面
        if any(kw in all_joined for kw in ("角色选择", "选择代理人")) and ("本局投入" not in all_joined) and ("参考估值" not in all_joined):
            res.phase = "role_select"
            return res

        is_lobby = (
            (
                any(kw in all_joined for kw in ("竞拍限购", "最佳单局收益排行", "累计净收益", "得拍率", "开始匹配", "拍卖任务"))
                or sum(1 for kw in ("大众场", "新贵场", "富豪场") if kw in all_joined) >= 2
            )
            and ("本局投入" not in all_joined)
            and ("参考估值" not in all_joined)
        )
        if is_lobby:
            res.phase = "lobby"
            res.lobby_focus_stage = self._detect_lobby_focus_stage(bgr)
            res.stage_id = res.lobby_focus_stage
            if res.stage_id is None:
                if "富豪场" in all_joined and "大众场" not in all_joined:
                    res.stage_id = 3
                elif "新贵场" in all_joined and "大众场" not in all_joined:
                    res.stage_id = 2
                elif "大众场" in all_joined:
                    res.stage_id = 1
            res.lobby_agent_skill = self._extract_lobby_agent_skill(txts, boxes, w, h)
            # 读取大厅右下角可用竞拍硬币余额 (如 "969698/0" 或 "3252152/0")，严格排除最右下角 "UID: xxxxxxxx" 防误判富豪场！
            lobby_wallet_slash: Optional[int] = None
            lobby_wallet_plain: Optional[int] = None
            top_wallet_plain: Optional[int] = None
            for i, t in enumerate(txts):
                if i >= len(boxes):
                    continue
                t_up = t.upper()
                if "UID" in t_up:
                    continue
                bx = np.array(boxes[i])
                cx = float(bx[:, 0].mean()) / max(1.0, float(w))
                cy = float(bx[:, 1].mean()) / max(1.0, float(h))
                # 底部余额胶囊：x in [0.68, 0.89], y in [0.90, 0.975] (UID 位于 x > 0.91, y > 0.97)
                if 0.68 <= cx <= 0.89 and 0.90 <= cy <= 0.975:
                    m_sl = re.search(r"(\d[\d,]*)\s*/\s*\d+", t)
                    if m_sl:
                        lobby_wallet_slash = int(m_sl.group(1).replace(",", ""))
                        break
                    m_pl = re.search(r"(\d[\d,]{3,})", t)
                    if m_pl and lobby_wallet_plain is None:
                        lobby_wallet_plain = int(m_pl.group(1).replace(",", ""))
                elif 0.78 <= cx <= 0.94 and 0.02 <= cy <= 0.11:
                    m_top = re.search(r"(\d[\d,]{3,})", t)
                    if m_top and top_wallet_plain is None:
                        top_wallet_plain = int(m_top.group(1).replace(",", ""))
            res.wallet_coins = (
                lobby_wallet_slash
                if lobby_wallet_slash is not None
                else (lobby_wallet_plain if lobby_wallet_plain is not None else top_wallet_plain)
            )
            return res

        # 0G) 先预判阶段并在正式服高分辨率画面下拦截「半透明黑斜纹转场暗幕帧」（杜绝暗幕噪点拉爆估值！）
        # 正常正式服对局帧中盲盒左上金属框 (y=0.14..0.19, x=0.14..0.22) 亮度 p90 >= 142；斜纹暗幕帧 p90 ~ 61..68
        prelim_final = any(k in top_pill_joined for k in ("最终拍卖", "出价阶段")) or any(
            k in all_joined for k in ("最终拍卖", "出价阶段", "最低出价", "1st", "2nd", "RAISE")
        )
        if w >= 800 and h >= 450 and not prelim_final:
            fb_gray = cv2.cvtColor(bgr[int(h * 0.14) : int(h * 0.19), int(w * 0.14) : int(w * 0.22)], cv2.COLOR_BGR2GRAY)
            if fb_gray.size > 0 and float(np.percentile(fb_gray, 90.0)) < 95.0:
                res.phase = "transition"
                return res
            if "线索拍卖" in top_pill_joined and "GIVEN" in all_joined.upper():
                res.phase = "transition"
                return res

        # 确认处于真实对局画面后，再对 12x10 盲盒内框做视觉分割（杜绝结算弹窗金框污染网格！）
        res.grid_items = self.parse_grid_image(bgr[gy0:gy1, gx0:gx1])
        # 检测线索揭晓瞬间的全屏扫光特效帧（大量无图标无原画的 1x1 噪点碎块瞬间暴增）
        blank_1x1 = sum(
            1
            for gi in res.grid_items
            if gi.cols_w == 1 and gi.rows_h == 1 and gi.category_id is None and gi.revealed_item_id is None
        )
        if len(res.grid_items) >= 23 and blank_1x1 >= 15:
            res.grid_animating = True

        # 1) 按右侧面板空间区域按 y 排序后再拼接折行，避免左侧 2P/3P/4P 头像角标穿插打断跨行线索(如 "29,\n833.33")
        right_clue_lines: List[Tuple[float, str]] = []
        for i, t in enumerate(txts):
            if i < len(boxes):
                bx = np.array(boxes[i])
                cx = float(bx[:, 0].mean()) / max(1.0, float(w))
                cy = float(bx[:, 1].mean()) / max(1.0, float(h))
                if cx > 0.56:
                    right_clue_lines.append((cy, t))
        right_clue_lines.sort(key=lambda x: x[0])
        # 右侧面板排序后允许相邻折行拼接；全屏散行仅单行独立匹配，禁止把左侧 3P/4P 拼进右侧线索
        right_only = [t for _, t in right_clue_lines]
        res.stat_clues = self.parse_clue_texts(right_only)
        if not res.stat_clues:
            res.stat_clues = self.parse_clue_texts(raw_lines)
        ex_cats_live, _, _, _ = self.parse_exhausted_constraints(right_only, allow_all_reveal_phrases=False)
        res.exhausted_categories = ex_cats_live

        # 提取盲盒顶部的官方「参考估值 min ~ max」区间（全游355件藏品价值均为10的整数倍，自动剥离右边框竖线被误识成的尾随 '1'！）
        for t in raw_lines:
            m_ref = re.search(r"([\d,，]{3,})\s*[~～\-—]\s*([\d,，]{4,})", t)
            if m_ref:
                rmin = int(re.sub(r"[^\d]", "", m_ref.group(1)))
                rmax = int(re.sub(r"[^\d]", "", m_ref.group(2)))
                if rmin > 1000 and (rmin % 10 != 0) and ((rmin // 10) % 10 == 0):
                    rmin //= 10
                if rmax > 1000 and (rmax % 10 != 0) and ((rmax // 10) % 10 == 0):
                    rmax //= 10
                if rmax >= rmin > 0:
                    res.ref_min_value = rmin
                    res.ref_max_value = rmax
                    break

        # 2) 解析场次、细分阶段(线索购买 / 线索拍卖 / 公共线索 / 终局竞拍)
        m_buy_cnt = re.search(r"本轮已购\s*(\d+)\s*/\s*(\d+)", all_joined)
        if m_buy_cnt:
            bought_n, limit_n = int(m_buy_cnt.group(1)), int(m_buy_cnt.group(2))
            res.round_purchased_done = (bought_n >= limit_n and limit_n > 0)
            res.purchases_left = max(0, limit_n - bought_n)
        elif "已达上限" in all_joined and "购买" not in all_joined:
            res.round_purchased_done = True
            res.purchases_left = 0

        # 阶段判定：优先读取游戏正上方中央状态胶囊 (top_pill_joined)，彻底杜绝任何其他区域字样越权干扰！
        if any(k in top_pill_joined for k in ("最终拍卖", "出价阶段")):
            res.phase = "final_auction"
        elif "抢拍阶段" in top_pill_joined:
            res.phase = "flash_bid"
        elif "线索拍卖" in top_pill_joined:
            res.phase = "clue_auction"
        elif "公共线索" in top_pill_joined or "共享线索" in top_pill_joined:
            res.phase = "clue_public"
        elif "线索购买" in top_pill_joined:
            res.phase = "clue_buy"
        elif any(k in all_joined for k in ("最终拍卖", "出价阶段", "最低出价", "1st", "2nd", "RAISE", "+500,000", "+250,000", "+20,000", "+2,000,000", "+1,000,000")):
            res.phase = "final_auction"
        elif "抢拍阶段" in all_joined or "仅抢拍者" in all_joined or "抢拍者可查看" in all_joined:
            res.phase = "flash_bid"
        elif "GIVEN" in all_joined.upper() or "公共线索" in all_joined or "共享线索" in all_joined:
            res.phase = "clue_public"
        elif "线索拍卖" in all_joined or "竞价" in all_joined or "竟价" in all_joined:
            res.phase = "clue_auction"
        elif "线索购买" in all_joined or "本轮已购" in all_joined:
            res.phase = "clue_buy"
        else:
            res.phase = "clue_phase"

        # 检测左侧 1P~4P 头像右上角是否挂有「金色抢拍铃铛徽章」（在抢拍阶段与最终拍卖全程持续点亮，实测信噪比 0.158 vs 0.000）
        if w >= 400 and h >= 240:
            hsv_av = cv2.cvtColor(bgr[:, : max(1, int(w * 0.14))], cv2.COLOR_BGR2HSV)
            x_b0, x_b1 = int(w * 0.088), max(int(w * 0.088) + 2, int(w * 0.118))
            best_seat, best_gold = None, 0.0
            for seat_lbl, (yb0, yb1) in (
                ("1P", (0.12, 0.18)),
                ("2P", (0.28, 0.34)),
                ("3P", (0.43, 0.49)),
                ("4P", (0.59, 0.65)),
            ):
                patch = hsv_av[int(h * yb0) : int(h * yb1), x_b0:x_b1]
                if patch.size == 0:
                    continue
                gold_m = (
                    (patch[:, :, 0] >= 16)
                    & (patch[:, :, 0] <= 32)
                    & (patch[:, :, 1] >= 160)
                    & (patch[:, :, 2] >= 180)
                )
                gr = float(gold_m.mean())
                if gr > best_gold:
                    best_gold = gr
                    best_seat = seat_lbl
            if best_seat is not None and best_gold >= 0.06:
                res.flash_bidder_seat = best_seat
                if best_seat == "1P":
                    res.my_flash_bid = True
                else:
                    res.opponent_flash_bid = True
            # 在线索购买/公共线索阶段，检测 1P 头像右上角是否已打亮绿色对勾 ✓（我方已按继续锁定，实测 ~0.055 vs 0.000）
            if res.phase in ("clue_buy", "clue_public"):
                p1_badge = hsv_av[int(h * 0.12) : int(h * 0.18), x_b0:x_b1]
                if p1_badge.size > 0:
                    green_m = (
                        (p1_badge[:, :, 0] >= 36)
                        & (p1_badge[:, :, 0] <= 86)
                        & (p1_badge[:, :, 1] >= 110)
                        & (p1_badge[:, :, 2] >= 100)
                    )
                    if float(green_m.mean()) >= 0.016:
                        res.my_phase_ready = True

        if "仅抢拍者" in all_joined or "抢拍者可查看" in all_joined:
            res.opponent_flash_bid = True

        # 场次判定：中文名称优先，其次通过加价按钮或抢拍费精确反推
        if "富豪场" in all_joined or "+500,000" in all_joined or "-500,000" in all_joined or "+2,000,000" in all_joined:
            res.stage_id = 3
        elif "新贵场" in all_joined or "+250,000" in all_joined or "-250,000" in all_joined or "+1,000,000" in all_joined:
            res.stage_id = 2
        elif "大众场" in all_joined or "+20,000" in all_joined or "-20,000" in all_joined or "+100,000" in all_joined:
            res.stage_id = 1

        # 利用文本框在画面中的空间位置提取关键数值
        right_panel_nums: List[Tuple[float, float, str, int]] = []
        for i, t in enumerate(txts):
            if i >= len(boxes):
                continue
            bx = np.array(boxes[i])
            cx = float(bx[:, 0].mean()) / max(1.0, float(w))
            cy = float(bx[:, 1].mean()) / max(1.0, float(h))
            val = self._parse_int_token(t)
            if val is None:
                continue

            # 右上角总持币
            if cx > 0.75 and cy < 0.11 and val >= 1000:
                res.wallet_coins = val
            # 底部中央抢拍按钮费用 (精确区分新贵场 150K/100K/50K 与富豪场 300K/200K/100K！)
            elif 0.25 <= cx <= 0.55 and cy > 0.86 and val >= 10000:
                res.flash_bid_fee = val
                if res.stage_id is None:
                    if val in (200000, 300000):
                        res.stage_id = 3
                    elif val in (50000, 150000):
                        res.stage_id = 2
                    elif val == 100000:
                        # 第3回合 100,000 是新贵场；第4回合 100,000 是富豪场！
                        res.stage_id = 2 if res.round_num == 3 else (3 if res.round_num == 4 else None)
                    elif val in (10000, 20000, 30000):
                        res.stage_id = 1
            # 右侧主面板顶部：本局已投入 (y 约 0.14~0.22，硬币必为0或>=500且是100的整数倍)
            elif 0.65 <= cx <= 0.88 and 0.13 <= cy <= 0.22 and (val == 0 or (val >= 500 and val % 100 == 0)):
                res.sunk_cost = val
            elif cx > 0.58 and 0.22 < cy < 0.82:
                right_panel_nums.append((cy, cx, t, val))

        # 若第1回合抢拍费为0，通过个人线索售价 (1,000 / 3,000 / 6,000) 或线索拍卖阶梯价精确判定场次！
        if res.stage_id is None:
            if res.phase == "clue_buy":
                card_prices = [v for (_, _, _, v) in right_panel_nums if v in (1000, 3000, 6000)]
                if card_prices:
                    p_mode = max(set(card_prices), key=card_prices.count)
                    res.stage_id = {1000: 1, 3000: 2, 6000: 3}[p_mode]
            elif res.phase == "clue_auction":
                auc_prices = [v for (_, _, _, v) in right_panel_nums if 300 <= v <= 20000]
                if any(v in (900, 1300, 1800, 2600, 2700, 3600, 5400) for v in auc_prices):
                    res.stage_id = 2
                elif auc_prices and all(v % 1000 == 0 for v in auc_prices) and max(auc_prices) >= 3000:
                    res.stage_id = 3
                elif any(v in (300, 500, 600, 800, 1200, 1600) for v in auc_prices) and max(auc_prices, default=0) <= 2400:
                    res.stage_id = 1
            if res.stage_id is None and ("第1回合" in all_joined) and res.sunk_cost is not None:
                if res.sunk_cost in (1000, 2000):
                    res.stage_id = 1
                elif res.sunk_cost == 3000:
                    res.stage_id = 2
                elif res.sunk_cost == 12000:
                    res.stage_id = 3
                # 注意：sunk_cost == 6000 既可能是富豪场买1张(6000)，也可能是新贵场菲欧妮买2张(3000*2)，不作盲猜防止降级！

        if res.phase == "final_auction":
            bid_rows: List[Tuple[float, str, int]] = []
            if right_panel_nums:
                right_panel_nums.sort(key=lambda x: x[0])
                # 1st~4th 实时报价榜位于 cy ~ 0.23..0.59；严格排除底部 cy ~ 0.64 的「我的出价:xxx」拟提交输入框
                # 并通过官方场次价梯+物理上限过滤掉 OCR 粘字幻觉（如 92,600,000 / 12,500,003）
                raw_bid_rows = [
                    (cy, t, val)
                    for (cy, cx, t, val) in right_panel_nums
                    if not t.strip().startswith(("+", "-"))
                    and ("我的出价" not in t)
                    and (0.22 <= cy <= 0.59)
                ]
                bid_rows = [
                    (cy, t, val)
                    for (cy, t, val) in raw_bid_rows
                    if self.is_valid_final_bid_amount(val, res.stage_id, allow_zero=True)
                ]
                if bid_rows:
                    # 取 1st~4th 有效报价最大值作为当前最高出价（防 1st 金底闪光单帧漏识后顺延退回 2nd 旧低价！）
                    res.highest_bid = max(val for (_, _, val) in bid_rows)
                elif not raw_bid_rows:
                    res.highest_bid = 0
                else:
                    # 本帧 1st~4th 行全部为非法脏数字时留 None，避免覆盖主循环上一帧合法单调锁
                    res.highest_bid = None
                # 底部黄色框 (cy ~ 0.60-0.69) 是当前我的拟出价/报价，同样过滤非法粘字
                my_rows = [
                    val
                    for (cy, cx, t, val) in right_panel_nums
                    if not t.strip().startswith(("+", "-"))
                    and (0.59 <= cy <= 0.70)
                    and self.is_valid_final_bid_amount(val, res.stage_id, allow_zero=False)
                ]
                if my_rows:
                    res.my_bid = my_rows[-1]
            # 识别终局拍卖我方排名(红标)、是否已领先、剩余出价次数与调价焦点
            res.my_rank_final = self._detect_final_my_rank(bgr)
            res.focus_raise_idx = self._detect_final_raise_focus(bgr)
            m_left = re.search(r"可出价次数[:：]?\s*(\d+)", all_joined)
            if m_left:
                res.final_bids_left = int(m_left.group(1))
            if "出价次数耗尽" in all_joined or "已无法出价" in all_joined:
                res.final_bids_left = 0
                res.final_cannot_bid_reason = "no_count"
            elif "资金不足" in all_joined:
                res.final_cannot_bid_reason = "no_funds"
            elif "已领先" in all_joined:
                res.my_leading_final = True
                res.final_cannot_bid_reason = "leading"
            elif any(k in all_joined for k in ("请提高出价", "提高出价", "出价过低", "竞价过低", "竟价过低", "需高于当前")):
                res.final_cannot_bid_reason = "price_low"
            if (res.highest_bid or 0) > 0 and res.my_rank_final == 1:
                res.my_leading_final = True
                if res.final_cannot_bid_reason is None:
                    res.final_cannot_bid_reason = "leading"
            # 提取终局 1st~4th 中除我方外的所有有效对手报价（用于多对手竞争信号校准，严防单人疯子）
            if bid_rows:
                opp_bids: List[int] = []
                rank_y_bands = ((1, 0.220, 0.312), (2, 0.312, 0.408), (3, 0.408, 0.502), (4, 0.502, 0.595))
                seen_ranks = set()
                for cy_b, _t_b, val_b in bid_rows:
                    if val_b <= 0:
                        continue
                    rk = None
                    for r_id, y_lo, y_hi in rank_y_bands:
                        if y_lo <= cy_b < y_hi:
                            rk = r_id
                            break
                    if rk is not None:
                        if rk in seen_ranks:
                            continue
                        seen_ranks.add(rk)
                        if res.my_rank_final is not None and rk == res.my_rank_final:
                            continue
                    elif res.my_leading_final and val_b == res.highest_bid:
                        continue
                    opp_bids.append(int(val_b))
                res.final_opponent_bids = opp_bids

        if res.phase in ("clue_buy", "clue_auction"):
            res.candidate_clues = self._parse_right_candidate_cards(
                bgr=bgr,
                txts=txts,
                boxes=boxes,
                stage_id=res.stage_id,
                phase=res.phase,
                round_purchased_done=res.round_purchased_done,
                my_phase_ready=res.my_phase_ready,
            )
            res.focus_card_slot = self._detect_right_card_focus(bgr)

        return res

    # ------------------------------------------------------------------
    # 手柄 UI 视觉闭环焦点与状态检测（纯 HSV 像素检测，零魔数猜盲）
    # ------------------------------------------------------------------
    def parse_warehouse_slots(self, bgr: np.ndarray) -> Tuple[List[WarehouseSlotInfo], Optional[int]]:
        """
        解析获拍后「选择物品，放入研究站仓库」界面中央 7列×2行（14格）卡片网格：
        - 自动锚定黑色圆角容器四边（兼容 1080p/2K/4K/16:10/带鱼屏）
        - 采样每张卡片四边背景环带识别品质底色：红(Z) / 金(S) / 紫(A) / 蓝(B) / 绿(C)
        - 自适应锚定右上角勾选圆环并检测圆心亮黄绿对勾 ✓（已勾 vs 纯黑未勾）
        - 检测当前手柄亮黄绿焦点外框所在格 (0..13)
        """
        h, w = bgr.shape[:2]
        if h < 120 or w < 200:
            return [], None
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 1) 在画面中段自动锚定黑色圆角容器 X 与 Y 边界
        y_s0, y_s1 = int(h * 0.37), int(h * 0.72)
        x_s0, x_s1 = int(w * 0.20), int(w * 0.80)
        roi = hsv[y_s0:y_s1, x_s0:x_s1]
        is_dark = roi[:, :, 2] < 45

        col_dark = is_dark.mean(axis=0)
        valid_cols = np.where(col_dark > 0.18)[0]
        segs_x: List[List[int]] = []
        for x in valid_cols:
            if not segs_x or x > segs_x[-1][1] + max(3, int(w * 0.006)):
                segs_x.append([int(x), int(x)])
            else:
                segs_x[-1][1] = int(x)
        if segs_x:
            best_x = max(segs_x, key=lambda s: s[1] - s[0])
            bx0, bx1 = x_s0 + best_x[0], x_s0 + best_x[1] + 1
        else:
            bx0, bx1 = int(w * 0.251), int(w * 0.749)
        bw = bx1 - bx0

        # 沿面板左右内框纯黑竖条扫 Y 范围（不受 14 格高亮卡片颜色影响）
        edge_w = max(2, int(bw * 0.024))
        left_strip = hsv[y_s0:y_s1, bx0 : min(w, bx0 + edge_w), 2] < 50
        right_strip = hsv[y_s0:y_s1, max(0, bx1 - edge_w) : bx1, 2] < 50
        row_border_dark = (left_strip.mean(axis=1) > 0.45) & (right_strip.mean(axis=1) > 0.45)
        valid_rows = np.where(row_border_dark)[0]
        segs_y: List[List[int]] = []
        for y in valid_rows:
            if not segs_y or y > segs_y[-1][1] + max(3, int(h * 0.010)):
                segs_y.append([int(y), int(y)])
            else:
                segs_y[-1][1] = int(y)
        if segs_y:
            best_y = max(segs_y, key=lambda s: s[1] - s[0])
            by0, by1 = y_s0 + best_y[0], y_s0 + best_y[1] + 1
        else:
            by0, by1 = int(h * 0.394), int(h * 0.680)
        bh = by1 - by0

        # 几何合理性兜底（正常面板宽 ~0.49w，高 ~0.28h）
        if bw < w * 0.35 or bw > w * 0.65 or bh < h * 0.18 or bh > h * 0.40:
            bx0, bx1 = int(w * 0.251), int(w * 0.749)
            by0, by1 = int(h * 0.394), int(h * 0.680)
            bw, bh = bx1 - bx0, by1 - by0

        pad_x = bw * 0.020
        pad_y = bh * 0.030
        cell_w = (bw - 2.0 * pad_x) / 7.0
        cell_h = (bh - 2.0 * pad_y) / 2.0

        slots: List[WarehouseSlotInfo] = []
        focus_scores: List[float] = []

        for r in range(2):
            for c in range(7):
                cx0 = int(round(bx0 + pad_x + c * cell_w))
                cx1 = int(round(bx0 + pad_x + (c + 1) * cell_w))
                cy0 = int(round(by0 + pad_y + r * cell_h))
                cy1 = int(round(by0 + pad_y + (r + 1) * cell_h))
                cell = hsv[max(0, cy0) : min(h, cy1), max(0, cx0) : min(w, cx1)]
                ch, cw_p = cell.shape[:2]
                if ch < 8 or cw_p < 8:
                    slots.append(WarehouseSlotInfo(slot_idx=r * 7 + c, row=r, col=c, empty=True))
                    focus_scores.append(0.0)
                    continue

                # A) 手柄亮黄焦点外框检测（仅采样底部黑色数量条外沿的底/左下/右下外框！
                #    4K 实测焦点外框纯亮明黄 H=27, S=253, V=241，低清缩略图 H=35..43；
                #    因底部数量条本身纯黑，100% 免疫金色 S 级卡片背景干扰，实测信噪比 0.37 vs 0.000！）
                yl_focus = (
                    (cell[:, :, 0] >= 24)
                    & (cell[:, :, 0] <= 52)
                    & (cell[:, :, 1] >= 55)
                    & (cell[:, :, 2] >= 105)
                )
                bh_b = max(2, int(ch * 0.09))
                bw_b = max(2, int(cw_p * 0.07))
                f_bot = float(yl_focus[ch - bh_b :, int(cw_p * 0.12) : int(cw_p * 0.88)].mean())
                f_left_low = float(yl_focus[int(ch * 0.68) :, :bw_b].mean())
                f_right_low = float(yl_focus[int(ch * 0.68) :, cw_p - bw_b :].mean())
                focus_scores.append((f_bot + f_left_low + f_right_low) / 3.0)

                # B) 空槽判断（空槽中央为极暗灰 ×，p90_V < 65）
                full_card = cell[int(ch * 0.14) : int(ch * 0.66), int(cw_p * 0.14) : int(cw_p * 0.86)]
                p90_v = float(np.percentile(full_card[:, :, 2], 90)) if full_card.size > 0 else 0.0
                empty = p90_v < 65.0

                # C) 卡片外窄边 + 数量条上方纯底色条品质分类（避开中央道具原画、左上品类标、右上勾选圈、底部数量黑条）
                rarity: Optional[str] = None
                if not empty:
                    bg_mask = np.zeros((ch, cw_p), dtype=bool)
                    bg_mask[int(ch * 0.30) : int(ch * 0.74), int(cw_p * 0.07) : int(cw_p * 0.15)] = True
                    bg_mask[int(ch * 0.32) : int(ch * 0.74), int(cw_p * 0.85) : int(cw_p * 0.93)] = True
                    bg_mask[int(ch * 0.68) : int(ch * 0.76), int(cw_p * 0.10) : int(cw_p * 0.90)] = True
                    ring_px = cell[bg_mask]
                    if ring_px.size > 0:
                        H = ring_px[:, 0]
                        S = ring_px[:, 1]
                        V = ring_px[:, 2]
                        scores_r = {
                            "Z": float((((H <= 12) | (H >= 166)) & (S >= 95) & (V >= 90)).mean()),
                            "S": float(((H >= 15) & (H <= 30) & (S >= 100) & (V >= 110)).mean()),
                            "A": float(((H >= 122) & (H <= 160) & (S >= 65) & (V >= 80)).mean()),
                            "B": float(((H >= 94) & (H <= 122) & (S >= 60) & (V >= 80)).mean()),
                            "C": float(((H >= 54) & (H <= 90) & (S >= 40) & (V >= 70)).mean()),
                        }
                        best_rar, best_val = max(scores_r.items(), key=lambda kv: kv[1])
                        if best_val >= 0.12:
                            rarity = best_rar

                # D) 右上角勾选圆圈检测：
                #    4K 实测圆环纯亮明黄 H=27 (旧低清图 H=37)，必须放宽至 H∈[24,52] 才能命中真圆环！
                #    同时校验圆环宽高 >= 30% 搜索框，杜绝绿/蓝道具边角 5px 亮绿碎块冒充圆环误报 checked=True！
                checked = False
                if not empty:
                    tr_y0 = max(1, int(ch * 0.04))
                    tr_y1 = max(tr_y0 + 2, int(ch * 0.28))
                    tr_x0 = int(cw_p * 0.67)
                    tr_x1 = min(cw_p, max(tr_x0 + 2, int(cw_p * 0.945)))
                    tr = cell[tr_y0:tr_y1, tr_x0:tr_x1]
                    tr_yl = (
                        (tr[:, :, 0] >= 24)
                        & (tr[:, :, 0] <= 52)
                        & (tr[:, :, 1] >= 75)
                        & (tr[:, :, 2] >= 110)
                    )
                    ys_r, xs_r = np.where(tr_yl)
                    if len(xs_r) >= 4:
                        rx0, rx1 = int(xs_r.min()), int(xs_r.max())
                        ry0, ry1 = int(ys_r.min()), int(ys_r.max())
                        rw_r, rh_r = rx1 - rx0 + 1, ry1 - ry0 + 1
                        if rw_r >= max(3, int(tr.shape[1] * 0.28)) and rh_r >= max(3, int(tr.shape[0] * 0.28)):
                            cx_r = (rx0 + rx1) / 2.0
                            cy_r = (ry0 + ry1) / 2.0
                            rad_x = max(1, int(rw_r * 0.20))
                            rad_y = max(1, int(rh_r * 0.20))
                            iy0 = max(0, int(round(cy_r)) - rad_y)
                            iy1 = min(tr.shape[0], int(round(cy_r)) + rad_y + 1)
                            ix0 = max(0, int(round(cx_r)) - rad_x)
                            ix1 = min(tr.shape[1], int(round(cx_r)) + rad_x + 1)
                            core = tr[iy0:iy1, ix0:ix1]
                            if core.size > 0:
                                core_yl = float(
                                    (
                                        (core[:, :, 0] >= 24)
                                        & (core[:, :, 0] <= 52)
                                        & (core[:, :, 1] >= 60)
                                        & (core[:, :, 2] >= 85)
                                    ).mean()
                                )
                                core_v = float(core[:, :, 2].mean())
                                # 必须圆心真有亮黄绿对勾 ✓ 像素 (core_yl >= 0.08 且 core_v >= 32)，
                                # 彻底免疫键鼠模式浅灰未勾圆心 (core_v~42, core_yl=0.00) 与手柄纯黑未勾圆心 (core_v~1, core_yl=0.00)！
                                checked = (core_yl >= 0.08) and (core_v >= 32.0)

                slots.append(
                    WarehouseSlotInfo(
                        slot_idx=r * 7 + c,
                        row=r,
                        col=c,
                        empty=empty,
                        rarity_code=rarity,
                        checked=checked,
                        focused=False,
                    )
                )

        focus_idx: Optional[int] = None
        if focus_scores:
            best_i = int(np.argmax(focus_scores))
            if focus_scores[best_i] >= 0.14:
                slots[best_i].focused = True
                focus_idx = best_i
        return slots, focus_idx

    def _detect_notice_popup(
        self,
        res: ScreenScanResult,
        bgr: np.ndarray,
        txts: List[str],
        boxes: List[Any],
        w: int,
        h: int,
        all_joined: str,
    ) -> bool:
        """
        检测游戏内居中模态提示弹窗（如「竞价过低」「出价过低，请按最新价格重新出价」「出价失败，出价需高于当前价格」等）。
        严格排除：退出确认弹窗、获拍入库页、正常结算账单、以及正常终局右下角的「确认出价」按钮。
        """
        # 1) 硬排除：退出弹窗 / 获拍入库 / 结算账单（由各自专属分支处理）
        if any(k in all_joined for k in ("退出游戏", "是否确认退出", "本局投入不会返还")):
            return False
        if any(k in all_joined for k in ("放入研究站仓库", "非研究站所需", "前往仓库", "放入仓库", "转化为竞拍硬币")):
            return False
        settle_hits = sum(
            1 for kw in ("获拍者", "盲盒价值", "获拍者花费", "获拍者收益", "下一步")
            if kw in all_joined
        )
        if settle_hits >= 2 or any(k in all_joined.upper() for k in ("BID WON", "BIDWON", "BID LOST", "BIDLOST")):
            return False

        # 2) 扫描画面中部文案与中下方弹窗按钮（严格排除右下角 cx>0.72 的「确认出价」按钮）
        center_texts: List[str] = []
        confirm_btn_pos: Optional[Tuple[float, float]] = None
        has_cancel_btn = False
        has_ctrl_confirm_hint = False

        for i, t in enumerate(txts):
            if i >= len(boxes):
                continue
            bx = np.array(boxes[i])
            cx = float(bx[:, 0].mean()) / max(1.0, float(w))
            cy = float(bx[:, 1].mean()) / max(1.0, float(h))
            ts = t.strip()
            ts_norm = re.sub(r"[\s·•:：()（）\[\]<>《》]", "", ts)
            ts_no_key = re.sub(r"^[AaBbXxYy○×✓✔]+", "", ts_norm)

            if 0.12 <= cx <= 0.88 and 0.16 <= cy <= 0.74:
                center_texts.append(ts)

            # 弹窗按钮区：水平居中 (0.28..0.72)、中下方 (0.46..0.86)
            if 0.28 <= cx <= 0.72 and 0.46 <= cy <= 0.86:
                if "确认出价" in ts_norm:
                    continue
                if ts_no_key in ("确认", "确定", "知道了", "好的", "重新连接", "重试"):
                    if confirm_btn_pos is None or cy < confirm_btn_pos[1]:
                        confirm_btn_pos = (cx, cy)
                elif ts_no_key in ("取消", "拒绝", "返回"):
                    has_cancel_btn = True
                elif re.search(r"[Aa]\s*(确定|确认|选择)", ts):
                    has_ctrl_confirm_hint = True

        center_joined = " | ".join(center_texts)

        # 3) 强提示关键词：覆盖所有官方竞价/出价失败文案 + 常见 OCR 错字 + 系统异常弹窗
        bid_alert_kws = (
            "竞价过低", "竟价过低", "出价过低", "报价过低", "价格过低", "出价太低", "竞价太低",
            "请按最新价格", "重新出价", "出价需高于", "需高于当前", "高于当前价格", "高于当前最高",
            "低于当前", "低于起拍", "低于最低",
            "出价失败", "跟价失败", "竞价失败",
            "当前已是最高出价", "已是当前最高价", "无需再次出价", "无需跟价",
            "该竞拍条目已结束", "本回合已拍得线索", "无法继续出价", "出价次数已达上限",
            "竞拍硬币不足", "余额不足", "拍卖资金未达到", "资金未达到",
            "其他玩家已发起提前竞拍", "提前竞拍尚未解锁",
            "当前状态下无法进行此操作", "暂时无法进行此操作", "对局已暂停",
            "已购买该线索", "请勿重复操作", "无法参与竞拍",
            "已断开连接", "连接异常", "网络异常", "重新连接", "服务器异常", "请稍后重试",
        )
        matched_kws = [kw for kw in bid_alert_kws if kw in center_joined]

        # 4) 检测弹窗确认按钮附近是否呈现黄绿高亮胶囊（兼容 OCR 偶尔漏掉按钮文字的情况）
        btn_yellow_ratio = 0.0
        if w >= 320 and h >= 180:
            if confirm_btn_pos is not None:
                bcx, bcy = confirm_btn_pos
                px0, px1 = int(w * max(0.25, bcx - 0.10)), int(w * min(0.75, bcx + 0.10))
                py0, py1 = int(h * max(0.44, bcy - 0.05)), int(h * min(0.86, bcy + 0.05))
            else:
                px0, px1 = int(w * 0.36), int(w * 0.64)
                py0, py1 = int(h * 0.52), int(h * 0.80)
            patch = bgr[py0:py1, px0:px1]
            if patch.size > 0:
                phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                ym = (
                    (phsv[:, :, 0] >= 18)
                    & (phsv[:, :, 0] <= 58)
                    & (phsv[:, :, 1] >= 135)
                    & (phsv[:, :, 2] >= 155)
                )
                btn_yellow_ratio = float(ym.mean())

        # 5) 判定背景是否被弹窗半透明黑幕明显压暗
        dark_backdrop = False
        if w >= 400 and h >= 240:
            fb_gray = cv2.cvtColor(bgr[int(h * 0.14) : int(h * 0.19), int(w * 0.14) : int(w * 0.22)], cv2.COLOR_BGR2GRAY)
            if fb_gray.size > 0 and float(np.percentile(fb_gray, 90.0)) < 105.0:
                dark_backdrop = True

        # 触发条件 A：命中明确竞价/系统报错词，且具备模态弹窗结构（确认按钮 / 确认胶囊高亮 / 手柄确定提示）
        cond_alert = bool(matched_kws) and (
            (confirm_btn_pos is not None)
            or (btn_yellow_ratio >= 0.12)
            or has_ctrl_confirm_hint
            or dark_backdrop
        )
        # 触发条件 B：单按钮「确认/确定」居中模态弹窗（无取消按钮，且有「提示/警告」标题或暗幕压暗背景或极简文本行）
        is_lobby_bg = (
            any(k in all_joined for k in ("竞拍限购", "最佳单局收益排行", "得拍率"))
            and not dark_backdrop
        )
        cond_generic_single = (
            (confirm_btn_pos is not None)
            and (not has_cancel_btn)
            and (not is_lobby_bg)
            and (
                any(k in center_joined for k in ("提示", "注意", "警告", "失败", "过低", "无效", "异常"))
                or dark_backdrop
                or len(txts) <= 6
            )
        )

        if not (cond_alert or cond_generic_single):
            return False

        res.phase = "notice_popup"
        res.notice_popup_has_cancel = has_cancel_btn
        res.notice_confirm_focused = (btn_yellow_ratio >= 0.12) if (w >= 320 and h >= 180) else None
        if matched_kws:
            res.notice_popup_text = matched_kws[0]
        else:
            snippet = " ".join(s for s in center_texts if s.strip() not in ("确认", "确定", "提示"))
            res.notice_popup_text = snippet[:28] if snippet else "提示确认弹窗"
        return True

    @staticmethod
    def _detect_popup_focus(
        bgr: np.ndarray,
        y0: float,
        y1: float,
        left_x: Tuple[float, float],
        right_x: Tuple[float, float],
        left_lbl: str,
        right_lbl: str,
    ) -> Optional[str]:
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        scores = {}
        for lbl, (x0, x1) in ((left_lbl, left_x), (right_lbl, right_x)):
            patch = hsv[int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)]
            if patch.size == 0:
                scores[lbl] = 0.0
                continue
            ym = (patch[:, :, 0] >= 18) & (patch[:, :, 0] <= 44) & (patch[:, :, 1] >= 145) & (patch[:, :, 2] >= 110)
            scores[lbl] = float(ym.mean())
        best_lbl = max(scores, key=scores.get)
        return best_lbl if scores[best_lbl] >= 0.15 else None

    @staticmethod
    def _detect_lobby_focus_stage(bgr: np.ndarray) -> Optional[int]:
        """检测大厅 3 张场次卡周围亮黄色选中外框 (实测选中 ~0.041 vs 未选中 <=0.0003)"""
        h, w = bgr.shape[:2]
        if w < 400 or h < 240:
            return None
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        best_sid, best_r = None, 0.0
        for sid, (x0, x1) in ((1, (0.13, 0.38)), (2, (0.38, 0.63)), (3, (0.63, 0.88))):
            patch = hsv[int(h * 0.25) : int(h * 0.84), int(w * x0) : int(w * x1)]
            if patch.size == 0:
                continue
            ym = (patch[:, :, 0] >= 18) & (patch[:, :, 0] <= 40) & (patch[:, :, 1] >= 155) & (patch[:, :, 2] >= 110)
            r = float(ym.mean())
            if r > best_r:
                best_r = r
                best_sid = sid
        return best_sid if best_r >= 0.015 else None

    def _extract_lobby_agent_skill(self, txts: Any, boxes: Any, w: int, h: int) -> Optional[str]:
        """读取大厅右下角代理人头像上方黄色胶囊内的唯一技能短名"""
        for i, t in enumerate(txts):
            if i >= len(boxes):
                continue
            bx = np.array(boxes[i])
            cx = float(bx[:, 0].mean()) / max(1.0, float(w))
            cy = float(bx[:, 1].mean()) / max(1.0, float(h))
            if cx >= 0.82 and 0.62 <= cy <= 0.84:
                clean = t.strip()
                for sk in self._agent_skill_names:
                    if sk in clean:
                        return sk
        return None

    @staticmethod
    def _detect_right_card_focus(bgr: np.ndarray) -> Optional[int]:
        """检测右侧上/中/下 3 张线索卡的手柄亮黄高亮外框 (兼容 4K 截屏与呼吸脉冲暗相，实测信噪比 10:1 ~ 30:1)"""
        h, w = bgr.shape[:2]
        if w < 400 or h < 240:
            return None
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        best_slot, best_r, second_r = None, 0.0, 0.0
        for slot_pos, y0, y1 in ((1, 0.215, 0.425), (2, 0.425, 0.622), (3, 0.622, 0.825)):
            patch = hsv[int(h * y0) : int(h * y1), int(w * 0.59) : int(w * 0.95)]
            if patch.size == 0:
                continue
            ym = (patch[:, :, 0] >= 18) & (patch[:, :, 0] <= 42) & (patch[:, :, 1] >= 155) & (patch[:, :, 2] >= 105)
            r = float(ym.mean())
            if r > best_r:
                second_r = best_r
                best_r = r
                best_slot = slot_pos
            elif r > second_r:
                second_r = r
        return best_slot if (best_r >= 0.025 and best_r >= second_r * 2.2) else None

    @staticmethod
    def _detect_final_my_rank(bgr: np.ndarray) -> Optional[int]:
        """检测终局拍卖 1st~4th 报价榜最右侧的我方红色人像圆标 (实测 ~0.055 vs 0.000)"""
        h, w = bgr.shape[:2]
        if w < 400 or h < 240:
            return None
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        best_rank, best_r = None, 0.0
        for rank, (y0, y1) in ((1, (0.225, 0.305)), (2, (0.320, 0.400)), (3, (0.415, 0.495)), (4, (0.510, 0.590))):
            patch = hsv[int(h * y0) : int(h * y1), int(w * 0.895) : int(w * 0.940)]
            if patch.size == 0:
                continue
            rm = ((patch[:, :, 0] <= 10) | (patch[:, :, 0] >= 168)) & (patch[:, :, 1] >= 130) & (patch[:, :, 2] >= 120)
            r = float(rm.mean())
            if r > best_r:
                best_r = r
                best_rank = rank
        return best_rank if best_r >= 0.018 else None

    @staticmethod
    def _detect_final_raise_focus(bgr: np.ndarray) -> Optional[int]:
        """检测终局拍卖底部 3 个调价按钮 (- / + / ++) 的亮黄绿选中边框"""
        h, w = bgr.shape[:2]
        if w < 400 or h < 240:
            return None
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        best_idx, best_r = None, 0.0
        for idx, (x0, x1) in ((0, (0.605, 0.715)), (1, (0.718, 0.828)), (2, (0.830, 0.940))):
            patch = hsv[int(h * 0.680) : int(h * 0.810), int(w * x0) : int(w * x1)]
            if patch.size == 0:
                continue
            ym = (patch[:, :, 0] >= 20) & (patch[:, :, 0] <= 56) & (patch[:, :, 1] >= 135) & (patch[:, :, 2] >= 105)
            r = float(ym.mean())
            if r > best_r:
                best_r = r
                best_idx = idx
        return best_idx if best_r >= 0.025 else None

    def _extract_settlement_scorecard(
        self,
        res: ScreenScanResult,
        txts: Any,
        boxes: Any,
        w: int,
        h: int,
        bgr: Optional[np.ndarray] = None,
    ) -> None:
        """从 BID WON / BID LOST 结算弹窗左侧账单区精确提取：盲盒价值、获拍者花费/收益/昵称，以及我方是否获拍与我方净收益"""
        box_val_y: Optional[float] = None
        spend_y: Optional[float] = None
        profit_y: Optional[float] = None
        winner_badge_y: Optional[float] = None
        banner_won: Optional[bool] = None

        items_pos: List[Tuple[float, float, str, Any]] = []
        for i, t in enumerate(txts):
            if i >= len(boxes):
                continue
            bx = np.array(boxes[i])
            cx = float(bx[:, 0].mean()) / max(1.0, float(w))
            cy = float(bx[:, 1].mean()) / max(1.0, float(h))
            ts = t.strip()
            items_pos.append((cx, cy, ts, bx))
            tu = ts.upper().replace(" ", "")
            if 0.35 <= cx <= 0.65 and cy <= 0.25:
                if "BIDWON" in tu or any(k in ts for k in ("满载而归", "慈善拍手", "物有所值", "等价交换")):
                    banner_won = True
                elif "BIDLOST" in tu or "BIDIOST" in tu or any(k in ts for k in ("失之交臂", "焉知非福")):
                    banner_won = False
            if "盲盒价值" in ts:
                box_val_y = cy
            elif "获拍者花费" in ts:
                spend_y = cy
            elif "获拍者收益" in ts:
                profit_y = cy
            elif ts == "获拍者":
                winner_badge_y = cy

        # 收集底部非获拍者席位栏 {1P, 2P, 3P, 4P} 的位置 (cy ~ 0.65..0.71)
        loser_seat_pos: Dict[str, Tuple[float, float]] = {}
        for cx, cy, ts, _ in items_pos:
            tu = ts.upper()
            if 0.18 <= cx <= 0.48 and 0.64 <= cy <= 0.71 and tu in ("1P", "2P", "3P", "4P"):
                loser_seat_pos[tu] = (cx, cy)

        for cx, cy, ts, _ in items_pos:
            if not (0.18 <= cx <= 0.48):
                continue
            # 获拍者昵称：位于 "获拍者" 标签正上方 (cx < 0.36, cy ~ 0.28..0.38)
            if winner_badge_y is not None and 0.20 <= cx <= 0.36 and (winner_badge_y - 0.08) <= cy < (winner_badge_y - 0.005):
                if not any(k in ts for k in ("BID", "慈善", "盲盒")):
                    res.settle_winner_name = ts

            val = self._parse_int_token(ts)
            if val is None:
                continue

            # 盲盒价值 (左格 cx ~ 0.21..0.32, cy ~ 0.44..0.53)
            if cx <= 0.325 and ((box_val_y and box_val_y < cy <= box_val_y + 0.09) or (0.44 <= cy <= 0.53)):
                if val >= 50000:
                    res.settle_box_value = val
            # 获拍者花费 (右格 cx ~ 0.33..0.46, cy ~ 0.44..0.53)
            elif cx > 0.325 and ((spend_y and spend_y < cy <= spend_y + 0.09) or (0.44 <= cy <= 0.53)):
                if val >= 50000:
                    res.settle_winner_spend = val
            # 获拍者收益 (中格 cy ~ 0.54..0.64，含正负号)
            elif (profit_y and profit_y < cy <= profit_y + 0.09) or (0.54 <= cy <= 0.64):
                res.settle_winner_profit = val

        # 若单字昵称(如「梦」)未被全图文本检测框出，通过底部非获拍分红栏 {1P,2P,3P,4P} 缺席席位精确反推获拍方！
        if not res.settle_winner_name and loser_seat_pos:
            missing = sorted({"1P", "2P", "3P", "4P"} - set(loser_seat_pos.keys()))
            if len(missing) == 1:
                seat = missing[0]
                res.settle_winner_name = "1P(我方)" if seat == "1P" else f"{seat}(对手)"

        # 算术精确校验：盲盒价值 - 获拍者花费 === 获拍者收益，彻底免疫红字负号 '-' 漏识别；若盲盒价值仍在从0滚动动画中(None)，收益同步置空等待滚完
        if res.settle_box_value is not None and res.settle_winner_spend is not None:
            res.settle_winner_profit = res.settle_box_value - res.settle_winner_spend
        elif res.settle_box_value is None:
            res.settle_winner_profit = None

        # 精确判定我方(1P)是否获拍，并直接读取我方官方净收益
        if "1P" in loser_seat_pos:
            res.settle_my_won = False
        elif set(loser_seat_pos.keys()) == {"2P", "3P", "4P"}:
            res.settle_my_won = True
        elif banner_won is not None:
            res.settle_my_won = banner_won

        if res.settle_my_won is True:
            res.settle_my_profit = res.settle_winner_profit
        elif res.settle_my_won is False:
            seat_cx, seat_cy = loser_seat_pos.get("1P", (0.256, 0.687))
            best_dist = 999.0
            raw_txt_1p: Optional[str] = None
            raw_val_1p: Optional[int] = None
            raw_bx_1p: Any = None
            for cx, cy, ts, bx in items_pos:
                if abs(cx - seat_cx) <= 0.042 and (seat_cy + 0.012) <= cy <= (seat_cy + 0.062):
                    if ts.upper() in ("1P", "2P", "3P", "4P"):
                        continue
                    sv = self._parse_signed_int_token(ts)
                    if sv is not None:
                        d = abs(cx - seat_cx) + abs(cy - (seat_cy + 0.030))
                        if d < best_dist:
                            best_dist = d
                            raw_txt_1p = ts
                            raw_val_1p = sv
                            raw_bx_1p = bx
            if raw_val_1p is not None and raw_txt_1p is not None:
                v_1p = raw_val_1p
                has_explicit_sign = any(ch in raw_txt_1p for ch in ("+", "-", "−", "—", "＋"))
                # 若 OCR 漏识正负号且数字非零，通过文字像素红绿通道判定符号（红字=亏损负号，绿字=盈利正号）
                if not has_explicit_sign and v_1p > 0 and bgr is not None and raw_bx_1p is not None:
                    xs = raw_bx_1p[:, 0]
                    ys = raw_bx_1p[:, 1]
                    x0 = max(0, int(np.floor(xs.min())) - 2)
                    x1 = min(w, int(np.ceil(xs.max())) + 2)
                    y0 = max(0, int(np.floor(ys.min())) - 2)
                    y1 = min(h, int(np.ceil(ys.max())) + 2)
                    patch = bgr[y0:y1, x0:x1]
                    if patch.size > 0:
                        b_ch = patch[:, :, 0].astype(np.int32)
                        g_ch = patch[:, :, 1].astype(np.int32)
                        r_ch = patch[:, :, 2].astype(np.int32)
                        red_px = int(np.sum((r_ch - g_ch > 35) & (r_ch > 130)))
                        green_px = int(np.sum((g_ch - r_ch > 25) & (g_ch > 130)))
                        if red_px > green_px + 5:
                            v_1p = -abs(v_1p)
                        elif green_px > red_px + 5:
                            v_1p = abs(v_1p)
                # 逻辑兜底校验：对手获拍不亏(winner_profit >= 0)时绝不可能有 25% 溢价分红，未获拍的我方收益必定 <= 0
                if res.settle_winner_profit is not None and res.settle_winner_profit >= 0 and v_1p > 0:
                    v_1p = -v_1p
                res.settle_my_profit = v_1p
