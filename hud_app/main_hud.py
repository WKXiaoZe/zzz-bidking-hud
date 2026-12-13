# -*- coding: utf-8 -*-
"""
绝区零「迷宫诡域：拍卖大亨」外部决策 HUD 悬浮窗、离线模拟试玩台 & 虚拟手柄全自动连刷控制台
安全边界：
- 零进程句柄访问、零内存读取、零全局键盘钩子、零 SendInput 键鼠注入
- 视觉仅使用 PIL.ImageGrab 截取游戏客户区 + 本地 OpenCV / RapidOCR 推理
- 可选全自动连刷模式仅在用户主动开启时通过 ViGEmBus 虚拟 Xbox 360 手柄按真人节拍操作，停止或关闭窗口即刻拔出
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
import os
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageTk

# 开启 Windows Per-Monitor DPI 感知，确保桌面截屏像素坐标 1:1 精确无缩放偏移
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

APP_DIR = Path(__file__).resolve().parent
DATA_ROOT = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from gamepad_auto import (
    AUTO_STAGE_DOWN_S1,
    AUTO_STAGE_DOWN_S2,
    AUTO_STAGE_UP_S2,
    AUTO_STAGE_UP_S3,
    AutoPlayConfig,
    BidKingAutoPilot,
    STAGE_NAMES_CN,
    VirtualPadDriver,
)
from match_logger import LOGS_ROOT, MatchLifecycleLogger
from simulator import BidKingMatchSimulator
from solver import BidKingBayesianSolver, SlotValuation, ValuationReport
from vision_ocr import (
    ALL_IN_ONE_JSON,
    BidKingVisionRecognizer,
    ParsedStatClue,
    RecognizedGridItem,
    ScreenScanResult,
)

# ZZZ 暗金赛博配色主题
BG_ROOT = "#101216"
BG_PANEL = "#181B22"
BG_CARD = "#20242E"
BG_INPUT = "#282D3A"
FG_MAIN = "#ECEFF4"
FG_MUTED = "#9AA3B2"
ACCENT_GOLD = "#F5B400"
ACCENT_GREEN = "#2ECC71"
ACCENT_CYAN = "#00D2D3"
ACCENT_RED = "#FF5252"
ACCENT_PURPLE = "#B366FF"

RARITY_HEX = {
    None: ("#3B404C", "#8E96A8", "未知"),
    "C": ("#1E3F24", "#55D66B", "C·绿"),
    "B": ("#1B3556", "#4DA6FF", "B·蓝"),
    "A": ("#3B2054", "#C266FF", "A·紫"),
    "S": ("#4D3808", "#FFC425", "S·金"),
    "Z": ("#521414", "#FF4D4F", "Z·红"),
}


class ScreenRegionSelector(tk.Toplevel):
    """全屏半透明拖拽框选器（纯 Tkinter 窗口，不接触任何其他进程）"""

    def __init__(self, master: tk.Tk, prompt_text: str, on_selected):
        super().__init__(master)
        self.on_selected = on_selected
        self.withdraw()
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.35)
        self.configure(bg="#000000", cursor="crosshair")

        # 覆盖主屏/虚拟桌面
        user32 = ctypes.windll.user32
        vx = user32.GetSystemMetrics(76)
        vy = user32.GetSystemMetrics(77)
        vw = user32.GetSystemMetrics(78) or self.winfo_screenwidth()
        vh = user32.GetSystemMetrics(79) or self.winfo_screenheight()
        self.origin_x = vx
        self.origin_y = vy
        self.geometry(f"{vw}x{vh}+{vx}+{vy}")

        self.canvas = tk.Canvas(self, bg="#000000", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            vw // 2,
            60,
            text=f"{prompt_text}\n（按住鼠标左键拖拽框选，按 ESC 取消）",
            fill="#FFE066",
            font=("Microsoft YaHei UI", 16, "bold"),
            justify="center",
        )

        self.start_pt: Optional[Tuple[int, int]] = None
        self.rect_id: Optional[int] = None
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Escape>", lambda e: self.destroy())
        self.deiconify()
        self.focus_force()

    def _on_press(self, event):
        self.start_pt = (event.x, event.y)
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#F5B400", width=3
        )

    def _on_drag(self, event):
        if self.start_pt and self.rect_id:
            self.canvas.coords(self.rect_id, self.start_pt[0], self.start_pt[1], event.x, event.y)

    def _on_release(self, event):
        if not self.start_pt:
            self.destroy()
            return
        x0 = min(self.start_pt[0], event.x) + self.origin_x
        y0 = min(self.start_pt[1], event.y) + self.origin_y
        x1 = max(self.start_pt[0], event.x) + self.origin_x
        y1 = max(self.start_pt[1], event.y) + self.origin_y
        self.destroy()
        if (x1 - x0) >= 40 and (y1 - y0) >= 40:
            self.on_selected((int(x0), int(y0), int(x1), int(y1)))


class BidKingApp(tk.Tk):
    def __init__(self, smoke_test: bool = False):
        super().__init__()
        self.smoke_test = smoke_test
        self.title("绝区零 · 拍卖大亨 决策HUD")
        self.configure(bg=BG_ROOT)
        # 根据当前屏幕 DPI 缩放自适应初始窗口尺寸（4K 150% 下既不裁字，又能并排停在 2560x1440 游戏窗口右侧）
        try:
            dpi_scale = max(1.0, float(self.winfo_fpixels("1i")) / 96.0)
        except Exception:
            dpi_scale = 1.0
        scr_w = self.winfo_screenwidth()
        scr_h = self.winfo_screenheight()
        init_w = min(max(1180, int(1180 * min(1.32, dpi_scale * 0.85))), max(960, scr_w - 60))
        init_h = min(max(820, int(840 * min(1.42, dpi_scale * 0.92))), max(700, scr_h - 80))
        self.geometry(f"{init_w}x{init_h}")
        self.minsize(420, 145)

        # 加载核心引擎
        self.recognizer = BidKingVisionRecognizer()
        self.data = self.recognizer.data
        self.solver = BidKingBayesianSolver(self.data)
        self.sim = BidKingMatchSimulator(self.data)
        self.match_logger = MatchLifecycleLogger(persist_disk=(not smoke_test))
        self.calibration = self.recognizer.load_calibration()
        self.auto_config = AutoPlayConfig.load()
        self.autopilot = BidKingAutoPilot(
            self.data,
            config=self.auto_config,
            driver=VirtualPadDriver(dry_run=smoke_test),
        )
        self.protocol("WM_DELETE_WINDOW", self._on_app_close)

        # 图标缩略图缓存
        self._tk_img_cache: Dict[Tuple[str, int, int], ImageTk.PhotoImage] = {}
        self.cat_icon_rel = {c["category_id"]: c["icon_path"] for c in self.data["categories"]}
        self.item_icon_rel = {it["item_id"]: it["icon_path"] for it in self.data["collectibles"]}

        # 运行时状态（默认直接进入实机 HUD 页签，不再默认停在模拟试玩页）
        self.active_mode = tk.StringVar(value="hud")       # hud | sim | codex
        self.topmost_var = tk.BooleanVar(value=True)
        self.alpha_var = tk.DoubleVar(value=0.97)
        self.mini_mode = False
        self.auto_win_var = tk.BooleanVar(value=True)      # 默认全自动锁定《绝区零》游戏窗口，免手动框选
        self.auto_poll_var = tk.BooleanVar(value=True)     # 默认开启自动扫描
        self._poll_job: Optional[str] = None
        self._fast_rescan_job: Optional[str] = None
        self._ocr_busy = False

        # HUD 外部模式当前状态
        self.hud_stage_var = tk.StringVar(value="2 - 新贵场")
        self.capture_passthrough_var = tk.BooleanVar(value=False)
        self.auto_lifecycle_var = tk.BooleanVar(value=True)    # 默认开启精细多锚点自动起止转场（保留开始/结束按钮可随时强制接管）
        self.match_state_var = tk.StringVar(value="🤖 自动转场待命（也可点【▶ 开始新局】）")
        self._pending_settle_scan: Optional[ScreenScanResult] = None
        self._pending_settle_bgr: Optional[np.ndarray] = None
        self.hud_all_shapes_var = tk.BooleanVar(value=False)
        self.hud_opponent_flash_var = tk.BooleanVar(value=False)
        self.hud_my_flash_bid: bool = False
        self.hud_my_leading_final: bool = False
        self.hud_flash_seat: Optional[str] = None
        self.hud_high_bid_var = tk.StringVar(value="0")
        self._pending_hb_spike: Optional[Tuple[int, int]] = None  # (候选尖峰价, 连续命中帧数) 防单帧 OCR 粘字永久毒化单调锁
        self.hud_sunk_var = tk.StringVar(value="0")
        self.hud_flash_var = tk.StringVar(value="0")
        self.hud_ref_min: Optional[int] = None
        self.hud_ref_max: Optional[int] = None
        self.hud_candidate_clues = []
        self.hud_phase: str = "clue_or_unknown"
        self.hud_round_num: Optional[int] = None
        self.hud_opponent_bids: List[int] = []
        self.hud_round_purchased_done: bool = False
        self.hud_my_phase_ready: bool = False
        self.hud_final_grid_frozen: bool = False
        self.hud_grid_items: List[RecognizedGridItem] = []
        self.hud_stat_clues: List[ParsedStatClue] = []
        self.hud_exhausted_categories: set = set()
        self.hud_exhausted_rarities: set = set()
        self.hud_all_items_visible: bool = False
        self.hud_revealed_item_votes: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
        self.hud_revealed_item_locks: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        self.hud_status_text = tk.StringVar(value="🤖 自动转场已就绪：进入对局自动建档，开箱跳完真值自动归档（也可随时点开始/结束按钮）。")

        # 虚拟手柄全自动连刷 UI 变量
        stage_labels = {
            0: "0 - 自动(按余额保守)",
            1: "1 - 大众场",
            2: "2 - 新贵场",
            3: "3 - 富豪场",
        }
        self.auto_stage_var = tk.StringVar(
            value=stage_labels.get(self.auto_config.target_stage_id, "0 - 自动(按余额保守)")
        )
        self.auto_agent_choices = ["沿用大厅当前"] + [
            f"{a['avatar_name_cn']} ({a['skill']['name_cn']})" for a in self.data.get("agents", [])
        ]
        init_agent_lbl = "沿用大厅当前"
        if self.auto_config.target_agent_skill:
            for ch in self.auto_agent_choices:
                if f"({self.auto_config.target_agent_skill})" in ch:
                    init_agent_lbl = ch
                    break
        self.auto_agent_var = tk.StringVar(value=init_agent_lbl)
        self.auto_flash_var = tk.BooleanVar(value=self.auto_config.allow_flash_bid)
        self.auto_settle_skip_var = tk.BooleanVar(value=self.auto_config.auto_settle_skip)
        wh_label_map = {
            "keep_rz_s": "自动留红+金(开图鉴)",
            "keep_z_only": "仅自动留红(Z)",
            "pause_on_rz_s": "出红/金暂停手挑",
            "sell_all": "全卖不带出(刷币)",
        }
        self.auto_warehouse_var = tk.StringVar(
            value=wh_label_map.get(self.auto_config.warehouse_keep_mode, "自动留红+金(开图鉴)")
        )
        style_label_map = {
            "zero_cost": "零成本白嫖吃分红(大众场0亏)",
            "frugal": "精打细算(神线索+稳赚线)",
            "balanced": "均衡博弈(跟至博弈红线)",
        }
        self.auto_style_var = tk.StringVar(
            value=style_label_map.get(self.auto_config.bid_style, "精打细算(神线索+稳赚线)")
        )
        self.auto_max_matches_var = tk.StringVar(value=str(self.auto_config.max_matches))
        self.auto_min_wallet_var = tk.StringVar(value=str(self.auto_config.min_wallet_stop))
        self.auto_status_var = tk.StringVar(value="🎮 手柄自动连刷：待命（默认未挂载虚拟手柄）")

        # 当前选中的盲盒槽位与最新估值报告
        self.selected_slot_idx: Optional[int] = None
        self.current_report: Optional[ValuationReport] = None

        self._setup_styles()
        self._build_ui()
        self.attributes("-topmost", self.topmost_var.get())

        # 预先初始化一局后台模拟数据备用，然后切换到默认的实机 HUD 页签
        self.sim.start_new_match(stage_id=2, avatar_id=1031)
        self._refresh_mode_tabs_ui()
        if not self.smoke_test and self.auto_poll_var.get():
            self.after(800, self._schedule_next_poll)

    def _toggle_capture_passthrough(self) -> None:
        """可选开关：开启后截屏穿透悬浮窗(适合悬浮窗直接盖在盲盒正上方时)；默认关闭以便用户自己截图能截到悬浮窗"""
        if sys.platform != "win32":
            return
        try:
            self.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.winfo_id()) or self.winfo_id()
            flag = 0x00000011 if self.capture_passthrough_var.get() else 0x00000000
            ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, flag)
        except Exception:
            pass

    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=BG_ROOT)
        style.configure("Panel.TFrame", background=BG_PANEL)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure(
            "Treeview",
            background=BG_PANEL,
            foreground=FG_MAIN,
            fieldbackground=BG_PANEL,
            rowheight=26,
            font=("Microsoft YaHei UI", 9),
        )
        style.configure(
            "Treeview.Heading",
            background=BG_CARD,
            foreground=ACCENT_GOLD,
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        style.map("Treeview", background=[("selected", "#364156")])

    def _get_tk_icon(self, rel_path: str, max_w: int, max_h: int) -> Optional[ImageTk.PhotoImage]:
        key = (rel_path, max_w, max_h)
        if key in self._tk_img_cache:
            return self._tk_img_cache[key]
        full_p = DATA_ROOT / rel_path
        if not full_p.exists():
            return None
        try:
            pil = Image.open(full_p).convert("RGBA")
            iw, ih = pil.size
            scale = min(max_w / max(1, iw), max_h / max(1, ih))
            nw, nh = max(8, int(round(iw * scale))), max(8, int(round(ih * scale)))
            pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
            tk_im = ImageTk.PhotoImage(pil)
            self._tk_img_cache[key] = tk_im
            return tk_im
        except Exception:
            return None

    # ==================================================================
    # UI 构建
    # ==================================================================
    def _build_ui(self) -> None:
        # 1) 顶部全局导航与悬浮窗控制条
        self.top_bar = tk.Frame(self, bg="#0B0C10", height=46, padx=10, pady=6)
        self.top_bar.pack(fill="x", side="top")

        tk.Label(
            self.top_bar,
            text="⚡ 拍卖大亨 HUD",
            bg="#0B0C10",
            fg=ACCENT_GOLD,
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(side="left", padx=(0, 12))

        self.mode_btns: Dict[str, tk.Button] = {}
        for m_key, m_lbl in [
            ("hud", "📡 实机HUD"),
            ("logs", "📜 对局日志"),
            ("sim", "🎮 模拟试玩"),
            ("codex", "📖 藏品速查"),
        ]:
            b = tk.Button(
                self.top_bar,
                text=m_lbl,
                command=lambda k=m_key: self.switch_mode(k),
                relief="flat",
                padx=10,
                pady=3,
                cursor="hand2",
                font=("Microsoft YaHei UI", 9, "bold"),
            )
            b.pack(side="left", padx=2)
            self.mode_btns[m_key] = b

        # 右侧置顶、透明度、迷你模式控制
        self.btn_mini = tk.Button(
            self.top_bar,
            text="🗕 切换小浮窗",
            command=self.toggle_mini_mode,
            bg="#124E57",
            fg="#70FFFF",
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.btn_mini.pack(side="right", padx=4)

        alpha_scale = tk.Scale(
            self.top_bar,
            from_=0.55,
            to=1.0,
            resolution=0.05,
            orient="horizontal",
            variable=self.alpha_var,
            command=lambda v: self.attributes("-alpha", float(v)),
            bg="#0B0C10",
            fg=FG_MUTED,
            highlightthickness=0,
            troughcolor=BG_INPUT,
            length=85,
            showvalue=False,
        )
        alpha_scale.pack(side="right", padx=4)
        tk.Label(self.top_bar, text="透明度", bg="#0B0C10", fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="right")

        chk_top = tk.Checkbutton(
            self.top_bar,
            text="📌 窗口置顶",
            variable=self.topmost_var,
            command=lambda: self.attributes("-topmost", self.topmost_var.get()),
            bg="#0B0C10",
            fg=ACCENT_GOLD,
            selectcolor=BG_CARD,
            activebackground="#0B0C10",
            activeforeground=ACCENT_GOLD,
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        chk_top.pack(side="right", padx=8)

        # 2) 迷你悬浮条专属容器（极致紧凑高度 <= 145px，紧贴顶边停在屏幕右上角时绝不遮挡「本局投入」）
        self.mini_frame = tk.Frame(self, bg=BG_PANEL, padx=8, pady=4)
        self.mini_headline_lbl = tk.Label(
            self.mini_frame,
            text="",
            bg=BG_PANEL,
            fg=ACCENT_GOLD,
            font=("Microsoft YaHei UI", 9, "bold"),
            anchor="w",
            justify="left",
            wraplength=640,
        )
        self.mini_headline_lbl.pack(fill="x")
        self.mini_metrics_lbl = tk.Label(
            self.mini_frame,
            text="",
            bg=BG_PANEL,
            fg=FG_MAIN,
            font=("Microsoft YaHei UI", 8),
            anchor="w",
            justify="left",
            wraplength=640,
        )
        self.mini_metrics_lbl.pack(fill="x", pady=(2, 3))

        # 小浮窗第1控制行：自动连刷总开关 + 手动开始/结束 + 当前对局状态 + 展开大面板
        mini_match_row = tk.Frame(self.mini_frame, bg=BG_PANEL)
        mini_match_row.pack(fill="x", pady=(0, 2))
        self.mini_auto_btn = tk.Button(
            mini_match_row,
            text="🎮 开启自动连刷",
            command=self.toggle_auto_pilot,
            bg="#0F5A6E",
            fg="#FFFFFF",
            activebackground="#177892",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=9,
            pady=2,
            cursor="hand2",
            font=("Microsoft YaHei UI", 8, "bold"),
        )
        self.mini_auto_btn.pack(side="left", padx=(0, 5))
        tk.Button(
            mini_match_row,
            text="▶ 新局",
            command=self.on_manual_match_start,
            bg="#1E7E48",
            fg="#FFFFFF",
            activebackground="#279E5B",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(side="left", padx=(0, 4))
        tk.Button(
            mini_match_row,
            text="🏁 结束",
            command=self.on_manual_match_end,
            bg="#9E2A2B",
            fg="#FFFFFF",
            activebackground="#BD3738",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(side="left", padx=(0, 6))
        self.mini_state_lbl = tk.Label(
            mini_match_row,
            textvariable=self.match_state_var,
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8, "bold"),
            anchor="w",
        )
        self.mini_state_lbl.pack(side="left")
        tk.Button(
            mini_match_row, text="🗖 展开大面板", command=self.toggle_mini_mode, bg=BG_INPUT, fg=FG_MAIN, relief="flat", padx=8, pady=2, font=("Microsoft YaHei UI", 8)
        ).pack(side="right")

        # 小浮窗第2控制行：自动连刷实时状态 + 立即识别 + 轮询/穿透开关
        mini_ctrl = tk.Frame(self.mini_frame, bg=BG_PANEL)
        mini_ctrl.pack(fill="x")
        tk.Button(
            mini_ctrl, text="⚡ 识别", command=lambda: self.trigger_hud_capture_once(manual_one_shot=True), bg=ACCENT_GOLD, fg="#111", relief="flat", padx=8, pady=1, font=("Microsoft YaHei UI", 8, "bold")
        ).pack(side="left", padx=(0, 6))
        tk.Checkbutton(
            mini_ctrl, text="自动抓屏", variable=self.auto_poll_var, command=self._toggle_auto_poll, bg=BG_PANEL, fg=ACCENT_CYAN, selectcolor=BG_CARD, font=("Microsoft YaHei UI", 8, "bold")
        ).pack(side="left", padx=(0, 4))
        tk.Checkbutton(
            mini_ctrl, text="防挡穿透", variable=self.capture_passthrough_var, command=self._toggle_capture_passthrough, bg=BG_PANEL, fg=FG_MUTED, selectcolor=BG_CARD, font=("Microsoft YaHei UI", 8)
        ).pack(side="left", padx=(0, 6))
        self.mini_auto_status_lbl = tk.Label(
            mini_ctrl,
            textvariable=self.auto_status_var,
            bg=BG_PANEL,
            fg=ACCENT_CYAN,
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        )
        self.mini_auto_status_lbl.pack(side="left", fill="x", expand=True)

        # 3) 主工作台容器
        self.main_body = tk.Frame(self, bg=BG_ROOT, padx=10, pady=8)
        self.main_body.pack(fill="both", expand=True)

        # 3A) 战斗与估值共享双栏容器 (sim 与 hud 模式共用左侧 12x10 盲盒 + 右上核心估值仪表盘)
        self.workspace_pane = tk.Frame(self.main_body, bg=BG_ROOT)
        self.workspace_pane.pack(fill="both", expand=True)

        # 左侧栏: 12x10 盲盒可视化网格 + 选中槽位透视器
        self.left_col = tk.Frame(self.workspace_pane, bg=BG_PANEL, width=416, padx=10, pady=8)
        self.left_col.pack(side="left", fill="y", padx=(0, 8))
        self.left_col.pack_propagate(False)

        self.grid_title_lbl = tk.Label(
            self.left_col,
            text="📦 12×10 盲盒实时透视网格（点击格子查看候选藏品）",
            bg=BG_PANEL,
            fg=ACCENT_GOLD,
            font=("Microsoft YaHei UI", 10, "bold"),
            anchor="w",
        )
        self.grid_title_lbl.pack(fill="x", pady=(0, 6))

        # 12x10 画布: 每格 32x32 -> 384 x 320
        self.CELL_PX = 32
        self.grid_canvas = tk.Canvas(
            self.left_col,
            width=12 * self.CELL_PX,
            height=10 * self.CELL_PX,
            bg="#0B0D12",
            highlightthickness=1,
            highlightbackground="#363D4E",
            cursor="hand2",
        )
        self.grid_canvas.pack()
        self.grid_canvas.bind("<Button-1>", self._on_grid_canvas_click)

        # 图例说明
        tk.Label(
            self.left_col,
            text="实线框 = 真实占格轮廓已知 ｜ 虚线1×1 = 仅知品质/品类，真实大小未知",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        ).pack(fill="x", pady=(4, 6))

        # 选中槽位候选详情卡
        self.slot_box = tk.Frame(self.left_col, bg=BG_CARD, padx=8, pady=8)
        self.slot_box.pack(fill="both", expand=True)
        self.slot_header_lbl = tk.Label(
            self.slot_box,
            text="🎯 点击上方任意非空格子查看单件估值与候选池",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Microsoft YaHei UI", 9, "bold"),
            anchor="w",
        )
        self.slot_header_lbl.pack(fill="x")
        self.slot_candidates_lbl = tk.Label(
            self.slot_box,
            text="",
            bg=BG_CARD,
            fg=FG_MAIN,
            font=("Microsoft YaHei UI", 9),
            justify="left",
            anchor="nw",
            wraplength=375,
        )
        self.slot_candidates_lbl.pack(fill="both", expand=True, pady=(4, 4))

        # HUD 模式下专属的单格手动修正微调栏
        self.hud_slot_edit_bar = tk.Frame(self.slot_box, bg=BG_CARD)
        tk.Button(
            self.hud_slot_edit_bar, text="➕ 手动新增槽位", command=self._open_manual_slot_dialog, bg=BG_INPUT, fg=FG_MAIN, relief="flat", padx=6, font=("Microsoft YaHei UI", 8)
        ).pack(side="left", padx=2)
        tk.Button(
            self.hud_slot_edit_bar, text="🗑️ 删除选中槽位", command=self._delete_selected_hud_slot, bg=BG_INPUT, fg=ACCENT_RED, relief="flat", padx=6, font=("Microsoft YaHei UI", 8)
        ).pack(side="left", padx=2)
        tk.Button(
            self.hud_slot_edit_bar, text="🧹 清空网格", command=self._clear_hud_grid, bg=BG_INPUT, fg=FG_MUTED, relief="flat", padx=6, font=("Microsoft YaHei UI", 8)
        ).pack(side="right", padx=2)

        # 右侧主栏: 上半部 = 贝叶斯估值与博弈出价决策仪表盘；下半部 = Sim 控制面板 或 HUD 控制面板
        self.right_col = tk.Frame(self.workspace_pane, bg=BG_ROOT)
        self.right_col.pack(side="left", fill="both", expand=True)

        self._build_decision_dashboard(self.right_col)
        self._build_sim_panel(self.right_col)
        self._build_hud_panel(self.right_col)

        # 3B) 355 藏品全量速查表 & 对局日志复盘独立面板
        self._build_codex_panel(self.main_body)
        self._build_logs_panel(self.main_body)

    def _build_decision_dashboard(self, parent: tk.Widget) -> None:
        dash = tk.Frame(parent, bg=BG_PANEL, padx=12, pady=10)
        dash.pack(fill="x", pady=(0, 8))

        # 顶部核心一句话指令横幅（绑定动态宽度自动换行，4K高DPI窄窗口也绝不截字）
        self.banner_frame = tk.Frame(dash, bg="#1F3A2C", padx=10, pady=7)
        self.banner_frame.pack(fill="x", pady=(0, 6))
        self.headline_lbl = tk.Label(
            self.banner_frame,
            text="正在计算估值...",
            bg="#1F3A2C",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 11, "bold"),
            anchor="w",
            justify="left",
            wraplength=680,
        )
        self.headline_lbl.pack(fill="x")
        self.detail_lbl = tk.Label(
            self.banner_frame,
            text="",
            bg="#1F3A2C",
            fg="#DCE4EC",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
            justify="left",
            wraplength=680,
        )
        self.detail_lbl.pack(fill="x", pady=(3, 0))
        self.banner_frame.bind(
            "<Configure>",
            lambda e: (
                self.headline_lbl.config(wraplength=max(260, e.width - 24)),
                self.detail_lbl.config(wraplength=max(260, e.width - 24)),
            ),
        )

        # 4 张核心量化指标卡：采用 2行×2列 宽卡片布局，彻底解决 4K 150% DPI 下单行4卡数字截断问题
        cards_row = tk.Frame(dash, bg=BG_PANEL)
        cards_row.pack(fill="x", pady=(0, 6))
        self.kpi_labels: Dict[str, Tuple[tk.Label, tk.Label]] = {}
        kpi_defs = [
            ("ev", "📦 这箱大概值（平均总价）", ACCENT_GOLD),
            ("ceiling", "🛑 超这价别跟 / 🟢 稳赚买价", ACCENT_GREEN),
            ("range", "📊 正常价值范围（8成落点）", ACCENT_CYAN),
            ("dividend", "🎁 不买白拿分红 / 已花线索费", ACCENT_PURPLE),
        ]
        for idx, (k, title, color) in enumerate(kpi_defs):
            r_i, c_i = idx // 2, idx % 2
            cf = tk.Frame(cards_row, bg=BG_CARD, padx=10, pady=5)
            cf.grid(row=r_i, column=c_i, sticky="nsew", padx=(0 if c_i == 0 else 6, 0), pady=(0 if r_i == 0 else 5, 0))
            cards_row.grid_columnconfigure(c_i, weight=1)
            tk.Label(cf, text=title, bg=BG_CARD, fg=FG_MUTED, font=("Microsoft YaHei UI", 8)).pack(anchor="w")
            v_lbl = tk.Label(cf, text="--", bg=BG_CARD, fg=color, font=("Consolas", 12, "bold"))
            v_lbl.pack(anchor="w", pady=(1, 0))
            sub_lbl = tk.Label(cf, text="--", bg=BG_CARD, fg=FG_MUTED, font=("Microsoft YaHei UI", 8))
            sub_lbl.pack(anchor="w")
            self.kpi_labels[k] = (v_lbl, sub_lbl)

        # 底部辅助提示（自适应换行）
        self.intel_lbl = tk.Label(
            dash,
            text="",
            bg=BG_PANEL,
            fg=FG_MAIN,
            font=("Microsoft YaHei UI", 8),
            justify="left",
            anchor="w",
            wraplength=680,
        )
        self.intel_lbl.pack(fill="x")
        dash.bind("<Configure>", lambda e: self.intel_lbl.config(wraplength=max(260, e.width - 28)))

    # ------------------------------------------------------------------
    # 模式 1: 离线模拟试玩面板
    # ------------------------------------------------------------------
    def _build_sim_panel(self, parent: tk.Widget) -> None:
        self.sim_frame = tk.Frame(parent, bg=BG_PANEL, padx=12, pady=10)

        # 顶部开局配置栏
        cfg_bar = tk.Frame(self.sim_frame, bg=BG_PANEL)
        cfg_bar.pack(fill="x", pady=(0, 8))

        tk.Label(cfg_bar, text="场次:", bg=BG_PANEL, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.sim_stage_cb = ttk.Combobox(
            cfg_bar,
            values=["1 - 大众场 (底价5万/免入场费)", "2 - 新贵场 (底价30万/入场2万)", "3 - 富豪场 (底价100万/入场10万)"],
            state="readonly",
            width=26,
        )
        self.sim_stage_cb.current(1)
        self.sim_stage_cb.pack(side="left", padx=(4, 10))

        tk.Label(cfg_bar, text="执场代理人:", bg=BG_PANEL, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.agent_options = [
            f"{a['avatar_id']} - {a['avatar_name_cn']} ({a['skill']['name_cn']})"
            for a in self.data["agents"]
        ]
        self.sim_agent_cb = ttk.Combobox(cfg_bar, values=self.agent_options, state="readonly", width=24)
        self.sim_agent_cb.current(0)
        self.sim_agent_cb.pack(side="left", padx=(4, 10))

        tk.Button(
            cfg_bar,
            text="🎲 新开一局模拟",
            command=self._start_sim_match_from_ui,
            bg=ACCENT_GOLD,
            fg="#111111",
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left")

        self.sim_wallet_lbl = tk.Label(
            cfg_bar, text="硬币: --", bg=BG_PANEL, fg=ACCENT_GOLD, font=("Microsoft YaHei UI", 10, "bold")
        )
        self.sim_wallet_lbl.pack(side="right")

        # 代理人技能说明与当前阶段流程教学条
        self.sim_guide_lbl = tk.Label(
            self.sim_frame,
            text="",
            bg=BG_CARD,
            fg="#FFE082",
            padx=8,
            pady=6,
            font=("Microsoft YaHei UI", 9),
            justify="left",
            anchor="w",
            wraplength=735,
        )
        self.sim_guide_lbl.pack(fill="x", pady=(0, 8))

        # 动态阶段交互区 (线索选购卡 / 终局竞拍按钮 / 结算复盘卡)
        self.sim_stage_area = tk.Frame(self.sim_frame, bg=BG_PANEL)
        self.sim_stage_area.pack(fill="x", pady=(0, 8))

        # 底部对局实况日志与已获统计线索
        log_frame = tk.Frame(self.sim_frame, bg=BG_CARD, padx=8, pady=6)
        log_frame.pack(fill="both", expand=True)
        tk.Label(
            log_frame, text="📜 对局实况记录 & 已获数字统计线索", bg=BG_CARD, fg=FG_MUTED, font=("Microsoft YaHei UI", 8, "bold"), anchor="w"
        ).pack(fill="x")
        self.sim_log_text = tk.Text(
            log_frame,
            height=8,
            bg="#14171F",
            fg=FG_MAIN,
            relief="flat",
            font=("Microsoft YaHei UI", 9),
            wrap="word",
            padx=6,
            pady=4,
        )
        self.sim_log_text.pack(fill="both", expand=True, pady=(4, 0))

    # ------------------------------------------------------------------
    # 模式 2: 外部实机 HUD 截屏与 OCR 控制面板
    # ------------------------------------------------------------------
    def _build_hud_panel(self, parent: tk.Widget) -> None:
        self.hud_frame = tk.Frame(parent, bg=BG_PANEL, padx=12, pady=10)

        # 第零行：最醒目的手动【▶ 开始新局 / 🏁 结束本局】主控条
        match_bar = tk.Frame(self.hud_frame, bg="#182232", padx=10, pady=7)
        match_bar.pack(fill="x", pady=(0, 8))
        tk.Button(
            match_bar,
            text="▶ 开始新局（清空旧线索并开录）",
            command=self.on_manual_match_start,
            bg="#1E7E48",
            fg="#FFFFFF",
            activebackground="#279E5B",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=5,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))
        tk.Button(
            match_bar,
            text="🏁 结束本局（抓结算真值并归档）",
            command=self.on_manual_match_end,
            bg="#9E2A2B",
            fg="#FFFFFF",
            activebackground="#BD3738",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=5,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left", padx=(0, 10))
        self.hud_state_lbl = tk.Label(
            match_bar,
            textvariable=self.match_state_var,
            bg="#182232",
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 9, "bold"),
            anchor="w",
        )
        self.hud_state_lbl.pack(side="left")
        tk.Checkbutton(
            match_bar,
            text="自动判起止(可选)",
            variable=self.auto_lifecycle_var,
            command=self._on_toggle_auto_lifecycle,
            bg="#182232",
            fg=FG_MUTED,
            selectcolor=BG_CARD,
            activebackground="#182232",
            font=("Microsoft YaHei UI", 8),
        ).pack(side="right")

        # 自动化控制卡片：虚拟 Xbox 360 手柄全自动连刷闭环（大厅匹配 -> 选人 -> 线索/抢拍/终局 -> 结算不带出 -> 下一把）
        auto_box = tk.Frame(self.hud_frame, bg="#16232E", padx=10, pady=8, highlightthickness=1, highlightbackground="#254C66")
        auto_box.pack(fill="x", pady=(0, 8))

        auto_top = tk.Frame(auto_box, bg="#16232E")
        auto_top.pack(fill="x", pady=(0, 6))
        self.btn_toggle_auto = tk.Button(
            auto_top,
            text="🎮 开启虚拟手柄全自动连刷",
            command=self.toggle_auto_pilot,
            bg="#0F6B7A",
            fg="#FFFFFF",
            activebackground="#17879A",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=4,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.btn_toggle_auto.pack(side="left", padx=(0, 10))
        tk.Label(
            auto_top,
            textvariable=self.auto_status_var,
            bg="#16232E",
            fg=ACCENT_CYAN,
            font=("Microsoft YaHei UI", 9, "bold"),
            anchor="w",
        ).pack(side="left", fill="x", expand=True)

        auto_cfg_row = tk.Frame(auto_box, bg="#16232E")
        auto_cfg_row.pack(fill="x")
        tk.Label(auto_cfg_row, text="连刷场次:", bg="#16232E", fg=FG_MUTED, font=("Microsoft YaHei UI", 8)).pack(side="left")
        cb_auto_st = ttk.Combobox(
            auto_cfg_row,
            textvariable=self.auto_stage_var,
            values=["0 - 自动(按余额保守)", "1 - 大众场", "2 - 新贵场", "3 - 富豪场"],
            state="readonly",
            width=18,
        )
        cb_auto_st.pack(side="left", padx=(3, 8))
        cb_auto_st.bind("<<ComboboxSelected>>", lambda e: self._sync_auto_config_from_ui())

        tk.Label(auto_cfg_row, text="代理人:", bg="#16232E", fg=FG_MUTED, font=("Microsoft YaHei UI", 8)).pack(side="left")
        cb_auto_ag = ttk.Combobox(
            auto_cfg_row, textvariable=self.auto_agent_var, values=self.auto_agent_choices, state="readonly", width=15
        )
        cb_auto_ag.pack(side="left", padx=(3, 8))
        cb_auto_ag.bind("<<ComboboxSelected>>", lambda e: self._sync_auto_config_from_ui())

        tk.Label(auto_cfg_row, text="连刷策略:", bg="#16232E", fg=FG_MUTED, font=("Microsoft YaHei UI", 8)).pack(side="left")
        cb_auto_sty = ttk.Combobox(
            auto_cfg_row,
            textvariable=self.auto_style_var,
            values=[
                "零成本白嫖吃分红(大众场0亏)",
                "精打细算(神线索+稳赚线)",
                "均衡博弈(跟至博弈红线)",
            ],
            state="readonly",
            width=23,
        )
        cb_auto_sty.pack(side="left", padx=(3, 8))
        cb_auto_sty.bind("<<ComboboxSelected>>", lambda e: self._sync_auto_config_from_ui())

        tk.Checkbutton(
            auto_cfg_row,
            text="⚡允许提前抢拍",
            variable=self.auto_flash_var,
            command=self._sync_auto_config_from_ui,
            bg="#16232E",
            fg=ACCENT_GOLD,
            selectcolor=BG_CARD,
            activebackground="#16232E",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(side="left", padx=(2, 6))

        tk.Checkbutton(
            auto_cfg_row,
            text="自动过结算/入库",
            variable=self.auto_settle_skip_var,
            command=self._sync_auto_config_from_ui,
            bg="#16232E",
            fg=FG_MAIN,
            selectcolor=BG_CARD,
            activebackground="#16232E",
            font=("Microsoft YaHei UI", 8),
        ).pack(side="left", padx=(0, 6))

        auto_cfg_row2 = tk.Frame(auto_box, bg="#16232E")
        auto_cfg_row2.pack(fill="x", pady=(4, 0))
        tk.Label(auto_cfg_row2, text="仓库策略:", bg="#16232E", fg=ACCENT_GOLD, font=("Microsoft YaHei UI", 8, "bold")).pack(side="left")
        cb_wh = ttk.Combobox(
            auto_cfg_row2,
            textvariable=self.auto_warehouse_var,
            values=["自动留红+金(开图鉴)", "仅自动留红(Z)", "出红/金暂停手挑", "全卖不带出(刷币)"],
            state="readonly",
            width=18,
        )
        cb_wh.pack(side="left", padx=(3, 10))
        cb_wh.bind("<<ComboboxSelected>>", lambda e: self._sync_auto_config_from_ui())

        tk.Label(auto_cfg_row2, text="局数上限(0=无限):", bg="#16232E", fg=FG_MUTED, font=("Microsoft YaHei UI", 8)).pack(side="left")
        ent_mm = tk.Entry(
            auto_cfg_row2, textvariable=self.auto_max_matches_var, width=5, bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN, relief="flat", font=("Consolas", 9)
        )
        ent_mm.pack(side="left", padx=(3, 10))
        ent_mm.bind("<FocusOut>", lambda e: self._sync_auto_config_from_ui())
        ent_mm.bind("<Return>", lambda e: self._sync_auto_config_from_ui())

        tk.Label(auto_cfg_row2, text="余额止损线(硬币, 0=按入场门槛):", bg="#16232E", fg=FG_MUTED, font=("Microsoft YaHei UI", 8)).pack(side="left")
        ent_mw = tk.Entry(
            auto_cfg_row2, textvariable=self.auto_min_wallet_var, width=10, bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN, relief="flat", font=("Consolas", 9)
        )
        ent_mw.pack(side="left", padx=(3, 10))
        ent_mw.bind("<FocusOut>", lambda e: self._sync_auto_config_from_ui())
        ent_mw.bind("<Return>", lambda e: self._sync_auto_config_from_ui())

        tk.Label(
            auto_cfg_row2,
            text=(
                f"保守选场: ≥{AUTO_STAGE_UP_S2 // 10000}万进新贵(<{AUTO_STAGE_DOWN_S1 // 10000}万退)"
                f" · ≥{AUTO_STAGE_UP_S3 // 10000}万进富豪(<{AUTO_STAGE_DOWN_S2 // 10000}万退) ｜ 局内禁B键 · 切出自动暂停"
            ),
            bg="#16232E",
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(side="right")

        # 第一行：纯外部框选校准与截屏触发
        cap_row = tk.Frame(self.hud_frame, bg=BG_PANEL)
        cap_row.pack(fill="x", pady=(0, 8))

        tk.Checkbutton(
            cap_row,
            text="🎯 自动锁定《绝区零》窗口（免框选）",
            variable=self.auto_win_var,
            bg=BG_PANEL,
            fg=ACCENT_GREEN,
            selectcolor=BG_CARD,
            activebackground=BG_PANEL,
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            cap_row,
            text="🔲 手动框选(备用)",
            command=self._calibrate_game_window,
            bg=BG_INPUT,
            fg=FG_MUTED,
            relief="flat",
            padx=8,
            pady=4,
            cursor="hand2",
            font=("Microsoft YaHei UI", 8),
        ).pack(side="left", padx=(0, 6))

        tk.Button(
            cap_row,
            text="⚡ 立即截屏+OCR识别",
            command=lambda: self.trigger_hud_capture_once(manual_one_shot=True),
            bg=ACCENT_GOLD,
            fg="#111111",
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))

        tk.Checkbutton(
            cap_row,
            text="🔄 自动每2秒轮询截屏",
            variable=self.auto_poll_var,
            command=self._toggle_auto_poll,
            bg=BG_PANEL,
            fg=ACCENT_CYAN,
            selectcolor=BG_CARD,
            activebackground=BG_PANEL,
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))

        # 实机图自测菜单按钮
        menubtn = tk.Menubutton(
            cap_row,
            text="📂 载入解包实机图/本地截图测试 ▼",
            bg=BG_CARD,
            fg="#FFE082",
            relief="flat",
            padx=8,
            pady=4,
            font=("Microsoft YaHei UI", 9),
        )
        menu = tk.Menu(menubtn, tearoff=0, bg=BG_CARD, fg=FG_MAIN)
        menu.add_command(
            label="载入官方实机图 1（线索阶段 + 13个混合槽位 + 10万抢拍）",
            command=lambda: self.load_image_into_hud(DATA_ROOT / "assets/tutorials/TutorialZenkov_BidKing_1.png"),
        )
        menu.add_command(
            label="载入官方实机图 4（终局竞拍压暗遮罩 + 510万最高价识别）",
            command=lambda: self.load_image_into_hud(DATA_ROOT / "assets/tutorials/TutorialZenkov_BidKing_4.png"),
        )
        menu.add_separator()
        menu.add_command(label="浏览本地游戏截图 (.png/.jpg)...", command=self._browse_local_screenshot)
        menubtn.config(menu=menu)
        menubtn.pack(side="right")

        # 状态提示条
        tk.Label(
            self.hud_frame,
            textvariable=self.hud_status_text,
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            padx=8,
            pady=4,
            anchor="w",
            font=("Microsoft YaHei UI", 9),
        ).pack(fill="x", pady=(0, 8))

        # 第二行：场次、最高出价、沉没成本、轮廓全显实时参数栏（OCR自动填入，也可随时手改立即重算）
        param_row = tk.Frame(self.hud_frame, bg=BG_CARD, padx=8, pady=8)
        param_row.pack(fill="x", pady=(0, 8))

        tk.Label(param_row, text="场次:", bg=BG_CARD, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        hud_st_cb = ttk.Combobox(
            param_row, textvariable=self.hud_stage_var, values=["1 - 大众场", "2 - 新贵场", "3 - 富豪场"], state="readonly", width=11
        )
        hud_st_cb.pack(side="left", padx=(4, 10))
        hud_st_cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_hud_valuation())

        tk.Label(param_row, text="当前最高报价:", bg=BG_CARD, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        ent_hb = tk.Entry(param_row, textvariable=self.hud_high_bid_var, width=11, bg=BG_INPUT, fg=ACCENT_GOLD, insertbackground=FG_MAIN, relief="flat", font=("Consolas", 10, "bold"))
        ent_hb.pack(side="left", padx=(4, 10))
        ent_hb.bind("<Return>", lambda e: self.refresh_hud_valuation())

        tk.Label(param_row, text="已投入成本:", bg=BG_CARD, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        ent_sk = tk.Entry(param_row, textvariable=self.hud_sunk_var, width=9, bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN, relief="flat", font=("Consolas", 10))
        ent_sk.pack(side="left", padx=(4, 10))
        ent_sk.bind("<Return>", lambda e: self.refresh_hud_valuation())

        tk.Checkbutton(
            param_row,
            text="已全显轮廓",
            variable=self.hud_all_shapes_var,
            command=self.refresh_hud_valuation,
            bg=BG_CARD,
            fg=FG_MAIN,
            selectcolor=BG_INPUT,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=(4, 6))

        tk.Checkbutton(
            param_row,
            text="⚡对手抢拍(防甩锅)",
            variable=self.hud_opponent_flash_var,
            command=self.refresh_hud_valuation,
            bg=BG_CARD,
            fg="#FFB74D",
            selectcolor=BG_INPUT,
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left", padx=(2, 6))

        tk.Button(
            param_row, text="🔄 重算估值", command=self.refresh_hud_valuation, bg=BG_INPUT, fg=ACCENT_GOLD, relief="flat", padx=8, font=("Microsoft YaHei UI", 9, "bold")
        ).pack(side="right")

        # 第三行：统计线索快捷录入与已生效线索列表
        clue_box = tk.Frame(self.hud_frame, bg=BG_CARD, padx=8, pady=8)
        clue_box.pack(fill="both", expand=True)
        top_c = tk.Frame(clue_box, bg=BG_CARD)
        top_c.pack(fill="x")
        tk.Label(
            top_c,
            text="🧾 本局数字统计线索（OCR 自动读取并跨回合保留，开新局自动清空；下方可手动补录）:",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(side="left")
        tk.Button(
            top_c, text="清空线索", command=self._clear_hud_clues, bg=BG_INPUT, fg=FG_MUTED, relief="flat", padx=6, font=("Microsoft YaHei UI", 8)
        ).pack(side="right")

        add_c_row = tk.Frame(clue_box, bg=BG_CARD)
        add_c_row.pack(fill="x", pady=5)
        self.manual_clue_entry = tk.Entry(
            add_c_row, bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN, relief="flat", font=("Microsoft YaHei UI", 9)
        )
        self.manual_clue_entry.pack(side="left", fill="x", expand=True, padx=(0, 6), ipady=3)
        self.manual_clue_entry.bind("<Return>", lambda e: self._add_manual_clue_text())
        tk.Button(
            add_c_row, text="➕ 解析并加入约束", command=self._add_manual_clue_text, bg=ACCENT_CYAN, fg="#111", relief="flat", padx=10, font=("Microsoft YaHei UI", 9, "bold")
        ).pack(side="right")

        self.hud_clues_text = tk.Text(
            clue_box, height=6, bg="#14171F", fg=FG_MAIN, relief="flat", font=("Microsoft YaHei UI", 9), padx=6, pady=4
        )
        self.hud_clues_text.pack(fill="both", expand=True)

    # ------------------------------------------------------------------
    # 模式 3: 355 藏品全量筛选速查表
    # ------------------------------------------------------------------
    def _build_codex_panel(self, parent: tk.Widget) -> None:
        self.codex_frame = tk.Frame(parent, bg=BG_PANEL, padx=12, pady=10)

        f_bar = tk.Frame(self.codex_frame, bg=BG_PANEL)
        f_bar.pack(fill="x", pady=(0, 8))

        tk.Label(f_bar, text="形状(宽x高):", bg=BG_PANEL, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.cx_shape_cb = ttk.Combobox(
            f_bar, values=["全部", "1x1", "2x1", "1x2", "2x2", "3x2", "2x3", "3x3", "4x3", "3x4"], state="readonly", width=8
        )
        self.cx_shape_cb.current(0)
        self.cx_shape_cb.pack(side="left", padx=(4, 10))
        self.cx_shape_cb.bind("<<ComboboxSelected>>", lambda e: self._populate_codex_table())

        tk.Label(f_bar, text="品质:", bg=BG_PANEL, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.cx_rar_cb = ttk.Combobox(f_bar, values=["全部", "Z", "S", "A", "B", "C"], state="readonly", width=7)
        self.cx_rar_cb.current(0)
        self.cx_rar_cb.pack(side="left", padx=(4, 10))
        self.cx_rar_cb.bind("<<ComboboxSelected>>", lambda e: self._populate_codex_table())

        tk.Label(f_bar, text="品类:", bg=BG_PANEL, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        cat_vals = ["全部"] + [c["name_cn"] for c in self.data["categories"]]
        self.cx_cat_cb = ttk.Combobox(f_bar, values=cat_vals, state="readonly", width=11)
        self.cx_cat_cb.current(0)
        self.cx_cat_cb.pack(side="left", padx=(4, 10))
        self.cx_cat_cb.bind("<<ComboboxSelected>>", lambda e: self._populate_codex_table())

        self.cx_carry_only = tk.BooleanVar(value=False)
        tk.Checkbutton(
            f_bar, text="仅看可带入「迷宫诡域」物资(182件)", variable=self.cx_carry_only, command=self._populate_codex_table, bg=BG_PANEL, fg=ACCENT_GOLD, selectcolor=BG_CARD, font=("Microsoft YaHei UI", 9)
        ).pack(side="left", padx=6)

        self.cx_summary_lbl = tk.Label(f_bar, text="", bg=BG_PANEL, fg=ACCENT_CYAN, font=("Microsoft YaHei UI", 9, "bold"))
        self.cx_summary_lbl.pack(side="right")

        cols = ("id", "name", "rarity", "shape", "cells", "category", "value", "vpc", "carry")
        self.codex_tree = ttk.Treeview(self.codex_frame, columns=cols, show="headings")
        headers = [
            ("id", "ID", 80),
            ("name", "藏品名称", 210),
            ("rarity", "品质", 60),
            ("shape", "形状(宽x高)", 85),
            ("cells", "占格", 55),
            ("category", "所属品类", 100),
            ("value", "竞拍估值", 110),
            ("vpc", "单格均价", 100),
            ("carry", "可带入迷宫诡域", 120),
        ]
        for cid, text, w in headers:
            self.codex_tree.heading(cid, text=text)
            self.codex_tree.column(cid, width=w, anchor="center" if cid != "name" else "w")

        vsb = ttk.Scrollbar(self.codex_frame, orient="vertical", command=self.codex_tree.yview)
        self.codex_tree.configure(yscrollcommand=vsb.set)
        self.codex_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self._populate_codex_table()

    def _populate_codex_table(self) -> None:
        for row in self.codex_tree.get_children():
            self.codex_tree.delete(row)
        sh = self.cx_shape_cb.get()
        ra = self.cx_rar_cb.get()
        ca = self.cx_cat_cb.get()
        carry_only = self.cx_carry_only.get()

        filtered = []
        for it in self.data["collectibles"]:
            if sh != "全部" and it["shape_label"] != sh:
                continue
            if ra != "全部" and it["rarity_code"] != ra:
                continue
            if ca != "全部" and it["category_name"] != ca:
                continue
            if carry_only and not it["can_carry_out"]:
                continue
            filtered.append(it)

        filtered.sort(key=lambda x: (-x["value"], x["item_id"]))
        for it in filtered:
            self.codex_tree.insert(
                "",
                "end",
                values=(
                    it["item_id"],
                    it["name_cn"],
                    f"{it['rarity_code']} ({it['rarity_color_cn']})",
                    it["shape_label"],
                    it["cells"],
                    it["category_name"],
                    f"{it['value']:,}",
                    f"{int(round(it['value_per_cell'])):,}",
                    "✅ 可入库带走" if it["can_carry_out"] else "自动折算硬币",
                ),
            )
        if filtered:
            vals = [x["value"] for x in filtered]
            self.cx_summary_lbl.config(
                text=f"命中 {len(filtered)} 件 ｜ 最低 {min(vals):,} ～ 均值 {int(np.mean(vals)):,} ～ 最高 {max(vals):,}"
            )
        else:
            self.cx_summary_lbl.config(text="命中 0 件（该组合在正式服无对应藏品）")

    # ==================================================================
    # 模式切换与迷你悬浮窗
    # ==================================================================
    def _build_logs_panel(self, parent: tk.Widget) -> None:
        self.logs_frame = tk.Frame(parent, bg=BG_PANEL, padx=12, pady=10)
        bar = tk.Frame(self.logs_frame, bg=BG_PANEL)
        bar.pack(fill="x", pady=(0, 8))
        tk.Label(
            bar,
            text=f"📜 实机对局自动复盘日志（路径: {LOGS_ROOT}）",
            bg=BG_PANEL,
            fg=ACCENT_GOLD,
            font=("Microsoft YaHei UI", 10, "bold"),
        ).pack(side="left")
        tk.Button(
            bar,
            text="📂 打开日志文件夹(含关键帧截图)",
            command=lambda: os.startfile(str(LOGS_ROOT)) if os.name == "nt" else None,
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            relief="flat",
            padx=10,
            pady=3,
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="right", padx=4)
        tk.Button(
            bar,
            text="🔄 刷新记录",
            command=self._populate_logs_table,
            bg=BG_INPUT,
            fg=FG_MAIN,
            relief="flat",
            padx=10,
            pady=3,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="right", padx=4)

        summary_bar = tk.Frame(self.logs_frame, bg="#16232E", padx=10, pady=6)
        summary_bar.pack(fill="x", pady=(0, 6))
        self.logs_summary_var = tk.StringVar(value="统计加载中...")
        self.logs_summary_lbl = tk.Label(
            summary_bar,
            textvariable=self.logs_summary_var,
            bg="#16232E",
            fg=ACCENT_CYAN,
            font=("Microsoft YaHei UI", 9, "bold"),
            anchor="w",
        )
        self.logs_summary_lbl.pack(fill="x")

        cols = ("mid", "time", "stage", "ev", "safe", "true_v", "err", "winner", "my_cost", "my_profit", "profit", "clues")
        self.logs_tree = ttk.Treeview(self.logs_frame, columns=cols, show="headings")
        headers = [
            ("mid", "对局编号", 128),
            ("time", "结算时间", 138),
            ("stage", "场次", 58),
            ("ev", "赛前估价", 86),
            ("safe", "稳赚买价", 86),
            ("true_v", "开箱真值", 86),
            ("err", "估价偏差", 70),
            ("winner", "获拍者", 92),
            ("my_cost", "我的投入", 82),
            ("my_profit", "我的净收益", 96),
            ("profit", "获拍者净收益", 96),
            ("clues", "线索", 46),
        ]
        for cid, txt, w in headers:
            self.logs_tree.heading(cid, text=txt)
            self.logs_tree.column(cid, width=w, anchor="center")
        self.logs_tree.tag_configure("my_pos", foreground="#5CE69C")
        self.logs_tree.tag_configure("my_neg", foreground="#FF7A85")
        self.logs_tree.tag_configure("my_zero", foreground=FG_MUTED)
        vsb = ttk.Scrollbar(self.logs_frame, orient="vertical", command=self.logs_tree.yview)
        self.logs_tree.configure(yscrollcommand=vsb.set)
        self.logs_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

    def _populate_logs_table(self) -> None:
        for row in self.logs_tree.get_children():
            self.logs_tree.delete(row)
        all_rows = self.match_logger.load_all_summaries()
        stats = self.match_logger.compute_profit_stats(all_rows)
        if stats["valid_count"] > 0:
            win_rate = stats["won_count"] * 100.0 / stats["valid_count"]
            pos_rate = stats["positive_count"] * 100.0 / stats["valid_count"]
            self.logs_summary_var.set(
                f"我的累计净收益: {stats['total_net']:+,}（有效 {stats['valid_count']} 局 · 场均 {stats['avg_net']:+,}）"
                f" ｜ 今日({stats['today_count']}局): {stats['today_net']:+,}"
                f" ｜ 近{stats['recent10_count']}局: {stats['recent10_net']:+,}"
                f" ｜ 获拍 {stats['won_count']} 局({win_rate:.1f}%) · 盈利局 {stats['positive_count']}/{stats['valid_count']}({pos_rate:.1f}%)"
            )
            self.logs_summary_lbl.config(fg=ACCENT_GREEN if stats["total_net"] >= 0 else ACCENT_RED)
        else:
            self.logs_summary_var.set("暂无带我方净收益的已结算对局记录。")
            self.logs_summary_lbl.config(fg=FG_MUTED)

        for s in reversed(all_rows[-100:]):
            tv = f"{s['true_box_value']:,}" if s.get("true_box_value") is not None else "--"
            pf = f"{s['winner_profit']:+,}" if s.get("winner_profit") is not None else "--"
            er = f"{s['ev_err_pct']:+.1f}%" if s.get("ev_err_pct") is not None else "--"
            my_won = s.get("my_won")
            if my_won is True and s.get("winner_spend") is not None:
                my_cost_str = f"{int(s['winner_spend']):,}"
            elif s.get("entry_fee") is not None or s.get("my_sunk_cost") is not None:
                mc = int(s.get("entry_fee") or 0) + int(s.get("my_sunk_cost") or 0)
                my_cost_str = f"{mc:,}"
            else:
                my_cost_str = "--"
            my_pf = s.get("my_net_profit")
            if my_pf is not None:
                my_pf_i = int(my_pf)
                my_pf_str = f"{my_pf_i:+,}"
                row_tag = "my_pos" if my_pf_i > 0 else ("my_neg" if my_pf_i < 0 else "my_zero")
            else:
                my_pf_str = "--"
                row_tag = "my_zero"
            winner_disp = str(s.get("winner_name", ""))
            if my_won is True and winner_disp and "(我)" not in winner_disp:
                winner_disp = f"{winner_disp}(我)"
            self.logs_tree.insert(
                "",
                "end",
                tags=(row_tag,),
                values=(
                    s.get("match_id", ""),
                    s.get("end_ts", ""),
                    s.get("stage_name", ""),
                    f"{s.get('pre_settle_ev', 0):,}",
                    f"{s.get('pre_settle_safe_bid', 0):,}",
                    tv,
                    er,
                    winner_disp,
                    my_cost_str,
                    my_pf_str,
                    pf,
                    len(s.get("stat_clues") or []),
                ),
            )

    def switch_mode(self, mode: str) -> None:
        self.active_mode.set(mode)
        self.selected_slot_idx = None
        self._refresh_mode_tabs_ui()

    def _refresh_mode_tabs_ui(self) -> None:
        m = self.active_mode.get()
        for k, b in self.mode_btns.items():
            if k == m:
                b.config(bg=ACCENT_GOLD, fg="#111111")
            else:
                b.config(bg=BG_CARD, fg=FG_MAIN)

        self.workspace_pane.pack_forget()
        self.codex_frame.pack_forget()
        self.logs_frame.pack_forget()
        self.sim_frame.pack_forget()
        self.hud_frame.pack_forget()
        self.hud_slot_edit_bar.pack_forget()

        if m == "codex":
            self.codex_frame.pack(fill="both", expand=True)
            return
        if m == "logs":
            self._populate_logs_table()
            self.logs_frame.pack(fill="both", expand=True)
            return

        self.workspace_pane.pack(fill="both", expand=True)
        if m == "sim":
            self.sim_frame.pack(fill="both", expand=True)
            self._sync_sim_ui()
        else:
            self.hud_slot_edit_bar.pack(fill="x", side="bottom", pady=(4, 0))
            self.hud_frame.pack(fill="both", expand=True)
            self.refresh_hud_valuation()

    def toggle_mini_mode(self) -> None:
        self.mini_mode = not self.mini_mode
        if self.mini_mode:
            if self.active_mode.get() != "hud":
                self.switch_mode("hud")
            self.main_body.pack_forget()
            self.top_bar.pack_forget()
            self.mini_frame.pack(fill="both", expand=True)
            self.update_idletasks()
            req_w = max(650, self.mini_frame.winfo_reqwidth() + 14)
            req_h = min(148, max(116, self.mini_frame.winfo_reqheight() + 6))
            x_pos = max(18, self.winfo_screenwidth() - req_w - 14)
            self.geometry(f"{req_w}x{req_h}+{x_pos}+0")
            self.attributes("-topmost", True)
        else:
            self.mini_frame.pack_forget()
            self.top_bar.pack(fill="x", side="top")
            self.main_body.pack(fill="both", expand=True)
            self.geometry("1220x810")
            self.attributes("-topmost", self.topmost_var.get())

    # ==================================================================
    # 共享渲染：12x10 盲盒画布与贝叶斯决策仪表盘
    # ==================================================================
    def _render_12x10_canvas(self, items: List[RecognizedGridItem]) -> None:
        cv = self.grid_canvas
        cv.delete("all")
        cp = self.CELL_PX

        # 绘制底层 12x10 暗格网
        for r in range(10):
            for c in range(12):
                x0, y0 = c * cp, r * cp
                cv.create_rectangle(x0 + 1, y0 + 1, x0 + cp - 1, y0 + cp - 1, fill="#13161F", outline="#1D2230", width=1)

        # 绘制每个槽位
        for gi in items:
            x0 = gi.col * cp + 2
            y0 = gi.row * cp + 2
            x1 = (gi.col + gi.cols_w) * cp - 2
            y1 = (gi.row + gi.rows_h) * cp - 2
            fill_hex, border_hex, _ = RARITY_HEX.get(gi.rarity_code, RARITY_HEX[None])
            is_sel = (self.selected_slot_idx == gi.slot_index)

            dash_pat = () if gi.shape_known else (4, 3)
            bw = 3 if is_sel else 2
            out_color = "#FFFFFF" if is_sel else border_hex
            cv.create_rectangle(x0, y0, x1, y1, fill=fill_hex, outline=out_color, width=bw, dash=dash_pat)

            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2
            box_w = max(12, x1 - x0 - 6)
            box_h = max(12, y1 - y0 - 6)

            if gi.revealed_item_id and gi.revealed_item_id in self.item_icon_rel:
                tk_im = self._get_tk_icon(self.item_icon_rel[gi.revealed_item_id], box_w, box_h)
                if tk_im:
                    cv.create_image(cx, cy, image=tk_im)
            elif gi.category_id and gi.category_id in self.cat_icon_rel:
                tk_cat = self._get_tk_icon(self.cat_icon_rel[gi.category_id], min(22, box_w), min(22, box_h))
                if tk_cat:
                    cv.create_image(cx, cy, image=tk_cat)

            # 右下角极简角标显示已知品质字母
            if gi.rarity_code:
                cv.create_text(
                    x1 - 4,
                    y1 - 3,
                    text=gi.rarity_code,
                    fill=border_hex,
                    anchor="se",
                    font=("Consolas", 8, "bold"),
                )

    def _apply_report_to_dashboard(self, rep: ValuationReport, active_items: List[RecognizedGridItem]) -> None:
        self.current_report = rep
        self._render_12x10_canvas(active_items)

        # 横幅配色
        palette = {
            "leading": ("#133D29", ACCENT_GREEN),
            "strong_bid": ("#153E28", ACCENT_GREEN),
            "cautious_bid": ("#42330D", ACCENT_GOLD),
            "pass_dividend": ("#0E3A42", ACCENT_CYAN),
            "stop_loss": ("#45181C", ACCENT_RED),
            "clue_advice": ("#1F2738", ACCENT_GOLD),
        }
        bg_b, fg_b = palette.get(rep.action_level, ("#1F2738", ACCENT_GOLD))
        self.banner_frame.config(bg=bg_b)
        self.headline_lbl.config(bg=bg_b, fg=fg_b, text=rep.action_headline)
        self.detail_lbl.config(bg=bg_b, text=rep.action_detail)

        # 4 张 KPI 卡
        self.kpi_labels["ev"][0].config(text=f"{rep.ev_total:,}")
        self.kpi_labels["ev"][1].config(
            text=f"已见 {rep.visible_ev_sum:,} + 未揭黑格 {rep.hidden_ev_sum:,}"
        )

        self.kpi_labels["ceiling"][0].config(text=f"红线 {rep.walk_away_ceiling:,}")
        self.kpi_labels["ceiling"][1].config(text=f"≤ {rep.safe_bid_target:,} 闭眼买稳赚")

        self.kpi_labels["range"][0].config(text=f"{rep.p10_total:,} ~ {rep.p90_total:,}")
        if rep.lp_min_total is not None and rep.lp_max_total is not None and rep.lp_relax_level in (0, 1):
            self.kpi_labels["range"][1].config(
                text=f"中位 {rep.p50_total:,} ｜ 数学硬界 {rep.lp_min_total:,}~{rep.lp_max_total:,}"
            )
        else:
            self.kpi_labels["range"][1].config(text=f"最常见中间价: {rep.p50_total:,}")

        self.kpi_labels["dividend"][0].config(text=f"+{rep.expected_pass_dividend:,}")
        self.kpi_labels["dividend"][1].config(text=f"已花门票线索费: {rep.sunk_cost:,}")

        # 底部情报汇总：主题 + 抢拍建议 + 高优线索 + 可带出迷宫诡域高亮
        top_themes = sorted(rep.theme_posterior.items(), key=lambda x: -x[1])[:2]
        theme_str = " / ".join(f"{k} {v*100:.0f}%" for k, v in top_themes)
        carry_str = (
            "、".join(f"{c['slot']}{c['name_cn']}({c['value']:,})" for c in rep.carry_out_highlights[:3])
            if rep.carry_out_highlights
            else "暂未锁定高概率高价值可带出武备/钥匙"
        )
        clue_tip = rep.clue_recommendations[0] if rep.clue_recommendations else ""
        lp_tag = (
            f" ｜ HiGHS硬界 {rep.lp_min_total:,}~{rep.lp_max_total:,}"
            if (rep.lp_min_total is not None and rep.lp_max_total is not None and rep.lp_relax_level in (0, 1))
            else ""
        )
        self.intel_lbl.config(
            text=(
                f"🧭 主题推断：{theme_str} ｜ 占格估计：已见 {rep.known_expected_cells} 格 + 隐藏 {rep.hidden_expected_cells} 格{lp_tag}\n"
                f"💡 线索策略：{clue_tip}\n"
                f"🎒 迷宫诡域可带出重点：{carry_str}"
            )
        )

        # 同步迷你悬浮条（全大白话，且自适应高度绝不裁切按钮）
        hb_str = f"{rep.current_highest_bid:,}" if rep.current_highest_bid > 0 else "尚未进入最终喊价"
        lp_mini = (
            f"（硬界 {rep.lp_min_total // 1000:,}k~{rep.lp_max_total // 1000:,}k）"
            if (rep.lp_min_total is not None and rep.lp_max_total is not None and rep.lp_relax_level in (0, 1))
            else ""
        )
        self.mini_headline_lbl.config(text=rep.action_headline, fg=fg_b)
        self.mini_metrics_lbl.config(
            text=(
                f"📦 估值: {rep.ev_total:,}{lp_mini}  ｜  🟢 稳赚: ≤ {rep.safe_bid_target:,}  ｜  🛑 红线: {rep.walk_away_ceiling:,}\n"
                f"🔨 场上最高喊价: {hb_str}  ｜  🎁 不跟白拿分红: +{rep.expected_pass_dividend:,} (别人买贵系统倒贴你25%)"
            )
        )
        if self.mini_mode:
            self.update_idletasks()
            need_h = min(152, max(118, self.mini_frame.winfo_reqheight() + 8))
            if self.winfo_height() < need_h - 4:
                self.geometry(f"{max(650, self.winfo_width())}x{need_h}")

        # 更新左侧选中槽位面板
        self._update_slot_inspector(rep)

    def _on_grid_canvas_click(self, event) -> None:
        c = event.x // self.CELL_PX
        r = event.y // self.CELL_PX
        items = self._get_current_mode_grid_items()
        hit = None
        for gi in items:
            if gi.row <= r < gi.row + gi.rows_h and gi.col <= c < gi.col + gi.cols_w:
                hit = gi.slot_index
                break
        self.selected_slot_idx = hit
        if self.current_report:
            self._render_12x10_canvas(items)
            self._update_slot_inspector(self.current_report)

    def _get_current_mode_grid_items(self) -> List[RecognizedGridItem]:
        if self.active_mode.get() == "sim":
            vis, _ = self.sim.export_visible_grid_items()
            return vis
        return self.hud_grid_items

    def _update_slot_inspector(self, rep: ValuationReport) -> None:
        if self.selected_slot_idx is None:
            if rep.slot_valuations:
                # 默认展示期望价值最高的槽位
                best_sv = max(rep.slot_valuations, key=lambda x: x.ev)
                self._show_single_slot_sv(best_sv, auto_picked=True)
            else:
                self.slot_header_lbl.config(text="🎯 当前无已揭示槽位")
                self.slot_candidates_lbl.config(text="购买线索或执行截屏识别后，此处展示每个格子的精确候选池与可带出标记。")
            return

        matched = [sv for sv in rep.slot_valuations if sv.slot_index == self.selected_slot_idx]
        if matched:
            self._show_single_slot_sv(matched[0], auto_picked=False)

    def _show_single_slot_sv(self, sv: SlotValuation, auto_picked: bool) -> None:
        prefix = "🔥 全箱最高值槽位" if auto_picked else "🎯 选中槽位"
        rar_txt = sv.rarity_code or "品质未知"
        cat_txt = sv.category_name or "品类未知"
        self.slot_header_lbl.config(
            text=f"{prefix} R{sv.row+1}C{sv.col+1} [{sv.label} · {rar_txt} · {cat_txt}]"
        )
        lines = [
            f"单槽期望: {int(round(sv.ev)):,}  (区间 {sv.min_val:,} ~ {sv.max_val:,}，共 {sv.candidate_count} 种可能)",
            f"可带入迷宫诡域概率: {sv.carry_out_prob*100:.0f}%",
            "Top 候选藏品:",
        ]
        for tc in sv.top_candidates:
            tag = " [🎒可带出]" if tc["can_carry_out"] else ""
            lines.append(
                f" • {tc['prob']*100:4.1f}% | {tc['name_cn']} ({tc['rarity_code']}·{tc['shape_label']}) = {tc['value']:,}{tag}"
            )
        self.slot_candidates_lbl.config(text="\n".join(lines))

    # ==================================================================
    # 模拟试玩交互逻辑
    # ==================================================================
    def _start_sim_match_from_ui(self) -> None:
        st_id = int(self.sim_stage_cb.get().split("-")[0].strip())
        av_id = int(self.sim_agent_cb.get().split("-")[0].strip())
        self.selected_slot_idx = None
        self.sim.start_new_match(stage_id=st_id, avatar_id=av_id)
        if self.active_mode.get() == "sim":
            self._sync_sim_ui()

    def _sync_sim_ui(self) -> None:
        st = self.sim.stages[self.sim.stage_id]
        ag = self.sim.agents[self.sim.player_avatar_id]
        self.sim_wallet_lbl.config(text=f"🪙 持有竞拍硬币: {self.sim.wallet_coins:,}")

        vis_items, all_shapes = self.sim.export_visible_grid_items()
        flash_fee = (
            st["flash_bid_fees_by_round"].get(f"round_{self.sim.round_num}")
            if self.sim.phase == "clue_round"
            else None
        )
        cur_hb = self.sim.highest_bid if self.sim.phase == "final_auction" else 0
        rep = self.solver.evaluate(
            stage_id=self.sim.stage_id,
            grid_items=vis_items,
            stat_clues=self.sim.obtained_stat_clues,
            all_shapes_revealed=all_shapes,
            sunk_cost=self.sim.player_sunk_cost,
            current_highest_bid=cur_hb,
            my_bid=self.sim.player_bid,
            flash_bid_fee=flash_fee,
            round_num=self.sim.round_num if self.sim.round_num in (1, 2, 3, 4) else None,
            opponent_bids=[b.current_bid for b in self.sim.bots if b.current_bid > 0] if self.sim.phase == "final_auction" else None,
            phase="final_auction" if self.sim.phase == "final_auction" else "clue_buy",
        )
        self._apply_report_to_dashboard(rep, vis_items)

        # 教学横幅说明当前怎么玩
        if self.sim.phase == "clue_round":
            self.sim_guide_lbl.config(
                text=(
                    f"【当前：第 {self.sim.round_num}/4 回合 · 情报收集阶段】 代理人 {ag['avatar_name_cn']}（{ag['skill']['full_desc_cn']}）\n"
                    "👉 操作指引：可挑选高性价比个人线索，或竞拍右侧唯一私密高阶线索（对手看不到结果！）；若发现盲盒远超均价，第2~4回合可按「抢拍」直接截胡！"
                )
            )
        elif self.sim.phase == "final_auction":
            self.sim_guide_lbl.config(
                text=(
                    f"【当前：终局盲盒竞拍 · 我方已用 {self.sim.player_bids_used}/5 次出价】\n"
                    "👉 核心博弈法则：看上方 HUD 给出的「博弈停手硬顶」！对手报价低于硬顶就加价赚差价；一旦对手上头报过盲盒期望值，立刻点「放弃跟价」白拿他溢价亏损的 25% 分红！"
                )
            )
        else:
            s = self.sim.settlement_summary
            self.sim_guide_lbl.config(
                text=(
                    f"🏁 【本局开箱复盘】 获胜方：{s.get('winner')} ｜ 盲盒真值：{s.get('true_value', 0):,}（本场隐藏主题：{s.get('theme_category_name')}）"
                    f" ｜ 成交价：{s.get('deal_price', 0):,} ｜ 我方综合净利：{s.get('player_net_profit', 0):+,}"
                )
            )

        # 重建阶段交互卡片
        for child in self.sim_stage_area.winfo_children():
            child.destroy()

        if self.sim.phase == "clue_round":
            self._render_sim_clue_controls()
        elif self.sim.phase == "final_auction":
            self._render_sim_auction_controls()
        else:
            self._render_sim_settlement_controls()

        # 更新日志框
        self.sim_log_text.delete("1.0", "end")
        if self.sim.obtained_stat_clues:
            clue_summary = " 📌 已生效数字线索：" + " ｜ ".join(c.raw_text for c in self.sim.obtained_stat_clues) + "\n" + ("─" * 62) + "\n"
            self.sim_log_text.insert("end", clue_summary)
        for line in reversed(self.sim.event_logs[-18:]):
            self.sim_log_text.insert("end", line + "\n")

    def _render_sim_clue_controls(self) -> None:
        row_cards = tk.Frame(self.sim_stage_area, bg=BG_PANEL)
        row_cards.pack(fill="x", pady=(0, 6))

        # 个人线索卡
        for idx, card in enumerate(self.sim.personal_offers):
            cf = tk.Frame(row_cards, bg=BG_CARD, padx=8, pady=6)
            cf.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 5, 0))
            row_cards.grid_columnconfigure(idx, weight=1)
            cl = card.clue
            stars = "★" * cl["star"]
            tk.Label(cf, text=f"{stars} {cl['name_cn']}", bg=BG_CARD, fg=ACCENT_GOLD, font=("Microsoft YaHei UI", 9, "bold"), anchor="w").pack(fill="x")
            tk.Label(cf, text=cl["preview_desc_cn"], bg=BG_CARD, fg=FG_MUTED, font=("Microsoft YaHei UI", 8), wraplength=165, justify="left", height=2, anchor="nw").pack(fill="x", pady=3)
            btn_txt = "已购入" if card.purchased else (f"免费券购入(余{self.sim.player_free_clues_left})" if self.sim.player_free_clues_left > 0 else f"选购 ({card.price:,})")
            tk.Button(
                cf,
                text=btn_txt,
                state="disabled" if card.purchased else "normal",
                command=lambda i=idx: self._on_sim_buy_personal(i),
                bg=BG_INPUT if card.purchased else "#2D5A3C",
                fg=FG_MAIN,
                relief="flat",
                pady=2,
                font=("Microsoft YaHei UI", 8, "bold"),
            ).pack(fill="x")

        # 高阶竞拍线索卡
        if self.sim.auction_offer:
            ac = self.sim.auction_offer
            col_i = len(self.sim.personal_offers)
            af = tk.Frame(row_cards, bg="#2C2238", padx=8, pady=6, highlightthickness=1, highlightbackground=ACCENT_PURPLE)
            af.grid(row=0, column=col_i, sticky="nsew", padx=(6, 0))
            row_cards.grid_columnconfigure(col_i, weight=1)
            cl = ac.clue
            tk.Label(af, text=f"🔨竞拍 {'★'*cl['star']} {cl['name_cn']}", bg="#2C2238", fg="#E0B0FF", font=("Microsoft YaHei UI", 9, "bold"), anchor="w").pack(fill="x")
            tk.Label(af, text=cl["preview_desc_cn"], bg="#2C2238", fg=FG_MAIN, font=("Microsoft YaHei UI", 8), wraplength=175, justify="left", height=2, anchor="nw").pack(fill="x", pady=3)
            tk.Button(
                af,
                text="已拍下独占" if ac.purchased else f"出价 {ac.price:,} 抢下",
                state="disabled" if ac.purchased else "normal",
                command=self._on_sim_win_auction_clue,
                bg=BG_INPUT if ac.purchased else ACCENT_PURPLE,
                fg="#111" if not ac.purchased else FG_MUTED,
                relief="flat",
                pady=2,
                font=("Microsoft YaHei UI", 8, "bold"),
            ).pack(fill="x")

        # 底部推进回合与抢拍操作条
        act_bar = tk.Frame(self.sim_stage_area, bg=BG_PANEL)
        act_bar.pack(fill="x", pady=(4, 0))

        if self.sim.round_num in (2, 3, 4):
            st = self.sim.stages[self.sim.stage_id]
            ff = st["flash_bid_fees_by_round"][f"round_{self.sim.round_num}"]
            tk.Button(
                act_bar,
                text=f"⚡ 支付 {ff:,} 发起抢拍（尝试底价 {st['starting_bid']:,} 提前锁箱）",
                command=self._on_sim_flash_bid,
                bg="#5C3A10",
                fg=ACCENT_GOLD,
                relief="flat",
                padx=12,
                pady=5,
                font=("Microsoft YaHei UI", 9, "bold"),
            ).pack(side="left")

        nxt_lbl = "🔔 进入终局盲盒竞拍 →" if self.sim.round_num == 4 else f"⏭️ 结束第 {self.sim.round_num} 回合 → 进入第 {self.sim.round_num+1} 回合"
        tk.Button(
            act_bar,
            text=nxt_lbl,
            command=self._on_sim_next_round,
            bg=ACCENT_GOLD,
            fg="#111111",
            relief="flat",
            padx=16,
            pady=5,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="right")

    def _render_sim_auction_controls(self) -> None:
        st = self.sim.stages[self.sim.stage_id]
        board = tk.Frame(self.sim_stage_area, bg=BG_CARD, padx=10, pady=8)
        board.pack(fill="x")

        # 实时 4 人报价榜
        rows = [("🙋 我方", self.sim.player_bid, f"{self.sim.player_bids_used}/5次", self.sim.highest_bidder in ("我方", "player"))]
        for b in self.sim.bots:
            rows.append((f"🤖 {b.name_cn}", b.current_bid, f"{b.bids_used}/5次" + ("·已停手" if b.folded else ""), self.sim.highest_bidder == b.name_cn))
        rows.sort(key=lambda x: -x[1])

        rank_row = tk.Frame(board, bg=BG_CARD)
        rank_row.pack(fill="x", pady=(0, 8))
        for idx, (who, bval, used_s, is_top) in enumerate(rows):
            rf = tk.Frame(rank_row, bg="#362F14" if is_top else BG_INPUT, padx=8, pady=4)
            rf.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 5, 0))
            rank_row.grid_columnconfigure(idx, weight=1)
            tk.Label(rf, text=f"#{idx+1} {who}", bg=rf["bg"], fg=ACCENT_GOLD if is_top else FG_MAIN, font=("Microsoft YaHei UI", 8, "bold"), anchor="w").pack(fill="x")
            tk.Label(rf, text=f"{bval:,} ({used_s})", bg=rf["bg"], fg=FG_MAIN, font=("Consolas", 10, "bold"), anchor="w").pack(fill="x")

        # 加减价与出价/放弃控制行
        ctrl = tk.Frame(board, bg=BG_CARD)
        ctrl.pack(fill="x")
        tk.Label(ctrl, text="拟提交报价:", bg=BG_CARD, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.sim_prop_lbl = tk.Label(ctrl, text=f"{self.sim.proposed_bid:,}", bg=BG_CARD, fg=ACCENT_GOLD, font=("Consolas", 14, "bold"), padx=8)
        self.sim_prop_lbl.pack(side="left")

        for delta in st["bid_adjust_buttons"]:
            sign = "+" if delta > 0 else ""
            tk.Button(
                ctrl,
                text=f"{sign}{delta:,}",
                command=lambda d=delta: self._on_sim_adj_bid(d),
                bg=BG_INPUT,
                fg=FG_MAIN,
                relief="flat",
                padx=8,
                pady=4,
                font=("Consolas", 9, "bold"),
            ).pack(side="left", padx=3)

        tk.Button(
            ctrl,
            text="🛑 放弃加价（坐等分红结算）",
            command=self._on_sim_pass,
            bg="#15434A",
            fg=ACCENT_CYAN,
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="right", padx=(6, 0))

        tk.Button(
            ctrl,
            text=f"🔨 确认出价 ({5 - self.sim.player_bids_used}次剩余)",
            command=self._on_sim_submit_bid,
            bg=ACCENT_GREEN,
            fg="#111111",
            relief="flat",
            padx=14,
            pady=4,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="right")

    def _render_sim_settlement_controls(self) -> None:
        s = self.sim.settlement_summary
        box = tk.Frame(self.sim_stage_area, bg=BG_CARD, padx=12, pady=10)
        box.pack(fill="x")
        carry_names = "、".join(f"{it['name_cn']}({it['rarity_code']}·{it['value']:,})" for it in s.get("top_carry_out", [])) or "无"
        txt = (
            f"📊 结算账单：盲盒真实总价 = {s['true_value']:,} ｜ 最终成交价 = {s['deal_price']:,}（{s['winner']}）\n"
            f"💰 损益拆解：竞拍差价/溢价分红 = {s['player_auction_delta']:+,} ｜ 本局入场与线索沉没成本 = -{s['player_sunk_cost']:,} ｜ 最终净赚 = {s['player_net_profit']:+,}\n"
            f"🎒 箱内可带入「迷宫诡域」仓库物资（共 {s['carry_out_count']} 件，左侧网格已全部开箱揭晓）：{carry_names}"
        )
        tk.Label(box, text=txt, bg=BG_CARD, fg=FG_MAIN, font=("Microsoft YaHei UI", 9), justify="left", anchor="w", wraplength=720).pack(fill="x", pady=(0, 6))
        tk.Button(
            box, text="🎲 再来一局模拟", command=self._start_sim_match_from_ui, bg=ACCENT_GOLD, fg="#111", relief="flat", padx=14, pady=4, font=("Microsoft YaHei UI", 9, "bold")
        ).pack(anchor="e")

    def _on_sim_buy_personal(self, idx: int) -> None:
        ok, msg = self.sim.buy_personal_clue(idx)
        if not ok:
            messagebox.showwarning("提示", msg)
        self._sync_sim_ui()

    def _on_sim_win_auction_clue(self) -> None:
        ok, msg = self.sim.win_auction_clue()
        if not ok:
            messagebox.showwarning("提示", msg)
        self._sync_sim_ui()

    def _on_sim_flash_bid(self) -> None:
        ok, msg = self.sim.trigger_flash_bid()
        if not ok:
            messagebox.showwarning("提示", msg)
        self._sync_sim_ui()

    def _on_sim_next_round(self) -> None:
        self.sim.advance_to_next_round()
        self._sync_sim_ui()

    def _on_sim_adj_bid(self, delta: int) -> None:
        val = self.sim.adjust_proposed_bid(delta)
        self.sim_prop_lbl.config(text=f"{val:,}")

    def _on_sim_submit_bid(self) -> None:
        ok, msg = self.sim.submit_player_bid()
        if not ok:
            messagebox.showwarning("提示", msg)
        self._sync_sim_ui()

    def _on_sim_pass(self) -> None:
        self.sim.pass_and_settle()
        self._sync_sim_ui()

    # ==================================================================
    # 外部实机 HUD 截屏、框选校准与图像识别逻辑
    # ==================================================================
    def _calibrate_game_window(self) -> None:
        def _done(bbox: Tuple[int, int, int, int]):
            self.auto_win_var.set(False)
            self.calibration["mode"] = "window_16_9"
            self.calibration["window_bbox"] = list(bbox)
            self.recognizer.save_calibration(self.calibration)
            self.hud_status_text.set(f"✅ 已切换为手动框选区域 {bbox}！")
            self.trigger_hud_capture_once()

        ScreenRegionSelector(self, "请拖拽框选《绝区零》整个 16:9 游戏画面客户区", _done)

    def _calibrate_grid_only(self) -> None:
        def _done(bbox: Tuple[int, int, int, int]):
            self.calibration["mode"] = "grid_only"
            self.calibration["grid_bbox"] = list(bbox)
            self.recognizer.save_calibration(self.calibration)
            self.hud_status_text.set(f"✅ 已保存 12×10 盲盒网格框 {bbox}，立即执行网格视觉识别！")
            self.trigger_hud_capture_once()

        ScreenRegionSelector(self, "请紧贴边缘拖拽框选左侧 12×10 黑色盲盒网格内框", _done)

    def _toggle_auto_poll(self) -> None:
        if self.auto_poll_var.get():
            self._schedule_next_poll()
        elif self._poll_job is not None:
            self.after_cancel(self._poll_job)
            self._poll_job = None

    def _schedule_next_poll(self) -> None:
        if not self.auto_poll_var.get():
            return
        self.trigger_hud_capture_once()
        # 自动连刷开启时加速至 450ms 实现丝滑闭环响应，普通纯 HUD 模式保持 1200ms 省资源
        interval_ms = 450 if self.autopilot.config.enabled else 1200
        self._poll_job = self.after(interval_ms, self._schedule_next_poll)

    # ------------------------------------------------------------------
    # 虚拟手柄全自动连刷控制与配置同步
    # ------------------------------------------------------------------
    def _on_app_close(self) -> None:
        try:
            self._sync_auto_config_from_ui()
            self.autopilot.shutdown()
        except Exception:
            pass
        self.destroy()

    def _sync_auto_config_from_ui(self) -> None:
        try:
            sid = int(self.auto_stage_var.get().split("-")[0].strip())
            self.auto_config.target_stage_id = sid if sid in (0, 1, 2, 3) else 0
        except Exception:
            self.auto_config.target_stage_id = 0
        ag_sel = self.auto_agent_var.get().strip()
        if ag_sel == "沿用大厅当前" or "(" not in ag_sel:
            self.auto_config.target_agent_skill = ""
        else:
            self.auto_config.target_agent_skill = ag_sel.split("(", 1)[1].rstrip(")").strip()
        self.auto_config.allow_flash_bid = bool(self.auto_flash_var.get())
        self.auto_config.auto_settle_skip = bool(self.auto_settle_skip_var.get())
        wh_txt = self.auto_warehouse_var.get()
        if "仅自动留红" in wh_txt:
            self.auto_config.warehouse_keep_mode = "keep_z_only"
        elif "暂停" in wh_txt:
            self.auto_config.warehouse_keep_mode = "pause_on_rz_s"
        elif "全卖" in wh_txt:
            self.auto_config.warehouse_keep_mode = "sell_all"
        else:
            self.auto_config.warehouse_keep_mode = "keep_rz_s"
        sty_txt = self.auto_style_var.get()
        if "零成本" in sty_txt:
            self.auto_config.bid_style = "zero_cost"
        elif "精打细算" in sty_txt or "稳健" in sty_txt:
            self.auto_config.bid_style = "frugal"
        else:
            self.auto_config.bid_style = "balanced"
        self.auto_config.max_matches = self._parse_safe_int(self.auto_max_matches_var.get())
        self.auto_config.min_wallet_stop = self._parse_safe_int(self.auto_min_wallet_var.get())
        self.auto_config.save()
        if self.active_mode.get() == "hud" and hasattr(self, "hud_clues_text"):
            self.refresh_hud_valuation()

    def _refresh_auto_buttons_ui(self) -> None:
        on = self.autopilot.config.enabled
        self.auto_status_var.set(f"🎮 {self.autopilot.get_status_text()}")
        if hasattr(self, "btn_toggle_auto"):
            if on:
                self.btn_toggle_auto.config(text="⏹ 急停自动连刷（并拔出手柄）", bg="#B8292F", activebackground="#D6363D")
            else:
                self.btn_toggle_auto.config(text="🎮 开启虚拟手柄全自动连刷", bg="#0F6B7A", activebackground="#17879A")
        if hasattr(self, "mini_auto_btn"):
            if on:
                self.mini_auto_btn.config(text="⏹ 急停连刷", bg="#B8292F", activebackground="#D6363D")
            else:
                self.mini_auto_btn.config(text="🎮 开启自动连刷", bg="#0F5A6E", activebackground="#177892")

    def toggle_auto_pilot(self) -> None:
        self._sync_auto_config_from_ui()
        if self.autopilot.config.enabled:
            self.autopilot.stop("用户手动急停")
            self._refresh_auto_buttons_ui()
            return

        # 开启前确保切到实机 HUD 模式、自动锁定绝区零、自动起止转场、开启轮询
        if self.active_mode.get() != "hud":
            self.switch_mode("hud")
        self.auto_win_var.set(True)
        if not self.auto_lifecycle_var.get():
            self.auto_lifecycle_var.set(True)
            self._on_toggle_auto_lifecycle()

        ok, msg = self.autopilot.start()
        self._refresh_auto_buttons_ui()
        if not ok:
            messagebox.showerror("虚拟手柄启动失败", msg)
            return

        if not self.auto_poll_var.get():
            self.auto_poll_var.set(True)
            self._toggle_auto_poll()
        else:
            # 立即重启轮询以切入 450ms 高频闭环节拍
            if self._poll_job is not None:
                self.after_cancel(self._poll_job)
                self._poll_job = None
            self._schedule_next_poll()

    def _schedule_fast_rescan(self, delay_ms: int) -> None:
        """统一去重的快速复扫定时器（兼容有动作后复核与无动作保弹/加时高频盯盘）"""
        if delay_ms <= 0 or not self.autopilot.config.enabled:
            return
        if self._fast_rescan_job is not None:
            try:
                self.after_cancel(self._fast_rescan_job)
            except Exception:
                pass
            self._fast_rescan_job = None

        def _fire() -> None:
            self._fast_rescan_job = None
            if self.autopilot.config.enabled:
                self.trigger_hud_capture_once(manual_one_shot=False)

        self._fast_rescan_job = self.after(max(120, int(delay_ms)), _fire)

    def _dispatch_autopilot(
        self,
        scan: ScreenScanResult,
        report: Optional[ValuationReport],
        allow_unrecorded: bool,
    ) -> None:
        if allow_unrecorded or not self.autopilot.config.enabled:
            return

        def _on_pad_done(ok: bool, info: str, fast_ms: int) -> None:
            self.after(0, self._refresh_auto_buttons_ui)
            if ok and fast_ms > 0 and self.autopilot.config.enabled:
                self.after(0, lambda ms=fast_ms: self._schedule_fast_rescan(ms))

        dec = self.autopilot.step(
            scan,
            report,
            on_action_done=_on_pad_done,
            known_stat_clue_count=len(self.hud_stat_clues),
        )
        if dec is not None and (not dec.actions) and dec.request_fast_rescan_ms > 0:
            self._schedule_fast_rescan(dec.request_fast_rescan_ms)
        self._refresh_auto_buttons_ui()

    def _on_toggle_auto_lifecycle(self) -> None:
        self.match_logger.manual_mode = not self.auto_lifecycle_var.get()
        self._sync_match_state_badge()
        if self.auto_lifecycle_var.get():
            self.hud_status_text.set("🤖 已开启画面锚点自动判起止；你依然可随时点击【▶ 开始新局 / 🏁 结束本局】强制介入。")
        else:
            self.hud_status_text.set("🕹️ 已切回手动按钮控制起止：进第 1 回合点【▶ 开始新局】，开箱完点【🏁 结束本局】。")

    def _sync_match_state_badge(self, custom_text: Optional[str] = None) -> None:
        active = self.match_logger.is_recording_active()
        if custom_text:
            txt = custom_text
        elif active and self.match_logger.current:
            short_id = self.match_logger.current.match_id.split("_", 1)[-1]
            txt = f"🟢 对局记录中 #{short_id}"
        elif self.auto_lifecycle_var.get():
            txt = "🤖 自动判起止待命"
        else:
            txt = "⚪ 待开局（进局点【▶ 开始新局】）"
        self.match_state_var.set(txt)
        fg_c = ACCENT_GREEN if active else (ACCENT_CYAN if self.auto_lifecycle_var.get() else FG_MUTED)
        if hasattr(self, "hud_state_lbl"):
            self.hud_state_lbl.config(fg=fg_c)
        if hasattr(self, "mini_state_lbl"):
            self.mini_state_lbl.config(fg=fg_c)

    def _get_self_hud_screen_rect(self) -> Optional[Tuple[int, int, int, int]]:
        """获取本 HUD 窗口自身在桌面上的精确物理像素矩形，供截屏时原地涂黑剔除，100% 根治自截屏干扰"""
        try:
            if sys.platform == "win32":
                from ctypes import wintypes
                u32 = ctypes.windll.user32
                inner_hwnd = int(self.winfo_id())
                root_hwnd = int(u32.GetAncestor(inner_hwnd, 2)) or inner_hwnd
                rc = wintypes.RECT()
                if u32.GetWindowRect(root_hwnd, ctypes.byref(rc)):
                    if rc.right > rc.left and rc.bottom > rc.top:
                        return (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom))
            x0, y0 = int(self.winfo_rootx()), int(self.winfo_rooty())
            w, h = int(self.winfo_width()), int(self.winfo_height())
            if w > 20 and h > 20:
                return (x0, y0, x0 + w, y0 + h)
        except Exception:
            pass
        return None

    def _grab_current_target_bgr(self, require_foreground: bool) -> Tuple[Optional[np.ndarray], bool, str]:
        """统一抓取当前目标画面，并自动屏蔽本 HUD 自身悬浮窗像素区域"""
        mode = self.calibration.get("mode")
        self_rect = self._get_self_hud_screen_rect()
        if self.auto_win_var.get():
            zzz_bbox, reason = self.recognizer.find_zzz_client_bbox(require_foreground=require_foreground)
            if zzz_bbox is None:
                return None, False, reason
            bgr = self.recognizer.grab_desktop_region(bbox=zzz_bbox, mask_rect_screen=self_rect)
            return bgr, False, f"自动锁定《绝区零》{zzz_bbox[2]-zzz_bbox[0]}x{zzz_bbox[3]-zzz_bbox[1]}"
        if mode == "grid_only" and self.calibration.get("grid_bbox"):
            bbox = tuple(self.calibration["grid_bbox"])
            return self.recognizer.grab_desktop_region(bbox=bbox, mask_rect_screen=self_rect), True, f"桌面盲盒框 {bbox}"
        if mode == "window_16_9" and self.calibration.get("window_bbox"):
            bbox = tuple(self.calibration["window_bbox"])
            return self.recognizer.grab_desktop_region(bbox=bbox, mask_rect_screen=self_rect), False, f"手动窗口 {bbox}"
        return self.recognizer.grab_desktop_region(bbox=None, mask_rect_screen=self_rect), False, "全屏自动定位"

    def on_manual_match_start(self) -> None:
        """用户点击【▶ 开始新局】：100% 清空旧局线索/网格/报价，创建新对局日志并立即抓屏识别"""
        if self.active_mode.get() != "hud":
            self.switch_mode("hud")
        st_id = int(self.hud_stage_var.get().split("-")[0].strip())
        mid = self.match_logger.manual_start_match(
            stage_id=st_id,
            pending_settle_scan=self._pending_settle_scan,
            pending_settle_bgr=self._pending_settle_bgr,
        )
        self._pending_settle_scan = None
        self._pending_settle_bgr = None

        self.hud_stat_clues.clear()
        self._reset_match_visual_locks()
        self.hud_grid_items.clear()
        self.hud_candidate_clues = []
        self.hud_ref_min = None
        self.hud_ref_max = None
        self.hud_high_bid_var.set("0")
        self.hud_sunk_var.set("0")
        self.hud_flash_var.set("0")
        self.hud_all_shapes_var.set(False)
        self.hud_opponent_flash_var.set(False)
        self.hud_my_flash_bid = False
        self.hud_my_leading_final = False
        self.hud_flash_seat = None
        self.hud_phase = "clue_or_unknown"
        self.hud_round_num = None
        self.hud_opponent_bids = []
        self.hud_round_purchased_done = False
        self.hud_my_phase_ready = False
        self.hud_final_grid_frozen = False
        self.autopilot.reset_match_flags()

        self._sync_match_state_badge()
        self.refresh_hud_valuation()
        self.hud_status_text.set(f"🟢 已开启新对局 [{mid}] 并清空旧线索！正在抓取《绝区零》画面...")

        if not self.auto_poll_var.get():
            self.auto_poll_var.set(True)
            self._toggle_auto_poll()
        else:
            self.trigger_hud_capture_once(manual_one_shot=True)

    def on_manual_match_end(self) -> None:
        """用户点击【🏁 结束本局】：立即抓一帧结算画面提取真值，正式归档日志并暂停自动扫描"""
        if self._ocr_busy:
            return
        if self.active_mode.get() != "hud":
            self.switch_mode("hud")

        st_id = int(self.hud_stage_var.get().split("-")[0].strip())
        bgr = None
        try:
            bgr, grid_only, _ = self._grab_current_target_bgr(require_foreground=False)
            if grid_only:
                bgr = None
        except OSError:
            bgr = None

        self._ocr_busy = True
        self.hud_status_text.set("⏳ 正在抓取结算账单并归档本局日志...")

        def _end_worker():
            fresh_scan = None
            try:
                if bgr is not None and bgr.size > 0:
                    fresh_scan = self.recognizer.analyze_full_frame(bgr, run_ocr=True)
            except Exception:
                fresh_scan = None
            self.after(0, lambda: self._finish_manual_match_end(fresh_scan, bgr, st_id))

        threading.Thread(target=_end_worker, daemon=True).start()

    def _finish_manual_match_end(
        self,
        fresh_scan: Optional[ScreenScanResult],
        fresh_bgr: Optional[np.ndarray],
        st_id: int,
    ) -> None:
        self._ocr_busy = False
        use_scan: Optional[ScreenScanResult] = None
        use_bgr: Optional[np.ndarray] = fresh_bgr

        if fresh_scan is not None and fresh_scan.phase == "settlement" and fresh_scan.settle_box_value is not None:
            use_scan = fresh_scan
            use_bgr = fresh_bgr
        elif self._pending_settle_scan is not None and self._pending_settle_scan.settle_box_value is not None:
            use_scan = self._pending_settle_scan
            use_bgr = self._pending_settle_bgr if self._pending_settle_bgr is not None else fresh_bgr
        elif fresh_scan is not None and fresh_scan.phase == "settlement":
            use_scan = fresh_scan
            use_bgr = fresh_bgr

        summary = self.match_logger.manual_end_match(scan=use_scan, bgr_frame=use_bgr, stage_id=st_id)
        self._pending_settle_scan = None
        self._pending_settle_bgr = None
        self._sync_match_state_badge("⚪ 本局已归档（下把点【▶ 开始新局】）")

        tv = summary.get("true_box_value")
        sp = summary.get("winner_spend") or 0
        pf = summary.get("winner_profit") or 0
        wn = summary.get("winner_name") or "手动结束"
        pre_ev = summary.get("pre_settle_ev") or 0
        mid = summary.get("match_id", "")

        if tv is not None:
            err_str = f"（赛前估价 {pre_ev:,}，偏差 {(pre_ev - tv)*100/tv:+.1f}%）" if (tv > 0 and pre_ev > 0) else ""
            head = f"🏁 本局已归档！盲盒真值 {tv:,} ｜ {wn} 花费 {sp:,}（净益 {pf:+,}）"
            sub = f"对局 [{mid}] 已保存至 logs{err_str}。已暂停扫描，进下一把第1回合请点【▶ 开始新局】。"
        else:
            head = f"🏁 本局 [{mid}] 已手动结束并归档（赛前估价 {pre_ev:,}）"
            sub = "当前画面未检测到结算账单数字，已按赛前快照归档。进下一把第1回合请点【▶ 开始新局】。"

        self.banner_frame.config(bg="#1E2B3E")
        self.headline_lbl.config(bg="#1E2B3E", fg=ACCENT_CYAN, text=head)
        self.detail_lbl.config(bg="#1E2B3E", text=sub)
        self.mini_headline_lbl.config(text=head, fg=ACCENT_CYAN)
        self.mini_metrics_lbl.config(text=sub)
        self.hud_status_text.set(f"🏁 对局 [{mid}] 已归档保存！等待下一把点击【▶ 开始新局】。")
        if hasattr(self, "logs_tree"):
            self._populate_logs_table()

    def trigger_hud_capture_once(self, manual_one_shot: bool = False) -> None:
        if self._ocr_busy:
            return
        # 手动起止模式下，若当前未点【▶ 开始新局】，后台2秒轮询自动静默待命（不扫桌面/大厅/QQ）
        if not manual_one_shot and self.match_logger.manual_mode and not self.match_logger.is_recording_active():
            return
        try:
            bgr, grid_only, label_or_reason = self._grab_current_target_bgr(
                require_foreground=(not manual_one_shot)
            )
            if bgr is None:
                if label_or_reason.startswith("background"):
                    self.hud_status_text.set(
                        f"⏸️《绝区零》当前在后台（前台: {label_or_reason[11:-1]}），切回游戏窗口后自动恢复扫描..."
                    )
                else:
                    self.hud_status_text.set("⏸️ 正在等待《绝区零》窗口出现（游戏打开后自动锁定，无需框选）...")
                return
            self._process_bgr_in_thread(
                bgr,
                grid_only=grid_only,
                src_label=label_or_reason,
                allow_unrecorded=manual_one_shot,
            )
        except OSError as exc:
            self.hud_status_text.set(f"⚠️ 桌面截屏暂时不可用（锁屏/UAC保护界面）：{exc}")

    def _browse_local_screenshot(self) -> None:
        fp = filedialog.askopenfilename(
            title="选择绝区零拍卖大亨游戏截图",
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.webp")],
        )
        if fp:
            self.load_image_into_hud(Path(fp))

    def load_image_into_hud(self, img_path: Path) -> None:
        if not img_path.exists():
            messagebox.showerror("文件不存在", str(img_path))
            return
        if self.active_mode.get() != "hud":
            self.switch_mode("hud")
        # 兼容含中文路径读取
        raw_bytes = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if bgr is None:
            messagebox.showerror("读取失败", f"无法解码图像：{img_path}")
            return
        self.hud_final_grid_frozen = False
        self.hud_high_bid_var.set("0")
        self._reset_match_visual_locks()
        self._process_bgr_in_thread(bgr, grid_only=False, src_label=img_path.name, allow_unrecorded=True)

    def _process_bgr_in_thread(
        self, bgr: np.ndarray, grid_only: bool, src_label: str, allow_unrecorded: bool = False
    ) -> None:
        self._ocr_busy = True
        self.hud_status_text.set(f"⏳ 正在识别 [{src_label}] ...")

        def _worker():
            t0 = time.perf_counter()
            try:
                if grid_only:
                    scan = ScreenScanResult(grid_items=self.recognizer.parse_grid_image(bgr))
                else:
                    scan = self.recognizer.analyze_full_frame(bgr, run_ocr=True)
                ms = (time.perf_counter() - t0) * 1000.0
                self.after(
                    0,
                    lambda: self._on_hud_scan_done(
                        scan, src_label, ms, bgr, allow_unrecorded=allow_unrecorded
                    ),
                )
            except Exception as exc:
                self.after(0, lambda: self._on_hud_scan_error(str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_hud_scan_error(self, err: str) -> None:
        self._ocr_busy = False
        self.hud_status_text.set(f"❌ 识别异常：{err}")

    def _on_hud_scan_done(
        self,
        scan: ScreenScanResult,
        src_label: str,
        elapsed_ms: float,
        bgr_frame: Optional[np.ndarray] = None,
        allow_unrecorded: bool = False,
    ) -> None:
        self._ocr_busy = False
        self.selected_slot_idx = None

        # 1) 对局起止状态机优先判定（纯网格框选模式 clue_or_unknown 除外）
        if scan.phase == "transition":
            self.hud_status_text.set(f"⏭️ 跳过回合切换/暗幕过场动画（{elapsed_ms:.0f}ms），保持当前盲盒状态...")
            self._dispatch_autopilot(scan, self.current_report, allow_unrecorded)
            return
        if scan.phase == "flash_confirm":
            self.hud_status_text.set(
                f"⚡ 检测到提前抢拍确认弹窗（费用 {scan.flash_bid_fee or 0:,}，焦点={scan.flash_confirm_focus}），保持当前盲盒状态..."
            )
            self._dispatch_autopilot(scan, self.current_report, allow_unrecorded)
            return
        if scan.phase == "exit_confirm":
            self.hud_status_text.set(
                f"🛡️ 检测到退出确认弹窗（焦点={scan.exit_confirm_focus}），自动取消退出保护对局..."
            )
            self._dispatch_autopilot(scan, self.current_report, allow_unrecorded)
            return
        if scan.phase == "notice_popup":
            self.hud_status_text.set(
                f"⚠️ 检测到提示弹窗（{scan.notice_popup_text or '竞价/系统提示'}），自动确认关闭..."
            )
            self._dispatch_autopilot(scan, self.current_report, allow_unrecorded)
            return
        if scan.phase == "clue_history":
            added_stat = self._merge_stat_clues(scan.stat_clues, allow_override=False)
            prev_cat_n = len(self.hud_exhausted_categories)
            prev_rar_n = len(self.hud_exhausted_rarities)
            self.hud_exhausted_categories.update(scan.exhausted_categories or [])
            self.hud_exhausted_rarities.update(scan.exhausted_rarities or [])
            all_rev_changed = False
            if scan.all_shapes_revealed_clue and not self.hud_all_shapes_var.get():
                self.hud_all_shapes_var.set(True)
                all_rev_changed = True
            if scan.all_rarities_revealed_clue and not self.hud_all_items_visible:
                self.hud_all_items_visible = True
                all_rev_changed = True
            cat_added = len(self.hud_exhausted_categories) - prev_cat_n
            rar_added = len(self.hud_exhausted_rarities) - prev_rar_n
            if added_stat or cat_added or rar_added or all_rev_changed:
                self.refresh_hud_valuation()
            ex_cat_names = [
                self.recognizer.cat_id_to_name.get(c, str(c))
                for c in sorted(self.hud_exhausted_categories)
            ]
            ex_tag = f"，全显品类={'/'.join(ex_cat_names)}" if ex_cat_names else ""
            self.hud_status_text.set(
                f"📋 核验「已有线索」抽屉（{scan.clue_history_tab or 'record'}·{scan.clue_history_row_count}行，{elapsed_ms:.0f}ms）："
                f"补录 +{added_stat} 条统计线索（累计 {len(self.hud_stat_clues)} 条{ex_tag}）"
            )
            self._dispatch_autopilot(scan, self.current_report, allow_unrecorded)
            return
        if scan.phase == "clue_or_unknown":
            life_evt = "in_match"
        else:
            try:
                fb_sid = (
                    self.autopilot.get_effective_stage_id()
                    if self.autopilot.config.enabled
                    else int(self.hud_stage_var.get().split("-")[0].strip())
                )
            except Exception:
                fb_sid = None
            life_evt = self.match_logger.on_frame_scanned(
                scan, bgr_frame=bgr_frame, fallback_stage_id=fb_sid
            )

        if life_evt == "manual_waiting_start":
            if not allow_unrecorded:
                return
            if scan.phase == "settlement":
                tv = scan.settle_box_value or 0
                sp = scan.settle_winner_spend or 0
                pf = scan.settle_winner_profit or 0
                wn = scan.settle_winner_name or "获拍者"
                my_pf = scan.settle_my_profit
                my_tag = f" ｜ 我的净益 {my_pf:+,}" if my_pf is not None else ""
                head = f"📋 单次结算预览：盲盒真值 {tv:,} ｜ {wn} 花费 {sp:,}（净益 {pf:+,}）{my_tag}"
                sub = "当前未处于开局记录中；如需保存至日志可点【🏁 结束本局】，进下一把请点【▶ 开始新局】。"
                self.banner_frame.config(bg="#1E2B3E")
                self.headline_lbl.config(bg="#1E2B3E", fg=ACCENT_CYAN, text=head)
                self.detail_lbl.config(bg="#1E2B3E", text=sub)
                self.mini_headline_lbl.config(text=head, fg=ACCENT_CYAN)
                self.mini_metrics_lbl.config(text=sub)
                return

        if life_evt == "manual_settle_preview":
            tv = scan.settle_box_value
            sp = scan.settle_winner_spend or 0
            pf = scan.settle_winner_profit or 0
            wn = scan.settle_winner_name or "获拍者"
            if tv is not None:
                self._pending_settle_scan = scan
                self._pending_settle_bgr = bgr_frame
                my_pf = scan.settle_my_profit
                my_tag = f" ｜ 我的净益 {my_pf:+,}" if my_pf is not None else ""
                head = f"🏁 已读到结算结果：盲盒真值 {tv:,} ｜ {wn} 花费 {sp:,}（净益 {pf:+,}）{my_tag}"
                sub = "数字已跳完！请点下方红色【🏁 结束本局】按钮正式归档并停止本局扫描。"
            else:
                head = f"⏳ 检测到结算开箱动画中（{wn} 花费 {sp:,}），等盲盒价值跳完后点【🏁 结束本局】"
                sub = "开箱白光扫描期间暂不锁死，跳完点【🏁 结束本局】即可录得准确真值。"
            self.banner_frame.config(bg="#1E2B3E")
            self.headline_lbl.config(bg="#1E2B3E", fg=ACCENT_CYAN, text=head)
            self.detail_lbl.config(bg="#1E2B3E", text=sub)
            self.mini_headline_lbl.config(text=head, fg=ACCENT_CYAN)
            self.mini_metrics_lbl.config(text=sub)
            self.hud_status_text.set("🏁 已检测到结算弹窗，确认数字跳完后请点【🏁 结束本局】归档！")
            self._dispatch_autopilot(scan, self.current_report, allow_unrecorded)
            return

        if life_evt == "lobby_or_idle":
            self.hud_final_grid_frozen = False
            self._reset_match_visual_locks()
            if scan.stage_id in (1, 2, 3):
                names = {1: "1 - 大众场", 2: "2 - 新贵场", 3: "3 - 富豪场"}
                self.hud_stage_var.set(names[scan.stage_id])
            phase_hint = {
                "lobby": f"场次大厅（黄框={scan.lobby_focus_stage}，代理人={scan.lobby_agent_skill or '未识'}，余额={scan.wallet_coins or 0:,}）",
                "role_select": "角色选择界面",
                "matching": "正在匹配排队中",
                "match_ready": f"匹配成功确认弹窗（焦点={scan.match_ready_focus}）",
            }.get(scan.phase, "非对局界面")
            self.hud_status_text.set(f"🏠 检测到 {phase_hint}（{elapsed_ms:.0f}ms），进入第1回合后自动建档。")
            self._dispatch_autopilot(scan, None, allow_unrecorded)
            return

        if life_evt in ("match_settled", "already_settled"):
            self.hud_final_grid_frozen = False
            if life_evt == "already_settled":
                if scan.phase == "warehouse_pick":
                    w_slots = [s for s in (scan.warehouse_slots or []) if not s.empty]
                    z_n = sum(1 for s in w_slots if s.rarity_code == "Z")
                    s_n = sum(1 for s in w_slots if s.rarity_code == "S")
                    c_n = sum(1 for s in w_slots if s.checked)
                    self.hud_status_text.set(
                        f"📦 获拍入库页（{elapsed_ms:.0f}ms）：{len(w_slots)} 件物品（红Z={z_n}, 金S={s_n}, 已勾={c_n}），已存档 99b_WAREHOUSE.jpg"
                    )
                elif scan.phase == "reward_popup":
                    self.hud_status_text.set(f"🪙 检测到「获得竞拍硬币」确认弹窗（{elapsed_ms:.0f}ms），自动按 A 确认返回大厅...")
                self._dispatch_autopilot(scan, self.current_report, allow_unrecorded)
                return
            tv = scan.settle_box_value
            sp = scan.settle_winner_spend or 0
            pf = scan.settle_winner_profit or 0
            wn = scan.settle_winner_name or "获拍者"
            cur_s = self.match_logger.current
            pre_ev = cur_s.pre_settle_ev if cur_s else 0
            if tv is None:
                head = f"⏳ 开箱扫描动画进行中（{wn} 花费 {sp:,}），等待盲盒真值跳完自动落盘..."
                sub = "数字跳动结束后下一帧将自动补全盲盒真值与估价偏差。"
            else:
                err_str = f"（赛前估价 {pre_ev:,}，偏差 {(pre_ev - tv)*100/tv:+.1f}%）" if (tv > 0 and pre_ev > 0) else ""
                my_pf = cur_s.settled_my_profit if (cur_s and cur_s.settled_my_profit is not None) else scan.settle_my_profit
                my_tag = f" ｜ 我的净益 {my_pf:+,}" if my_pf is not None else ""
                head = f"🏁 对局结束已记入日志！盲盒真值 {tv:,} ｜ {wn} 花费 {sp:,}（净益 {pf:+,}）{my_tag}"
                sub = f"本局数据与结算截图已自动保存至 logs 目录{err_str}。点「下一步」开启下局将自动清空旧线索。"
            self.banner_frame.config(bg="#1E2B3E")
            self.headline_lbl.config(bg="#1E2B3E", fg=ACCENT_CYAN, text=head)
            self.detail_lbl.config(bg="#1E2B3E", text=sub)
            self.mini_headline_lbl.config(text=head, fg=ACCENT_CYAN)
            self.mini_metrics_lbl.config(text=sub)
            self.hud_status_text.set(f"🏁 [{src_label}] 检测到结算锚点（BID WON / BID LOST），对局日志已同步！")
            self._dispatch_autopilot(scan, self.current_report, allow_unrecorded)
            return

        if life_evt == "new_match":
            # 检测到新开一局锚点：100% 彻底清空上一局所有残留线索、全显排除、现身记忆锁、网格、参考区间与出价！
            self.hud_stat_clues.clear()
            self._reset_match_visual_locks()
            self.hud_grid_items.clear()
            self.hud_ref_min = None
            self.hud_ref_max = None
            self.hud_high_bid_var.set("0")
            self.hud_sunk_var.set("0")
            self.hud_all_shapes_var.set(False)
            self.hud_opponent_flash_var.set(False)
            self.hud_my_flash_bid = False
            self.hud_my_leading_final = False
            self.hud_flash_seat = None
            self.hud_round_num = None
            self.hud_opponent_bids = []
            self.hud_my_phase_ready = False
            self.hud_final_grid_frozen = False
            self.autopilot.reset_match_flags()

        # 2) 正常对局帧更新网格与数值：
        #    - 线索阶段遇到扫光瞬态特效时保持上一帧防闪烁；
        #    - 进入 final_auction 后盘面在游戏机制上不再新增槽位，首帧干净承接后立即冻结网格与参考区间，
        #      彻底杜绝终局落锤/开箱翻牌白光造成槽位骤变、safe_bid 飙飞或日志估值污染！
        is_final_phase = (scan.phase == "final_auction")
        final_cd = getattr(scan, "countdown_sec", None)
        is_final_unsafe = is_final_phase and (
            bool(scan.grid_animating) or (final_cd is None) or (final_cd <= 2)
        )
        final_grid_updated_now = False
        if life_evt == "new_match":
            self.hud_grid_items = [] if scan.grid_animating else list(scan.grid_items)
            if is_final_phase and self.hud_grid_items:
                self.hud_final_grid_frozen = True
                final_grid_updated_now = True
        elif is_final_phase:
            if not self.hud_final_grid_frozen:
                if not self.hud_grid_items:
                    # 中途开 HUD 或单张终局截图预览：允许读取首个非动画帧
                    if scan.grid_items and not scan.grid_animating:
                        self.hud_grid_items = list(scan.grid_items)
                        self.hud_final_grid_frozen = True
                        final_grid_updated_now = True
                else:
                    # 已有线索阶段稳定盘面：允许首帧干净终局画面（非白光，兼容集中揭示技能导致的新增槽位）刷新一次后冻结
                    prev_n = len(self.hud_grid_items)
                    cur_n = len(scan.grid_items)
                    max_allowed_n = max(prev_n + 14, int(prev_n * 1.8) + 4)
                    if (not is_final_unsafe) and (prev_n <= cur_n <= max_allowed_n):
                        self.hud_grid_items = list(scan.grid_items)
                        final_grid_updated_now = True
                    self.hud_final_grid_frozen = True
        else:
            self.hud_final_grid_frozen = False
            if scan.grid_items and not (scan.grid_animating and self.hud_grid_items):
                self.hud_grid_items = list(scan.grid_items)

        # 局内已现身藏品记忆锁：连续 2 帧或高置信锁定同坐标藏品后，防单帧强流光/呼吸特效改判导致估值跳变
        if self.hud_grid_items and not is_final_unsafe:
            self.hud_grid_items = self._stabilize_revealed_grid_items(self.hud_grid_items)

        # 识别到明确场次指纹（如线索单价1000/3000/6000、拍卖阶梯价、抢拍费、加价档位）时自动同步场次
        if scan.stage_id in (1, 2, 3):
            names = {1: "1 - 大众场", 2: "2 - 新贵场", 3: "3 - 富豪场"}
            self.hud_stage_var.set(names[scan.stage_id])
        cur_st_id = scan.stage_id if scan.stage_id in (1, 2, 3) else self._parse_safe_int(self.hud_stage_var.get().split("-")[0])
        if scan.highest_bid is not None:
            cand_hb = int(scan.highest_bid)
            if is_final_phase and life_evt != "new_match":
                # 双保险：先做官方场次合法格点/上限校验，再做单帧极端尖峰 2 帧复核，严防 92,600,000/11,600,000 单帧粘字永久毒化单调锁！
                if BidKingVisionRecognizer.is_valid_final_bid_amount(cand_hb, cur_st_id, allow_zero=True):
                    prev_hb = self._parse_safe_int(self.hud_high_bid_var.get())
                    if cand_hb > prev_hb:
                        spike_lim = {1: 800_000, 2: 4_500_000, 3: 8_500_000}.get(cur_st_id, 8_500_000)
                        if (cand_hb - prev_hb) > spike_lim:
                            if self._pending_hb_spike is not None and abs(self._pending_hb_spike[0] - cand_hb) <= 1_000_000:
                                streak = self._pending_hb_spike[1] + 1
                            else:
                                streak = 1
                            self._pending_hb_spike = (cand_hb, streak)
                            if streak >= 2:
                                self.hud_high_bid_var.set(str(cand_hb))
                                self._pending_hb_spike = None
                        else:
                            self._pending_hb_spike = None
                            self.hud_high_bid_var.set(str(cand_hb))
                    else:
                        self._pending_hb_spike = None
            else:
                self._pending_hb_spike = None
                if cand_hb == 0 or BidKingVisionRecognizer.is_valid_final_bid_amount(cand_hb, cur_st_id, allow_zero=True):
                    self.hud_high_bid_var.set(str(cand_hb))
        elif scan.phase in ("clue_buy", "clue_public", "clue_auction", "clue_phase"):
            self._pending_hb_spike = None
            self.hud_high_bid_var.set("0")

        if scan.sunk_cost is not None:
            self.hud_sunk_var.set(str(scan.sunk_cost))
        if scan.flash_bid_fee is not None:
            self.hud_flash_var.set(str(scan.flash_bid_fee))
        else:
            self.hud_flash_var.set("0")
        if scan.ref_min_value is not None and scan.ref_max_value is not None:
            if (not is_final_phase) or final_grid_updated_now or (self.hud_ref_min is None):
                self.hud_ref_min = scan.ref_min_value
                self.hud_ref_max = scan.ref_max_value
        self.hud_candidate_clues = scan.candidate_clues
        self.hud_phase = scan.phase
        if scan.round_num in (1, 2, 3, 4):
            self.hud_round_num = scan.round_num
        self.hud_opponent_bids = (
            [
                int(b)
                for b in scan.final_opponent_bids
                if BidKingVisionRecognizer.is_valid_final_bid_amount(int(b), cur_st_id, allow_zero=False)
            ]
            if scan.phase == "final_auction"
            else []
        )
        self.hud_round_purchased_done = scan.round_purchased_done
        self.hud_my_phase_ready = bool(getattr(scan, "my_phase_ready", False))
        self.hud_my_leading_final = bool(scan.my_leading_final)
        if scan.opponent_flash_bid:
            self.hud_opponent_flash_var.set(True)
            self.hud_my_flash_bid = False
            if scan.flash_bidder_seat:
                self.hud_flash_seat = scan.flash_bidder_seat
        elif scan.my_flash_bid:
            self.hud_opponent_flash_var.set(False)
            self.hud_my_flash_bid = True
            self.hud_flash_seat = "1P"

        if not is_final_unsafe:
            self._merge_stat_clues(scan.stat_clues, allow_override=False)
            if scan.exhausted_categories:
                self.hud_exhausted_categories.update(scan.exhausted_categories)
            if scan.exhausted_rarities:
                self.hud_exhausted_rarities.update(scan.exhausted_rarities)
            if scan.all_shapes_revealed_clue and not self.hud_all_shapes_var.get():
                self.hud_all_shapes_var.set(True)
            if scan.all_rarities_revealed_clue:
                self.hud_all_items_visible = True

        self._sync_match_state_badge()
        mid_tag = f"对局 {self.match_logger.current.match_id} · " if self.match_logger.is_recording_active() and self.match_logger.current else "单次预览 · "
        freeze_tag = " [终局盘面已冻结]" if (is_final_phase and self.hud_final_grid_frozen) else ""
        self.hud_status_text.set(
            f"✅ {mid_tag}识别完成（{elapsed_ms:.0f}ms）：{len(self.hud_grid_items)} 个槽位{freeze_tag}，阶段={scan.phase}，本局累计 {len(self.hud_stat_clues)} 条数字线索。"
        )
        self.refresh_hud_valuation()
        if self.current_report is not None:
            self.match_logger.record_valuation_step(
                scan,
                self.current_report,
                bgr_frame=bgr_frame,
                all_stat_clues=self.hud_stat_clues,
                effective_grid_items=self.hud_grid_items,
            )
        self._dispatch_autopilot(scan, self.current_report, allow_unrecorded)

    def _parse_safe_int(self, val_str: str) -> int:
        digits = "".join(ch for ch in val_str if ch.isdigit())
        return int(digits) if digits else 0

    def refresh_hud_valuation(self) -> None:
        st_id = int(self.hud_stage_var.get().split("-")[0].strip())
        hb = self._parse_safe_int(self.hud_high_bid_var.get())
        sunk = self._parse_safe_int(self.hud_sunk_var.get())
        ff = self._parse_safe_int(self.hud_flash_var.get())

        rep = self.solver.evaluate(
            stage_id=st_id,
            grid_items=self.hud_grid_items,
            stat_clues=self.hud_stat_clues,
            all_shapes_revealed=True if self.hud_all_shapes_var.get() else None,
            sunk_cost=sunk,
            current_highest_bid=hb,
            flash_bid_fee=ff if ff > 0 else None,
            ref_min_value=self.hud_ref_min,
            ref_max_value=self.hud_ref_max,
            candidate_clues=self.hud_candidate_clues,
            phase=self.hud_phase,
            round_purchased_done=self.hud_round_purchased_done,
            my_phase_ready=self.hud_my_phase_ready,
            bid_style=self.auto_config.bid_style,
            opponent_flash_bid=self.hud_opponent_flash_var.get(),
            flash_bidder_seat=self.hud_flash_seat,
            my_flash_bid=self.hud_my_flash_bid,
            my_leading_final=self.hud_my_leading_final,
            round_num=self.hud_round_num,
            opponent_bids=self.hud_opponent_bids if self.hud_phase == "final_auction" else None,
            exhausted_categories=sorted(self.hud_exhausted_categories) if self.hud_exhausted_categories else None,
            exhausted_rarities_hidden=sorted(self.hud_exhausted_rarities) if self.hud_exhausted_rarities else None,
            all_items_visible=bool(self.hud_all_items_visible),
        )
        self._apply_report_to_dashboard(rep, self.hud_grid_items)

        # 更新底部线索列表文本（含右侧 3 张候选卡实时点选评分 + 已生效统计线索 + 自动手柄动作日志）
        self.hud_clues_text.delete("1.0", "end")
        if self.autopilot.action_history:
            self.hud_clues_text.insert("end", "🎮 虚拟手柄最近操作记录：\n")
            for act_ln in list(self.autopilot.action_history)[:5]:
                self.hud_clues_text.insert("end", f"  {act_ln}\n")
            self.hud_clues_text.insert("end", "\n")
        if rep.card_advices:
            self.hud_clues_text.insert("end", "🎯 当前画面 3 张候选线索卡性价比评估：\n")
            for ca in rep.card_advices:
                self.hud_clues_text.insert(
                    "end",
                    f"  • {ca.slot_label}｜{ca.star}★ {ca.name_cn}｜按钮价 {ca.button_price:,} vs 估效上限 {ca.fair_value:,} → {ca.verdict_tag}（{ca.reason}）\n",
                )
            self.hud_clues_text.insert("end", "\n")
        if not self.hud_stat_clues:
            self.hud_clues_text.insert("end", "📌 已获统计数字线索：暂无（刷出总账/均价/清点后截屏会自动纳入）。\n")
        else:
            self.hud_clues_text.insert("end", "📌 已获统计数字线索：\n")
            for i, sc in enumerate(self.hud_stat_clues, 1):
                self.hud_clues_text.insert("end", f"  [{i}] ★ {sc.name_cn}：{sc.raw_text}\n")
        if self.hud_exhausted_categories or self.hud_exhausted_rarities:
            ex_parts = []
            if self.hud_exhausted_categories:
                cnames = "、".join(
                    self.recognizer.cat_id_to_name.get(c, str(c))
                    for c in sorted(self.hud_exhausted_categories)
                )
                ex_parts.append(f"品类[{cnames}]")
            if self.hud_exhausted_rarities:
                ex_parts.append(f"品质[{'/'.join(sorted(self.hud_exhausted_rarities))}]")
            self.hud_clues_text.insert("end", f"🧩 已全显排除（隐藏黑格已剔除）：{' + '.join(ex_parts)}\n")
        self.hud_clues_text.insert("end", f"\n⚡ 抢拍评估：{rep.flash_bid_advice}\n")

    def _merge_stat_clues(self, incoming: List[ParsedStatClue], allow_override: bool = False) -> int:
        """
        将新识别/输入的统计线索合并进 self.hud_stat_clues：
        - 确定性全局/分组统计线索（is_single_sample=False，共 36 条）：同 clue_id 唯一，自动以完整数值覆盖 OCR 截断前缀；
        - 随机单件抽样线索（is_single_sample=True，共 3 条）：允许同局多个独立合法值，但自动拦截/覆盖截断前缀残值。
        """
        changed = 0
        for sc in incoming:
            if not sc.is_single_sample:
                match_idx = next(
                    (i for i, old in enumerate(self.hud_stat_clues) if old.clue_id == sc.clue_id),
                    None,
                )
                if match_idx is None:
                    self.hud_stat_clues.append(sc)
                    changed += 1
                    continue
                old = self.hud_stat_clues[match_idx]
                if old.target_value == sc.target_value:
                    # 数值相同但新文本更完整（如补齐句号）可顺带刷新展示文本
                    if BidKingVisionRecognizer._clue_completeness_score(sc) > BidKingVisionRecognizer._clue_completeness_score(old):
                        self.hud_stat_clues[match_idx] = sc
                    continue
                if allow_override:
                    self.hud_stat_clues[match_idx] = sc
                    changed += 1
                elif BidKingVisionRecognizer.is_truncated_number_prefix(old.target_value, sc.target_value):
                    self.hud_stat_clues[match_idx] = sc
                    changed += 1
                elif BidKingVisionRecognizer.is_truncated_number_prefix(sc.target_value, old.target_value):
                    continue
                elif BidKingVisionRecognizer._clue_completeness_score(sc) > BidKingVisionRecognizer._clue_completeness_score(old):
                    self.hud_stat_clues[match_idx] = sc
                    changed += 1
            else:
                same_id_indices = [
                    i for i, old in enumerate(self.hud_stat_clues) if old.clue_id == sc.clue_id
                ]
                if any(self.hud_stat_clues[i].target_value == sc.target_value for i in same_id_indices):
                    continue
                if any(
                    BidKingVisionRecognizer.is_truncated_number_prefix(sc.target_value, self.hud_stat_clues[i].target_value)
                    for i in same_id_indices
                ):
                    continue
                trunc_idx = next(
                    (
                        i
                        for i in same_id_indices
                        if BidKingVisionRecognizer.is_truncated_number_prefix(self.hud_stat_clues[i].target_value, sc.target_value)
                    ),
                    None,
                )
                if trunc_idx is not None:
                    self.hud_stat_clues[trunc_idx] = sc
                    changed += 1
                else:
                    self.hud_stat_clues.append(sc)
                    changed += 1
        return changed

    def _add_manual_clue_text(self) -> None:
        raw = self.manual_clue_entry.get().strip()
        if not raw:
            return
        parsed = self.recognizer.parse_clue_texts([raw])
        if not parsed:
            messagebox.showwarning(
                "未匹配到官方线索模板",
                "未能解析该句，请按游戏原文格式输入，例如：\n• 所有Z级藏品的总数量为 1 件\n• 所有S级藏品的总价值为 3,200,000\n• 珠宝饰品类藏品的平均单件价值为 280,000\n• 所有藏品占格每格的均价为 58,000",
            )
            return
        self._merge_stat_clues(parsed, allow_override=True)
        self.refresh_hud_valuation()

    def _reset_match_visual_locks(self) -> None:
        """清空本局全显品类/品质排除集合及已现身藏品坐标记忆锁（严防跨局残留污染隐藏黑格池！）"""
        self.hud_exhausted_categories.clear()
        self.hud_exhausted_rarities.clear()
        self.hud_all_items_visible = False
        self.hud_revealed_item_votes.clear()
        self.hud_revealed_item_locks.clear()
        self._pending_hb_spike = None

    def _stabilize_revealed_grid_items(self, items: List[RecognizedGridItem]) -> List[RecognizedGridItem]:
        """对完整现身槽位施加局内坐标记忆锁：同一坐标连续 2 帧一致（或单帧置信 >=0.72）后锁死原画身份，免疫动态流光闪瞎"""
        out: List[RecognizedGridItem] = []
        for gi in items:
            if not gi.shape_known or gi.rarity_code is None:
                out.append(gi)
                continue
            key = (gi.row, gi.col, gi.rows_h, gi.cols_w)
            locked = self.hud_revealed_item_locks.get(key)
            if locked is not None and locked["rarity_code"] == gi.rarity_code:
                out.append(
                    replace(
                        gi,
                        revealed_item_id=locked["item_id"],
                        revealed_item_name=locked["name_cn"],
                        revealed_item_value=locked["value"],
                        category_id=locked["category_id"],
                        category_name=locked["category_name"],
                    )
                )
                continue
            if gi.revealed_item_id is not None:
                prev_vote = self.hud_revealed_item_votes.get(key)
                if prev_vote is not None and prev_vote[0] == gi.revealed_item_id:
                    streak = prev_vote[1] + 1
                else:
                    streak = 1
                self.hud_revealed_item_votes[key] = (gi.revealed_item_id, streak)
                if streak >= 2 or float(gi.confidence or 0.0) >= 0.72:
                    self.hud_revealed_item_locks[key] = {
                        "rarity_code": gi.rarity_code,
                        "item_id": gi.revealed_item_id,
                        "name_cn": gi.revealed_item_name,
                        "value": gi.revealed_item_value,
                        "category_id": gi.category_id,
                        "category_name": gi.category_name,
                    }
            out.append(gi)
        return out

    def _clear_hud_clues(self) -> None:
        self.hud_stat_clues.clear()
        self._reset_match_visual_locks()
        self.refresh_hud_valuation()

    def _delete_selected_hud_slot(self) -> None:
        if self.selected_slot_idx is None:
            return
        self.hud_grid_items = [g for g in self.hud_grid_items if g.slot_index != self.selected_slot_idx]
        for idx, g in enumerate(self.hud_grid_items):
            g.slot_index = idx
        self.selected_slot_idx = None
        self.refresh_hud_valuation()

    def _clear_hud_grid(self) -> None:
        self.hud_grid_items.clear()
        self.selected_slot_idx = None
        self.refresh_hud_valuation()

    def _open_manual_slot_dialog(self) -> None:
        dlg = tk.Toplevel(self)
        dlg.title("手动添加盲盒槽位")
        dlg.configure(bg=BG_PANEL, padx=14, pady=12)
        dlg.attributes("-topmost", True)

        fields = {}
        defs = [
            ("行 (1~10):", ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"], 0),
            ("列 (1~12):", ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"], 0),
            ("轮廓形状(宽x高):", ["轮廓未知(虚线1x1)", "1x1", "2x1", "1x2", "2x2", "3x2", "2x3", "3x3", "4x3", "3x4"], 3),
            ("品质颜色:", ["未知(灰)", "C", "B", "A", "S", "Z"], 4),
            ("品类图标:", ["未知"] + [f"{c['category_id']}-{c['name_cn']}" for c in self.data["categories"]], 0),
        ]
        for row_i, (lbl, vals, def_idx) in enumerate(defs):
            tk.Label(dlg, text=lbl, bg=BG_PANEL, fg=FG_MAIN, font=("Microsoft YaHei UI", 9)).grid(row=row_i, column=0, sticky="w", pady=4)
            cb = ttk.Combobox(dlg, values=vals, state="readonly", width=18)
            cb.current(def_idx)
            cb.grid(row=row_i, column=1, padx=8, pady=4)
            fields[row_i] = cb

        def _confirm():
            r = int(fields[0].get()) - 1
            c = int(fields[1].get()) - 1
            sh_txt = fields[2].get()
            if sh_txt.startswith("轮廓未知"):
                sk, cw, rh, sid = False, 1, 1, None
            else:
                sk = True
                cw, rh = map(int, sh_txt.split("x"))
                sid = rh * 10 + cw
            rar_txt = fields[3].get()
            rc = None if rar_txt.startswith("未知") else rar_txt
            cat_txt = fields[4].get()
            if cat_txt == "未知":
                cid, cname = None, None
            else:
                cid = int(cat_txt.split("-")[0])
                cname = cat_txt.split("-")[1]

            self.hud_grid_items.append(
                RecognizedGridItem(
                    slot_index=len(self.hud_grid_items),
                    row=r,
                    col=c,
                    rows_h=rh,
                    cols_w=cw,
                    shape_known=sk,
                    shape_id=sid,
                    rarity_code=rc,
                    category_id=cid,
                    category_name=cname,
                )
            )
            dlg.destroy()
            self.refresh_hud_valuation()

        tk.Button(dlg, text="确认添加", command=_confirm, bg=ACCENT_GOLD, fg="#111", relief="flat", padx=14, pady=4, font=("Microsoft YaHei UI", 9, "bold")).grid(row=5, column=0, columnspan=2, pady=(10, 0))


def main() -> None:
    smoke = "--smoke-test" in sys.argv
    no_uac = "--no-uac" in sys.argv

    # 《绝区零》客户端默认以管理员权限(High Integrity)运行；
    # 根据 Windows UIPI 隔离机制，普通权限窗口无法置顶浮在管理员游戏窗口上方（点进游戏就会被压到游戏底下）。
    # 因此启动时自动请求同等管理员权限，确保小浮窗 100% 稳固浮在游戏画面最顶层。
    if sys.platform == "win32" and not smoke and not no_uac:
        try:
            if not ctypes.windll.shell32.IsUserAnAdmin():
                script_path = str(Path(__file__).resolve())
                params = f'"{script_path}" --no-uac'
                ctypes.windll.shell32.ShellExecuteW(None, "runas", sys.executable, params, str(APP_DIR), 1)
                return
        except Exception:
            pass

    app = BidKingApp(smoke_test=smoke)

    if smoke:
        def _run_full_ui_smoke():
            try:
                app.update_idletasks()
                app.update()
                assert app.current_report is not None and app.current_report.ev_total > 0
                # 测试手动【▶ 开始新局】-> 扫描识别 -> 手工补线索 -> 手动【🏁 结束本局】完整闭环
                app.switch_mode("hud")
                app.match_logger.manual_start_match(stage_id=3)
                app._sync_match_state_badge()
                assert app.match_logger.is_recording_active()
                for tut_name in ("TutorialZenkov_BidKing_1.png", "TutorialZenkov_BidKing_4.png"):
                    tut_path = DATA_ROOT / "assets/tutorials" / tut_name
                    if not tut_path.exists():
                        continue
                    raw_b = np.fromfile(str(tut_path), dtype=np.uint8)
                    bgr_t = cv2.imdecode(raw_b, cv2.IMREAD_COLOR)
                    sc_t = app.recognizer.analyze_full_frame(bgr_t, run_ocr=True)
                    app._on_hud_scan_done(sc_t, tut_name, 88.0)
                    app.update_idletasks()
                    app.update()
                    assert len(app.hud_grid_items) == 13, f"{tut_name} got {len(app.hud_grid_items)} items"
                # 测试手工追加中文统计线索
                app.manual_clue_entry.delete(0, "end")
                app.manual_clue_entry.insert(0, "所有Z级藏品的总价值为 200,000。")
                app._add_manual_clue_text()
                assert len(app.hud_stat_clues) >= 1
                # 测试手动点击结束归档
                app._finish_manual_match_end(None, None, 3)
                assert not app.match_logger.is_recording_active()
                # 测试对局日志页、藏品速查表与迷你悬浮窗切换
                app.switch_mode("logs")
                app.update_idletasks()
                app.switch_mode("codex")
                app.update_idletasks()
                app.switch_mode("hud")
                app.toggle_mini_mode()
                app.update_idletasks()
                app.toggle_mini_mode()
                app.update_idletasks()
                print("UI full smoke test passed: manual_start_end + sim + hud(Tutorial_1 & 4) + stat_clue + logs + codex + mini_mode!")
                app.destroy()
            except Exception:
                import traceback
                traceback.print_exc()
                app.destroy()
                sys.exit(1)

        app.after(200, _run_full_ui_smoke)

    app.mainloop()


if __name__ == "__main__":
    main()
