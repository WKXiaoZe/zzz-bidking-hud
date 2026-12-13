# -*- coding: utf-8 -*-
"""
绝区零「迷宫诡域：拍卖大亨」虚拟 Xbox 360 手柄全自动连刷控制器
架构与安全边界：
- 仅通过已安装的 ViGEmBus 虚拟手柄驱动 (vgamepad) 发送真人随机节拍按键；
- 零进程内存读取、零 SendInput 键鼠注入、零全局钩子；
- 严格遵循“按需插拔”：仅在启用自动连刷时挂载虚拟手柄，停止或退出窗口立即释放拔出，不长期占用 1P；
- 严格禁止在局内发送 B 键，彻底杜绝误触发中途退出对局导致的扣费与暂禁匹配惩罚。
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from solver import ValuationReport, get_clue_surplus_threshold
from vision_ocr import ScreenScanResult

APP_DIR = Path(__file__).resolve().parent
AUTO_CONFIG_JSON = APP_DIR / "auto_config.json"
_VENDOR_ENV = os.environ.get("ZZZ_BIDKING_VENDOR_DIR", "").strip()
VENDOR_DIR = Path(_VENDOR_ENV) if _VENDOR_ENV else (APP_DIR / "_vendor")

# 实测自 3.4 正式服手柄 UI 截图的默认键位映射（可在 auto_config.json 中按需微调）
DEFAULT_KEYMAP: Dict[str, str] = {
    "lobby_match": "START",            # 大厅右下角 ≡ 匹配 (实机确认)
    "lobby_role_select": "Y",          # 大厅右下角 Y 选代理人 (实机确认)
    "match_ready_confirm": "A",        # 匹配成功弹窗 A 确定准备 (实机确认)
    "card_confirm": "A",               # 线索购买/拍卖高亮卡 A 购买/竞价 (实机确认)
    "clue_continue": "X",              # 线索购买/公共线索右下角短按 X 继续 (实机确认)
    "flash_bid_hold": "HOLD:X:920",    # 底部中间长按 X 发起提前竞拍 (实机确认带长按倒三角)
    "flash_confirm_yes": "A",          # 抢拍二次确认弹窗 A 确认 (实机确认)
    "flash_confirm_no": "B",           # 抢拍二次确认弹窗 B 取消
    "final_min_bid": "START",          # 终局拍卖左下角 ≡ 一键最低出价 (实机确认)
    "final_confirm_bid": "X",          # 终局拍卖右下角 X 确认出价 (实机确认)
    "settlement_next": "A",            # 结算账单弹窗跳过/下一步 (待实机微调可改)
    "warehouse_confirm": "X",          # 获拍入库页不带出直接结算 (实机确认)
    "warehouse_popup_yes": "A",        # 入库页二次确认弹窗确认
    "reward_confirm": "A",             # 获拍折算硬币「获得 -> 确认」弹窗确认 (实机确认)
    "notice_confirm": "A",             # 通用提示/竞价过低确认弹窗按 A 关闭
    "clue_history_open": "Y",          # 短按 Y 打开右侧「已有线索 / 线索」抽屉
    "clue_history_close": "B",         # 仅在视觉确凿处于 clue_history 抽屉时按 B 关闭
    "clue_history_prev_tab": "LB",     # 若抽屉落在「表格」页签，按 LB 切回「记录」页签
    "role_select_confirm": "A",        # 选代理人页确认键 (待实机微调可改)
    "role_select_back": "B",           # 选代理人页返回大厅
}

# 官方最低匹配资金门槛 (stages.json)
STAGE_MIN_FUNDS = {1: 0, 2: 500_000, 3: 1_000_000}

# 按余额保守自动选场阈值（带迟滞缓冲带，防止在门槛边缘反复横跳，同时确保进高阶场能打满顶级肥箱终局报价）
# - 大众场 (S1): 0门票 / 盒价20万~40万 -> 余额 < 520万 默认刷大众场；若从新贵场回撤至 < 460万 自动退回
# - 新贵场 (S2): 5万门票 / 盒价50万~500万 -> 余额 >= 520万 升级进入并作为长期主力场；跌破 460万 退回大众场
# - 富豪场 (S3): 10万门票 / 盒价300万~1000万 -> 余额 >= 1,500万 稳健升级进入；跌破 1,350万 自动降回新贵场
AUTO_STAGE_UP_S2 = 5_200_000
AUTO_STAGE_DOWN_S1 = 4_600_000
AUTO_STAGE_UP_S3 = 15_000_000
AUTO_STAGE_DOWN_S2 = 13_500_000
AUTO_STAGE_ALLOW_S3 = True
STAGE_NAMES_CN = {1: "大众场", 2: "新贵场", 3: "富豪场"}


def resolve_conservative_stage(
    wallet_coins: int,
    current_stage: int = 1,
    allow_s3: bool = AUTO_STAGE_ALLOW_S3,
) -> int:
    """根据当前余额与上一锁定场次，做带迟滞缓冲的保守自动选场（≥520万进S2，≥1500万进S3）"""
    cur = current_stage if current_stage in (1, 2, 3) else 1
    if cur == 3:
        if wallet_coins < AUTO_STAGE_DOWN_S1:
            return 1
        if (not allow_s3) or (wallet_coins < AUTO_STAGE_DOWN_S2):
            return 2
        return 3
    if cur == 2:
        if allow_s3 and wallet_coins >= AUTO_STAGE_UP_S3:
            return 3
        if wallet_coins < AUTO_STAGE_DOWN_S1:
            return 1
        return 2
    # cur == 1
    if allow_s3 and wallet_coins >= AUTO_STAGE_UP_S3:
        return 3
    if wallet_coins >= AUTO_STAGE_UP_S2:
        return 2
    return 1


@dataclass
class AutoPlayConfig:
    enabled: bool = False
    target_stage_id: int = 0               # 0=自动(按余额保守选场), 1=大众场, 2=新贵场, 3=富豪场
    target_agent_skill: str = ""           # ""=沿用大厅当前代理人；否则为唯一技能短名(如 "品类揭示")
    allow_flash_bid: bool = True           # 允许在满足高 ROI 且连续2帧稳定确认时自动长按X提前抢拍
    bid_style: str = "frugal"              # "zero_cost"=零成本白嫖吃分红 | "frugal"=精打细算稳赚 | "balanced"=均衡博弈红线
    max_matches: int = 0                   # 0=无限连刷；>0=打满指定局数自动停机
    min_wallet_stop: int = 0               # 0=仅按场次最低匹配门槛；>0=余额低于该值自动停机
    auto_settle_skip: bool = True          # 自动点结算下一步与自动处理获拍入库页
    warehouse_keep_mode: str = "keep_rz_s" # "keep_rz_s"=自动留红+金 | "keep_z_only"=仅留红 | "pause_on_rz_s"=出红金暂停手挑 | "sell_all"=全卖不带出
    audit_clues_before_final: bool = True  # 终局拍卖开局短按 Y 扫一次「已有线索」抽屉兜底补漏并提取全品类约束
    keymap: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_KEYMAP))

    @classmethod
    def load(cls, path: Path = AUTO_CONFIG_JSON) -> "AutoPlayConfig":
        cfg = cls()
        if not path.exists():
            return cfg
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            # 启动始终默认不自动开打，由用户手动开启总开关
            cfg.enabled = False
            cfg.target_stage_id = int(raw.get("target_stage_id", 0))
            if cfg.target_stage_id not in (0, 1, 2, 3):
                cfg.target_stage_id = 0
            cfg.target_agent_skill = str(raw.get("target_agent_skill", ""))
            cfg.allow_flash_bid = bool(raw.get("allow_flash_bid", True))
            raw_style = str(raw.get("bid_style", "frugal"))
            if raw_style == "safe":
                raw_style = "frugal"
            if raw_style not in ("zero_cost", "frugal", "balanced"):
                raw_style = "frugal"
            cfg.bid_style = raw_style
            cfg.max_matches = max(0, int(raw.get("max_matches", 0)))
            cfg.min_wallet_stop = max(0, int(raw.get("min_wallet_stop", 0)))
            cfg.auto_settle_skip = bool(raw.get("auto_settle_skip", True))
            raw_wh = str(raw.get("warehouse_keep_mode", "keep_rz_s"))
            if raw_wh not in ("keep_rz_s", "keep_z_only", "pause_on_rz_s", "sell_all"):
                raw_wh = "keep_rz_s"
            cfg.warehouse_keep_mode = raw_wh
            cfg.audit_clues_before_final = bool(raw.get("audit_clues_before_final", True))
            km = dict(DEFAULT_KEYMAP)
            if isinstance(raw.get("keymap"), dict):
                for k, v in raw["keymap"].items():
                    if k in km and isinstance(v, str) and v.strip():
                        km[k] = v.strip().upper()
            cfg.keymap = km
        except Exception:
            pass
        return cfg

    def save(self, path: Path = AUTO_CONFIG_JSON) -> None:
        data = asdict(self)
        data["enabled"] = False  # 持久化永远以关闭状态落盘，防止下次打开工具就误操游戏
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


class VirtualPadDriver:
    """进程内按需插拔的 ViGEmBus 虚拟 Xbox 360 手柄驱动封装"""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._vg = None
        self._gp = None
        self._btn_map: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._busy = False
        self.recorded_actions: List[List[str]] = []

    def is_connected(self) -> bool:
        return True if self.dry_run else (self._gp is not None)

    def is_busy(self) -> bool:
        return self._busy

    def connect(self) -> Tuple[bool, str]:
        with self._lock:
            if self.dry_run:
                return True, "模拟手柄(dry-run)已就绪"
            if self._gp is not None:
                return True, "虚拟 Xbox 360 手柄已在线"
            try:
                if VENDOR_DIR.exists() and str(VENDOR_DIR) not in sys.path:
                    sys.path.insert(0, str(VENDOR_DIR))
                import vgamepad as vg

                self._vg = vg
                self._btn_map = {
                    "U": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
                    "UP": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
                    "D": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN,
                    "DOWN": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN,
                    "L": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT,
                    "LEFT": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT,
                    "R": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT,
                    "RIGHT": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT,
                    "A": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
                    "B": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
                    "X": vg.XUSB_BUTTON.XUSB_GAMEPAD_X,
                    "Y": vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
                    "LB": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER,
                    "RB": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER,
                    "START": vg.XUSB_BUTTON.XUSB_GAMEPAD_START,
                    "BACK": vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK,
                    "LS": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB,
                    "RS": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_THUMB,
                }
                self._gp = vg.VX360Gamepad()
                time.sleep(0.75)
                return True, "虚拟 Xbox 360 手柄已挂载"
            except Exception as exc:
                self._gp = None
                return False, f"虚拟手柄挂载失败: {exc}"

    def disconnect(self) -> None:
        with self._lock:
            if self._gp is not None:
                try:
                    self._gp.reset()
                    self._gp.update()
                except Exception:
                    pass
                self._gp = None

    def send_actions_async(
        self,
        actions: List[str],
        on_done: Optional[Callable[[bool, str], None]] = None,
        hold_range: Tuple[int, int] = (82, 126),
        gap_range: Tuple[int, int] = (175, 265),
    ) -> bool:
        if not actions or self._busy:
            return False
        if not self.is_connected():
            ok, msg = self.connect()
            if not ok:
                if on_done:
                    on_done(False, msg)
                return False

        self._busy = True

        def _worker() -> None:
            try:
                if self.dry_run:
                    self.recorded_actions.append(list(actions))
                else:
                    self._execute_sync(actions, hold_range=hold_range, gap_range=gap_range)
                if on_done:
                    on_done(True, " ".join(actions))
            except Exception as exc:
                if on_done:
                    on_done(False, str(exc))
            finally:
                self._busy = False

        if self.dry_run:
            _worker()
        else:
            threading.Thread(target=_worker, daemon=True).start()
        return True

    def _execute_sync(
        self,
        actions: List[str],
        hold_range: Tuple[int, int],
        gap_range: Tuple[int, int],
    ) -> None:
        with self._lock:
            gp = self._gp
            if gp is None:
                raise RuntimeError("虚拟手柄已断开")
            for act in actions:
                tok = act.strip().upper()
                if not tok:
                    continue
                if tok.startswith("WAIT:"):
                    ms = int(tok.split(":", 1)[1])
                    time.sleep(max(0.0, ms / 1000.0))
                    continue
                if tok.startswith("HOLD:"):
                    _, bname, ms_s = tok.split(":", 2)
                    btn = self._btn_map[bname]
                    ms = int(ms_s)
                    jitter_ms = random.uniform(-35, 65)
                    gp.press_button(button=btn)
                    gp.update()
                    time.sleep(max(0.15, (ms + jitter_ms) / 1000.0))
                    gp.release_button(button=btn)
                    gp.update()
                    time.sleep(random.uniform(gap_range[0], gap_range[1]) / 1000.0)
                    continue
                if tok in ("LT", "RT"):
                    hold_s = random.uniform(hold_range[0], hold_range[1]) / 1000.0
                    gap_s = random.uniform(gap_range[0], gap_range[1]) / 1000.0
                    if tok == "LT":
                        gp.left_trigger(value=255)
                    else:
                        gp.right_trigger(value=255)
                    gp.update()
                    time.sleep(hold_s)
                    if tok == "LT":
                        gp.left_trigger(value=0)
                    else:
                        gp.right_trigger(value=0)
                    gp.update()
                    time.sleep(gap_s)
                    continue
                if tok in self._btn_map:
                    btn = self._btn_map[tok]
                    hold_s = random.uniform(hold_range[0], hold_range[1]) / 1000.0
                    gap_s = random.uniform(gap_range[0], gap_range[1]) / 1000.0
                    gp.press_button(button=btn)
                    gp.update()
                    time.sleep(hold_s)
                    gp.release_button(button=btn)
                    gp.update()
                    time.sleep(gap_s)
                    continue
                raise ValueError(f"未知手柄指令: {act}")


@dataclass
class AutoDecision:
    actions: List[str] = field(default_factory=list)
    reason: str = ""
    cooldown_sec: float = 0.0
    request_fast_rescan_ms: int = 0
    stop_reason: Optional[str] = None
    fast_input: bool = False


class BidKingAutoPilot:
    """
    拍卖大亨全自动连刷闭环状态机：
    大厅选人/选场次 -> 匹配 -> 匹配成功确认 -> 4回合线索购买/公共线索/线索拍卖/提前抢拍
    -> 终局博弈一键最低出价或停手吃分红 -> 结算账单下一步 -> 获拍不带出结算 -> 回大厅循环
    """

    def __init__(
        self,
        data_bundle: Dict[str, Any],
        config: Optional[AutoPlayConfig] = None,
        driver: Optional[VirtualPadDriver] = None,
    ) -> None:
        self.data = data_bundle
        self.config = config or AutoPlayConfig.load()
        self.driver = driver or VirtualPadDriver(dry_run=False)

        # 建立代理人索引 (skill_name_cn -> agent dict)、统计线索 ID 集合与各场次物理最低盲盒价值索引
        self.stat_clue_ids = {
            int(c["clue_id"])
            for c in self.data.get("clues", [])
            if (c.get("rule_parsed") or {}).get("kind", "").startswith("stat_")
        }
        self.agents_by_skill: Dict[str, Dict[str, Any]] = {}
        for a in self.data.get("agents", []):
            sk = a.get("skill", {}).get("name_cn")
            if sk:
                self.agents_by_skill[sk] = a
        self.stage_hard_mins: Dict[int, int] = {}
        self.stage_bid_steps: Dict[int, Tuple[int, int, int]] = {}  # stage_id -> (dec_abs, small_inc, big_inc)
        for s in self.data.get("stages", []):
            sid = int(s["stage_id"])
            pmins = [int(bp["min_box_value"]) for bp in s.get("box_pools", []) if bp.get("min_box_value")]
            self.stage_hard_mins[sid] = min(pmins) if pmins else int(s.get("starting_bid", 50000))
            btns = s.get("bid_adjust_buttons") or [-20000, 20000, 100000]
            if len(btns) >= 3:
                self.stage_bid_steps[sid] = (abs(int(btns[0])), abs(int(btns[1])), abs(int(btns[2])))
            else:
                inc = int(s.get("min_bid_increment", 20000))
                self.stage_bid_steps[sid] = (inc, inc, inc * 5)

        # 运行时状态机记忆
        self.completed_matches: int = 0
        self._was_in_match: bool = False
        self._last_phase: str = ""
        self._phase_entered_ts: float = 0.0
        self._cooldown_until: float = 0.0
        self._flash_intent_ts: float = 0.0
        self._flash_requested_in_match: bool = False
        self._flash_confirm_streak: int = 0
        self._last_eval_ev: Optional[int] = None
        self._role_select_steps: int = 0
        self._warehouse_retry_idx: int = 0
        self._warehouse_toggle_tries: Dict[int, int] = {}
        self._warehouse_step_count: int = 0
        self._warehouse_scroll_probes: int = 0
        self._notice_retry_count: int = 0
        self._transition_probe_count: int = 0
        self._final_zero_since: Optional[float] = None
        self._final_zero_probe_count: int = 0
        self._final_no_my_bid_since: Optional[float] = None
        self._last_final_bid_seen: Optional[int] = None
        self._final_bid_stable_count: int = 0
        self._final_known_floor_bid: int = 0
        self._final_last_submitted_bid: int = 0
        self._final_hb_changed_ts: float = 0.0
        self._final_my_accepted_bids: int = 0
        self._final_last_my_lead_bid: int = 0
        self._final_bids_left_est: int = 5
        self._clue_move_streak: int = 0
        self._clue_buy_stat_clicked_ts: float = 0.0
        self._clue_buy_stat_pre_count: int = 0
        self._final_clue_audited: bool = False
        self._final_clue_open_attempts: int = 0
        self._clue_history_record_frames: int = 0
        self._clue_history_scrolled: bool = False
        self._clue_history_tab_switches: int = 0
        self._clue_history_close_attempts: int = 0
        self._known_stat_clue_count: int = 0
        self._auto_resolved_stage: int = 1
        self._last_lobby_wallet: Optional[int] = None
        self._upgrade_candidate_stage: Optional[int] = None
        self._upgrade_confirm_streak: int = 0
        self._last_status_text: str = "自动连刷未开启"
        self.action_history: Deque[str] = deque(maxlen=40)

    def start(self) -> Tuple[bool, str]:
        ok, msg = self.driver.connect()
        if not ok:
            self.config.enabled = False
            self._set_status(f"启动失败：{msg}")
            return False, msg
        self.config.enabled = True
        self._cooldown_until = 0.0
        self._role_select_steps = 0
        self._warehouse_retry_idx = 0
        self._warehouse_toggle_tries.clear()
        self._warehouse_step_count = 0
        self._warehouse_scroll_probes = 0
        self._notice_retry_count = 0
        self._transition_probe_count = 0
        self._final_zero_since = None
        self._final_zero_probe_count = 0
        self._final_no_my_bid_since = None
        self._final_known_floor_bid = 0
        self._final_last_submitted_bid = 0
        self._final_hb_changed_ts = 0.0
        self._final_my_accepted_bids = 0
        self._final_last_my_lead_bid = 0
        self._final_bids_left_est = 5
        self._clue_move_streak = 0
        self._clue_buy_stat_clicked_ts = 0.0
        self._clue_buy_stat_pre_count = 0
        self._final_clue_audited = False
        self._final_clue_open_attempts = 0
        self._clue_history_record_frames = 0
        self._clue_history_scrolled = False
        self._clue_history_tab_switches = 0
        self._clue_history_close_attempts = 0
        self._auto_resolved_stage = 1
        self._last_lobby_wallet = None
        self._upgrade_candidate_stage = None
        self._upgrade_confirm_streak = 0
        self._set_status(f"运行中（已完成 {self.completed_matches} 局）· {msg}")
        self._log(f"启用自动连刷：{msg}")
        return True, msg

    def get_effective_stage_id(self) -> int:
        if self.config.target_stage_id in (1, 2, 3):
            return self.config.target_stage_id
        return self._auto_resolved_stage

    def stop(self, reason: str = "已手动停止") -> None:
        self.config.enabled = False
        self.driver.disconnect()
        self._set_status(f"已停止（{reason}，本次累计 {self.completed_matches} 局）")
        self._log(f"停止自动连刷：{reason}，虚拟手柄已拔出")

    def shutdown(self) -> None:
        self.config.enabled = False
        self.driver.disconnect()

    def reset_match_flags(self) -> None:
        self._flash_requested_in_match = False
        self._flash_intent_ts = 0.0
        self._flash_confirm_streak = 0
        self._last_eval_ev = None
        self._warehouse_retry_idx = 0
        self._warehouse_toggle_tries.clear()
        self._warehouse_step_count = 0
        self._warehouse_scroll_probes = 0
        self._notice_retry_count = 0
        self._transition_probe_count = 0
        self._final_zero_since = None
        self._final_zero_probe_count = 0
        self._final_no_my_bid_since = None
        self._last_final_bid_seen = None
        self._final_bid_stable_count = 0
        self._final_known_floor_bid = 0
        self._final_last_submitted_bid = 0
        self._final_hb_changed_ts = 0.0
        self._final_my_accepted_bids = 0
        self._final_last_my_lead_bid = 0
        self._final_bids_left_est = 5
        self._clue_move_streak = 0
        self._clue_buy_stat_clicked_ts = 0.0
        self._clue_buy_stat_pre_count = 0
        self._final_clue_audited = False
        self._final_clue_open_attempts = 0
        self._clue_history_record_frames = 0
        self._clue_history_scrolled = False
        self._clue_history_tab_switches = 0
        self._clue_history_close_attempts = 0

    def get_status_text(self) -> str:
        return self._last_status_text

    def _set_status(self, text: str) -> None:
        self._last_status_text = text

    def _log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.action_history.appendleft(f"[{ts}] {msg}")

    def _key(self, name: str) -> str:
        return self.config.keymap.get(name, DEFAULT_KEYMAP[name])

    # ------------------------------------------------------------------
    # 核心决策步进（每识别完一帧调用一次）
    # ------------------------------------------------------------------
    def step(
        self,
        scan: ScreenScanResult,
        report: Optional[ValuationReport],
        now: Optional[float] = None,
        on_action_done: Optional[Callable[[bool, str, int], None]] = None,
        known_stat_clue_count: int = 0,
    ) -> AutoDecision:
        if not self.config.enabled:
            return AutoDecision(reason="未开启")

        self._known_stat_clue_count = max(0, int(known_stat_clue_count))
        t_now = time.monotonic() if now is None else now

        # 阶段变更计时
        if scan.phase != self._last_phase:
            self._last_phase = scan.phase
            self._phase_entered_ts = t_now
            if scan.phase == "role_select":
                self._role_select_steps = 0
            if scan.phase == "warehouse_pick":
                self._warehouse_retry_idx = 0
                self._warehouse_toggle_tries.clear()
                self._warehouse_step_count = 0
                self._warehouse_scroll_probes = 0
            if scan.phase == "notice_popup":
                self._notice_retry_count = 0
            if scan.phase == "transition":
                self._transition_probe_count = 0
            if scan.phase == "clue_history":
                self._clue_history_record_frames = 0
                self._clue_history_scrolled = False
                self._clue_history_tab_switches = 0
                self._clue_history_close_attempts = 0
            if scan.phase in ("clue_buy", "clue_auction"):
                self._clue_move_streak = 0
                if scan.phase == "clue_buy":
                    self._clue_buy_stat_clicked_ts = 0.0
            if scan.phase != "final_auction":
                self._final_zero_since = None
                self._final_zero_probe_count = 0
                self._final_no_my_bid_since = None
            if scan.phase in ("clue_buy", "clue_public", "clue_auction", "flash_bid", "clue_history") or (
                scan.phase == "final_auction" and scan.countdown_sec != 0
            ):
                if not self._was_in_match:
                    self.reset_match_flags()
                self._was_in_match = True
            elif scan.phase == "lobby" and self._was_in_match:
                # 完整打完一局并回到大厅！计数 +1
                self._was_in_match = False
                self.completed_matches += 1
                self.reset_match_flags()
                self._log(f"完成第 {self.completed_matches} 局并回到大厅")

        # 驱动忙或冷却期内不重复下发指令
        if self.driver.is_busy():
            return AutoDecision(reason="虚拟手柄正在执行上一组按键...")
        if t_now < self._cooldown_until:
            rem = self._cooldown_until - t_now
            fast_cd = min(360, max(180, int(rem * 1000) + 50)) if scan.phase == "final_auction" else 0
            return AutoDecision(reason=f"冷却等待中 ({rem:.1f}s)", request_fast_rescan_ms=fast_cd)

        dec = self._decide(scan, report, t_now)
        if dec.stop_reason:
            self.stop(dec.stop_reason)
            return dec

        if dec.actions:
            # 局内硬红线防御：五个对局进行阶段绝对禁止发送 B 键
            if scan.phase in ("clue_buy", "clue_public", "clue_auction", "flash_bid", "final_auction"):
                safe_acts = [a for a in dec.actions if a.strip().upper() != "B"]
                dec.actions = safe_acts
            if dec.actions:
                min_cd = 0.16 if dec.fast_input else 0.35
                self._cooldown_until = t_now + max(min_cd, dec.cooldown_sec)
                self._set_status(f"运行中（第 {self.completed_matches + 1} 局）· {dec.reason}")
                self._log(f"[{scan.phase}] {' '.join(dec.actions)} ← {dec.reason}")
                fast_ms = dec.request_fast_rescan_ms

                def _cb(ok: bool, info: str) -> None:
                    if not ok:
                        self._log(f"手柄发送失败：{info}")
                    if on_action_done:
                        on_action_done(ok, info, fast_ms)

                if dec.fast_input:
                    self.driver.send_actions_async(
                        dec.actions,
                        on_done=_cb,
                        hold_range=(45, 65),
                        gap_range=(82, 118),
                    )
                else:
                    self.driver.send_actions_async(dec.actions, on_done=_cb)
        elif dec.reason:
            self._set_status(f"运行中（第 {self.completed_matches + 1} 局）· {dec.reason}")

        return dec

    def _decide(
        self,
        scan: ScreenScanResult,
        report: Optional[ValuationReport],
        t_now: float,
    ) -> AutoDecision:
        phase = scan.phase
        phase_age = t_now - self._phase_entered_ts
        cfg = self.config

        # 1) 过场动画 / 匹配排队中：静等不乱按（非黑屏暗幕滞留超 25s 启动防未知弹窗安全试探）
        if phase == "transition":
            if phase_age >= 25.0 and not getattr(scan, "is_black_screen", False):
                probe_idx = self._transition_probe_count % 3
                self._transition_probe_count += 1
                confirm_btn = self._key("notice_confirm")
                if probe_idx == 0:
                    acts = [confirm_btn]
                elif probe_idx == 1:
                    acts = ["D", "WAIT:180", confirm_btn]
                else:
                    acts = ["R", "WAIT:180", confirm_btn]
                return AutoDecision(
                    actions=acts,
                    reason=f"暗幕/过场滞留 {phase_age:.0f}s，防未知弹窗卡死试探确认（第 {self._transition_probe_count} 次）",
                    cooldown_sec=8.0,
                    request_fast_rescan_ms=450,
                )
            return AutoDecision(reason="过场动画中，静候画面稳定")
        if phase == "clue_or_unknown":
            return AutoDecision(reason="过场动画中，静候画面稳定")
        if phase == "matching":
            return AutoDecision(reason="正在匹配排队中，静候确认弹窗...")
        if phase == "flash_bid":
            return AutoDecision(reason="已进入抢拍阶段，等待切入最终拍卖...")

        # 1B) 退出游戏二次确认保护：绝不点确认退出，强制移焦至【取消】并按 A 留在对局
        if phase == "exit_confirm":
            if scan.exit_confirm_focus == "confirm":
                return AutoDecision(
                    actions=["L"],
                    reason="退出确认弹窗焦点在确认，左移至【取消】防止误退！",
                    cooldown_sec=0.55,
                    request_fast_rescan_ms=260,
                )
            return AutoDecision(
                actions=[self._key("notice_confirm")],
                reason="退出确认弹窗：按 A 取消退出，继续对局",
                cooldown_sec=1.2,
                request_fast_rescan_ms=380,
            )

        # 1B-2) 「已有线索」右侧抽屉复核闭环（仅在视觉确凿识别到「记录+表格」抽屉时才允许按 B 关闭！）
        if phase == "clue_history":
            return self._decide_clue_history(scan, phase_age)

        # 1C) 通用提示/竞价过低确认弹窗（如「竞价过低」「出价过低，请按最新价格重新出价」「出价失败，出价需高于当前价格」等）
        if phase == "notice_popup":
            confirm_btn = self._key("notice_confirm")
            tip_tag = scan.notice_popup_text or "竞价/系统提示"
            # 若弹出「竞价/出价过低」，说明刚刚提交的价格已不合法，立刻推进本局终局已知下界防回来后重复提交或倒车！
            if any(k in tip_tag for k in ("过低", "需高于", "高于当前")) and self._final_last_submitted_bid > 0:
                st_id_pop = report.stage_id if report is not None else (scan.stage_id or self.get_effective_stage_id())
                _, inc_pop, _ = self.stage_bid_steps.get(st_id_pop, (20000, 20000, 100000))
                self._final_known_floor_bid = max(
                    self._final_known_floor_bid, self._final_last_submitted_bid + inc_pop
                )
            retry = self._notice_retry_count
            self._notice_retry_count += 1
            if scan.notice_confirm_focused is True and retry == 0:
                acts = [confirm_btn]
                act_desc = f"按 {confirm_btn} 确认关闭"
            else:
                mode = retry % 3
                if mode == 0:
                    acts = [confirm_btn]
                    act_desc = f"按 {confirm_btn} 确认关闭"
                elif mode == 1:
                    acts = ["D", "WAIT:180", confirm_btn]
                    act_desc = f"下移焦点并按 {confirm_btn} 确认关闭"
                else:
                    acts = ["R", "WAIT:180", confirm_btn]
                    act_desc = f"右移焦点并按 {confirm_btn} 确认关闭"
            return AutoDecision(
                actions=acts,
                reason=f"提示弹窗[{tip_tag}]：{act_desc}（第 {retry + 1} 次）",
                cooldown_sec=0.95,
                request_fast_rescan_ms=380,
            )

        # 2) 大厅：检查局数上限、按余额保守选场(如开启)、余额门槛 -> 选代理人 -> 选场次 -> 按 START 匹配
        if phase == "lobby":
            if cfg.max_matches > 0 and self.completed_matches >= cfg.max_matches:
                return AutoDecision(stop_reason=f"已完成目标 {cfg.max_matches} 局连刷")

            # 2.0) 确定本局目标场次（0=按余额保守自动选场；1/2/3=手动固定场次）
            if cfg.target_stage_id == 0:
                wc = scan.wallet_coins
                if wc is None:
                    if phase_age < 2.6:
                        return AutoDecision(
                            reason="自动选场：等待识别大厅余额后再决定场次...",
                            request_fast_rescan_ms=420,
                        )
                    # 超时仍未识别到余额时，保守锁回 0 门票大众场，绝不冒险进高阶场
                    self._auto_resolved_stage = 1
                    self._upgrade_candidate_stage = None
                    self._upgrade_confirm_streak = 0
                else:
                    desired = resolve_conservative_stage(wc, self._auto_resolved_stage)
                    if desired < self._auto_resolved_stage:
                        # 余额跌破退场线：立刻降级保本，不延迟
                        old_st = self._auto_resolved_stage
                        self._auto_resolved_stage = desired
                        self._upgrade_candidate_stage = None
                        self._upgrade_confirm_streak = 0
                        self._last_lobby_wallet = wc
                        self._log(
                            f"保守选场降级：余额 {wc:,}，{STAGE_NAMES_CN[old_st]} → {STAGE_NAMES_CN[desired]}"
                        )
                    elif desired > self._auto_resolved_stage:
                        # 余额达标准备升级：要求连续 2 帧余额稳定一致，杜绝单帧 OCR 错读多一位误闯高阶场！
                        prev_w = self._last_lobby_wallet
                        stable_w = (
                            prev_w is not None
                            and abs(wc - prev_w) <= max(100_000, int(0.05 * max(wc, prev_w)))
                        )
                        if self._upgrade_candidate_stage == desired and stable_w:
                            self._upgrade_confirm_streak += 1
                        else:
                            self._upgrade_candidate_stage = desired
                            self._upgrade_confirm_streak = 1
                        self._last_lobby_wallet = wc
                        if self._upgrade_confirm_streak < 2:
                            return AutoDecision(
                                reason=f"自动选场：余额 {wc:,} 达{STAGE_NAMES_CN[desired]}门槛，复核防误读(1/2)...",
                                request_fast_rescan_ms=380,
                            )
                        old_st = self._auto_resolved_stage
                        self._auto_resolved_stage = desired
                        self._upgrade_candidate_stage = None
                        self._upgrade_confirm_streak = 0
                        self._log(
                            f"保守选场升级：连续2帧确认余额 {wc:,}，{STAGE_NAMES_CN[old_st]} → {STAGE_NAMES_CN[desired]}"
                        )
                    else:
                        self._upgrade_candidate_stage = None
                        self._upgrade_confirm_streak = 0
                        self._last_lobby_wallet = wc
                effective_stage = self._auto_resolved_stage
                stage_mode_tag = (
                    f"自动→{STAGE_NAMES_CN[effective_stage]}(余额{wc:,})"
                    if wc is not None
                    else f"自动→{STAGE_NAMES_CN[effective_stage]}(未读到余额保守兜底)"
                )
            else:
                effective_stage = cfg.target_stage_id
                stage_mode_tag = f"场次#{effective_stage} {STAGE_NAMES_CN[effective_stage]}"

            min_req = max(STAGE_MIN_FUNDS.get(effective_stage, 0), cfg.min_wallet_stop)
            if scan.wallet_coins is not None and min_req > 0 and scan.wallet_coins < min_req:
                return AutoDecision(
                    stop_reason=f"余额 {scan.wallet_coins:,} 低于安全门槛 {min_req:,}"
                )

            # 2A) 检查当前代理人是否匹配目标技能短名
            if cfg.target_agent_skill and scan.lobby_agent_skill and scan.lobby_agent_skill != cfg.target_agent_skill:
                return AutoDecision(
                    actions=[self._key("lobby_role_select")],
                    reason=f"当前代理人[{scan.lobby_agent_skill}]≠目标[{cfg.target_agent_skill}]，按 Y 切人",
                    cooldown_sec=1.3,
                    request_fast_rescan_ms=400,
                )

            # 2B) 闭环对齐大厅场次黄框 (1=大众场 / 2=新贵场 / 3=富豪场)
            cur_st = scan.lobby_focus_stage
            if cur_st is None:
                return AutoDecision(
                    actions=["L"],
                    reason="未检测到手柄黄框，发 L 唤醒大厅手柄焦点",
                    cooldown_sec=0.85,
                    request_fast_rescan_ms=300,
                )
            if cur_st != effective_stage:
                diff = effective_stage - cur_st
                btn = "R" if diff > 0 else "L"
                steps = min(2, abs(diff))
                return AutoDecision(
                    actions=[btn] * steps,
                    reason=f"切换场次：{STAGE_NAMES_CN[cur_st]} → {STAGE_NAMES_CN[effective_stage]}（{stage_mode_tag}）",
                    cooldown_sec=0.85,
                    request_fast_rescan_ms=300,
                )

            # 2C) 场次和代理人均就位 -> 按 START 开始匹配
            return AutoDecision(
                actions=[self._key("lobby_match")],
                reason=f"大厅就位（{stage_mode_tag}），按 START 开始匹配",
                cooldown_sec=3.0,
                request_fast_rescan_ms=600,
            )

        # 3) 角色选择界面 (大厅按 Y 进入)
        if phase == "role_select":
            if not cfg.target_agent_skill:
                return AutoDecision(
                    actions=[self._key("role_select_back")],
                    reason="未指定切人目标，返回大厅",
                    cooldown_sec=1.0,
                )
            target_agent = self.agents_by_skill.get(cfg.target_agent_skill)
            joined_ocr = " ".join(t for t, _ in scan.ocr_lines)
            matched = False
            if target_agent is not None:
                desc_snippet = target_agent["skill"]["full_desc_cn"][:12]
                name_cn = target_agent["avatar_name_cn"]
                if desc_snippet in joined_ocr or (cfg.target_agent_skill in joined_ocr and name_cn in joined_ocr):
                    matched = True
            if matched:
                self._role_select_steps = 0
                return AutoDecision(
                    actions=[self._key("role_select_confirm"), "WAIT:450", self._key("role_select_back")],
                    reason=f"已对准目标代理人[{cfg.target_agent_skill}]，确认并返回大厅",
                    cooldown_sec=1.6,
                    request_fast_rescan_ms=450,
                )
            if self._role_select_steps >= 14:
                self._role_select_steps = 0
                return AutoDecision(
                    actions=[self._key("role_select_back")],
                    reason=f"选人步进超上限仍未定位[{cfg.target_agent_skill}]，先退回大厅防卡死",
                    cooldown_sec=1.5,
                )
            self._role_select_steps += 1
            return AutoDecision(
                actions=["R"],
                reason=f"寻找目标代理人[{cfg.target_agent_skill}]（第 {self._role_select_steps}/14 步）",
                cooldown_sec=0.7,
                request_fast_rescan_ms=300,
            )

        # 4) 匹配成功准备确认弹窗
        if phase == "match_ready":
            if scan.match_ready_focus == "reject":
                return AutoDecision(
                    actions=["R"],
                    reason="匹配确认焦点在拒绝，先右移至【准备】",
                    cooldown_sec=0.55,
                    request_fast_rescan_ms=250,
                )
            return AutoDecision(
                actions=[self._key("match_ready_confirm")],
                reason="匹配成功，按 A 确认【准备】进局",
                cooldown_sec=2.5,
                request_fast_rescan_ms=600,
            )

        # 5) 抢拍二次确认弹窗 (确认支付 xxx 进行抢拍？)
        if phase == "flash_confirm":
            want_flash = cfg.allow_flash_bid and (
                (t_now - self._flash_intent_ts) <= 8.0
                or (report is not None and report.should_flash_bid)
            )
            if want_flash:
                if scan.flash_confirm_focus == "cancel":
                    return AutoDecision(
                        actions=["R"],
                        reason="抢拍弹窗焦点在取消，右移至【确认】",
                        cooldown_sec=0.55,
                        request_fast_rescan_ms=250,
                    )
                self._flash_requested_in_match = True
                return AutoDecision(
                    actions=[self._key("flash_confirm_yes")],
                    reason="按 A 确认支付抢拍费锁箱！",
                    cooldown_sec=2.5,
                    request_fast_rescan_ms=600,
                )
            return AutoDecision(
                actions=[self._key("flash_confirm_no")],
                reason="非预期抢拍弹窗，按 B 取消",
                cooldown_sec=1.2,
            )

        # 6) 结算弹窗 (BID WON / BID LOST) 与获拍入库页 (不带出直接全额变现)
        if phase == "settlement":
            if not cfg.auto_settle_skip:
                return AutoDecision(reason="结算弹窗：已关闭自动跳过，等待用户查看")
            # 等真值滚完再点下一步，保证日志记录完整；超时 4.2s 也强制推进防卡死
            if scan.settle_box_value is None and phase_age < 4.2:
                return AutoDecision(reason="结算动画滚动中，等待真值落盘...")
            return AutoDecision(
                actions=[self._key("settlement_next")],
                reason="结算真值已归档，按 A 点【下一步】",
                cooldown_sec=2.0,
                request_fast_rescan_ms=500,
            )

        if phase == "warehouse_pick":
            return self._decide_warehouse_pick(scan, phase_age)

        if phase == "reward_popup":
            if not cfg.auto_settle_skip:
                return AutoDecision(reason="获得奖励弹窗：已关闭自动跳过，等待用户确认")
            if not scan.reward_confirm_focused:
                return AutoDecision(
                    actions=["D"],
                    reason="获得奖励弹窗：下移焦点至【确认】按钮",
                    cooldown_sec=0.55,
                    request_fast_rescan_ms=260,
                )
            return AutoDecision(
                actions=[self._key("reward_confirm")],
                reason="获得竞拍硬币弹窗：按 A 点【确认】返回大厅",
                cooldown_sec=1.8,
                request_fast_rescan_ms=450,
            )

        # 7) 局内阶段均需有效估值报告
        if report is None:
            return AutoDecision(reason="等待首帧估值计算完成...")

        # 估值单帧跳变防抖检测（防 OCR 瞬态错字/多切框引发误抢拍或误出高价）
        prev_ev = self._last_eval_ev
        cur_ev = report.ev_total
        ev_jump_ratio = (
            abs(cur_ev - prev_ev) / max(1.0, float(prev_ev))
            if (prev_ev is not None and prev_ev > 0)
            else 0.0
        )
        self._last_eval_ev = cur_ev

        # 7A) 提前抢拍判断 (实盘验证：精打细算 frugal 模式全场次禁用高费抢拍，保住 R3/R4 免费情报与本金；仅均衡模式且勾选开关时才允许)
        style = cfg.bid_style
        allow_flash_by_style = (
            cfg.allow_flash_bid
            and style == "balanced"
        )
        # 现金保护：扣掉抢拍费后，剩余可用余额必须足以覆盖终局目标出价线，杜绝花 15万/30万 抢拍后反而叫不起终局白亏费！
        flash_cash_ok = True
        if scan.wallet_coins is not None and scan.flash_bid_fee is not None:
            need_final_cash = report.walk_away_ceiling if style == "balanced" else report.safe_bid_target
            if (scan.wallet_coins - scan.flash_bid_fee) < need_final_cash:
                flash_cash_ok = False
        can_try_flash = (
            allow_flash_by_style
            and flash_cash_ok
            and not self._flash_requested_in_match
            and not scan.opponent_flash_bid
            and not scan.my_flash_bid
            and (scan.round_num in (2, 3, 4))
            and (scan.flash_bid_fee is not None and scan.flash_bid_fee > 0)
            and report.should_flash_bid
            and phase in ("clue_buy", "clue_public", "clue_auction")
        )
        if can_try_flash and (phase != "clue_buy" or scan.round_purchased_done):
            if prev_ev is not None and ev_jump_ratio <= 0.12:
                self._flash_confirm_streak += 1
            else:
                self._flash_confirm_streak = 1
            if self._flash_confirm_streak < 2:
                return AutoDecision(
                    reason=f"检测到抢拍机会(估 {cur_ev:,})，二次复核防尖峰中({self._flash_confirm_streak}/2)...",
                    request_fast_rescan_ms=350,
                )
            self._flash_intent_ts = t_now
            self._flash_confirm_streak = 0
            return AutoDecision(
                actions=[self._key("flash_bid_hold")],
                reason=f"连续2帧确认肥箱(估 {cur_ev:,} / 抢拍费 {scan.flash_bid_fee:,})，长按 X 发起提前抢拍！",
                cooldown_sec=1.6,
                request_fast_rescan_ms=400,
            )
        else:
            self._flash_confirm_streak = 0

        # 7B) 个人线索购买 (clue_buy)
        if phase == "clue_buy":
            if getattr(scan, "my_phase_ready", False):
                return AutoDecision(reason="本轮线索购买已确认【继续】(1P绿勾)，静候其他玩家...")
            if scan.round_purchased_done:
                # 刚买下统计类线索卡时（点击冷却 1.65s），若到点仍未读入新统计线索，额外留至多 2.8s 总窗口多扫 2~3 帧让金色 CLUE 卡稳稳入库，读到即刻按 X！
                if (
                    self._clue_buy_stat_clicked_ts > 0.0
                    and (t_now - self._clue_buy_stat_clicked_ts) < 2.80
                    and self._known_stat_clue_count <= self._clue_buy_stat_pre_count
                    and not scan.stat_clues
                ):
                    return AutoDecision(
                        reason="等待刚购入的统计线索翻牌显数并入库...",
                        request_fast_rescan_ms=260,
                    )
                self._clue_buy_stat_clicked_ts = 0.0
                return AutoDecision(
                    actions=[self._key("clue_continue")],
                    reason="本轮线索已购满，短按 X 点【继续】",
                    cooldown_sec=3.0,
                    request_fast_rescan_ms=600,
                )
            # 零成本白嫖吃分红模式：仅在价格为 0（免费券）时买，否则直接跳过不花钱
            if style == "zero_cost":
                free_cards = [ca for ca in report.card_advices if ca.available and ca.button_price == 0]
                if not free_cards:
                    return AutoDecision(
                        actions=[self._key("clue_continue")],
                        reason="零成本模式：0 线索费不买，短按 X 直接【继续】",
                        cooldown_sec=3.0,
                        request_fast_rescan_ms=500,
                    )
                best_free = max(free_cards, key=lambda x: x.fair_value)
                return self._focus_and_click_card(
                    cur_slot=scan.focus_card_slot,
                    target_slot=best_free.slot_pos,
                    verb="免费领取",
                    card_desc=f"{best_free.slot_label} {best_free.name_cn}(免费)",
                )

            # 刚切入回合时等待 3 张卡片滑入动画播完 (最多等 1.8s)
            if len(report.card_advices) < 3 and phase_age < 1.8:
                return AutoDecision(reason="等待 3 张候选线索卡完全载入...")

            clickable = [ca for ca in report.card_advices if ca.available and not ca.my_leading]
            if not clickable:
                if phase_age >= 1.5:
                    return AutoDecision(
                        actions=[self._key("clue_continue")],
                        reason="无可购线索卡，短按 X 点【继续】",
                        cooldown_sec=3.0,
                    )
                return AutoDecision(reason="等待线索卡按钮激活...")

            # 与 HUD 横幅共用同一套策略门槛，确保「HUD 推荐买」与「手柄实际买」100% 言行一致
            min_surplus_buy = get_clue_surplus_threshold(style, report.stage_id, "clue_buy")
            best_c = self._pick_stable_clue_card(clickable, scan.focus_card_slot, min_surplus_buy)
            if min_surplus_buy is None or best_c.net_surplus < min_surplus_buy:
                return AutoDecision(
                    actions=[self._key("clue_continue")],
                    reason=f"线索净盈余不足(最高 {best_c.name_cn} {best_c.net_surplus:+} < {min_surplus_buy:+})，短按 X 跳过省钱",
                    cooldown_sec=3.0,
                )

            if best_c.clue_id in self.stat_clue_ids and scan.focus_card_slot == best_c.slot_pos:
                self._clue_buy_stat_clicked_ts = t_now
                self._clue_buy_stat_pre_count = self._known_stat_clue_count
            return self._focus_and_click_card(
                cur_slot=scan.focus_card_slot,
                target_slot=best_c.slot_pos,
                verb="购买",
                card_desc=f"{best_c.slot_label} {best_c.name_cn}({best_c.button_price:,})",
            )

        # 7C) 公共线索公示 (clue_public)
        if phase == "clue_public":
            if getattr(scan, "my_phase_ready", False):
                return AutoDecision(reason="公共线索已确认【继续】(1P绿勾)，静候其他玩家...")
            if phase_age < 0.7:
                return AutoDecision(reason="读取公共线索统计信息中...")
            return AutoDecision(
                actions=[self._key("clue_continue")],
                reason="公共线索已计入，短按 X 点【继续】",
                cooldown_sec=3.0,
                request_fast_rescan_ms=600,
            )

        # 7D) 珍贵线索拍卖 (clue_auction)
        if phase == "clue_auction":
            if style == "zero_cost":
                return AutoDecision(reason="零成本模式：线索拍卖 0 花费观望，静候下阶段")
            if any(ca.my_leading for ca in report.card_advices):
                return AutoDecision(reason="线索拍卖我方已领先锁定，静候倒计时结束")
            if len(report.card_advices) < 2 and phase_age < 1.6:
                return AutoDecision(reason="等待线索拍卖卡片加载...")

            clickable = [ca for ca in report.card_advices if ca.available and not ca.my_leading]
            if not clickable:
                return AutoDecision(reason="线索拍卖已锁定/截止，静候下一阶段")

            min_surplus_auc = get_clue_surplus_threshold(style, report.stage_id, "clue_auction")
            best_c = self._pick_stable_clue_card(clickable, scan.focus_card_slot, min_surplus_auc)
            if min_surplus_auc is None or best_c.net_surplus < min_surplus_auc:
                return AutoDecision(
                    reason=f"线索拍卖性价比不足(最高 {best_c.name_cn} {best_c.net_surplus:+} < {min_surplus_auc:+})，观望省钱"
                )

            return self._focus_and_click_card(
                cur_slot=scan.focus_card_slot,
                target_slot=best_c.slot_pos,
                verb="竞价",
                card_desc=f"{best_c.slot_label} {best_c.name_cn}({best_c.button_price:,})",
            )

        # 7E) 最终盲盒拍卖 (final_auction)
        if phase == "final_auction":
            if scan.countdown_sec == 0:
                if self._final_zero_since is None:
                    self._final_zero_since = t_now
                    self._final_zero_probe_count = 0
                zero_age = t_now - self._final_zero_since
                if zero_age >= 18.0:
                    probe_mode = self._final_zero_probe_count % 2
                    self._final_zero_probe_count += 1
                    confirm_btn = self._key("notice_confirm")
                    acts = [confirm_btn] if probe_mode == 0 else ["D", "WAIT:180", confirm_btn]
                    return AutoDecision(
                        actions=acts,
                        reason=f"终局归 0 滞留 {zero_age:.0f}s，防未知提示弹窗冻结试探确认（第 {self._final_zero_probe_count} 次）",
                        cooldown_sec=6.0,
                        request_fast_rescan_ms=420,
                    )
                return AutoDecision(reason="终局倒计时归 0，等待开箱结算或退回大厅...")
            self._final_zero_since = None
            self._final_zero_probe_count = 0

            # 实时维护 5 次出价配额与对手抬价活跃度状态
            if scan.final_bids_left is not None:
                self._final_bids_left_est = max(0, min(5, int(scan.final_bids_left)))
            if self._last_final_bid_seen != report.current_highest_bid:
                self._last_final_bid_seen = report.current_highest_bid
                self._final_bid_stable_count = 1
                self._final_hb_changed_ts = t_now
            else:
                self._final_bid_stable_count += 1
                if self._final_hb_changed_ts <= 0.0:
                    self._final_hb_changed_ts = t_now

            if scan.my_leading_final or scan.final_cannot_bid_reason == "leading":
                if report.current_highest_bid > self._final_last_my_lead_bid:
                    self._final_last_my_lead_bid = report.current_highest_bid
                    self._final_my_accepted_bids += 1
                    if scan.final_bids_left is None:
                        self._final_bids_left_est = max(0, 5 - self._final_my_accepted_bids)
                self._final_no_my_bid_since = None
                return AutoDecision(
                    reason=f"终局我方最高价领先（{report.current_highest_bid:,}，余 {self._final_bids_left_est} 手），静待结算！",
                    request_fast_rescan_ms=320,
                )
            if scan.final_bids_left == 0 or scan.final_cannot_bid_reason == "no_count":
                self._final_bids_left_est = 0
                self._final_no_my_bid_since = None
                return AutoDecision(reason="终局出价次数已用尽，等待开箱结算")
            if scan.final_cannot_bid_reason == "no_funds":
                self._final_no_my_bid_since = None
                return AutoDecision(reason="终局资金不足以继续加价，观望等分红")

            # 终局开局一次性「已有线索」抽屉兜底复核：
            # 等首帧终局网格稳定冻结后 (phase_age >= 0.40) 且倒计时充裕 (>= 14s)，短按 Y 扫一遍完整记录补全任何漏录线索与全品类约束
            if (
                cfg.audit_clues_before_final
                and not self._final_clue_audited
                and scan.countdown_sec is not None
                and scan.countdown_sec >= 14
            ):
                if phase_age < 0.40:
                    return AutoDecision(
                        reason="刚入终局，等网格冻结后按 Y 核验本局全部线索...",
                        request_fast_rescan_ms=220,
                    )
                if self._final_clue_open_attempts < 2:
                    self._final_clue_open_attempts += 1
                    open_btn = self._key("clue_history_open")
                    return AutoDecision(
                        actions=[open_btn],
                        reason=f"终局开局短按 {open_btn} 核验【已有线索】防漏录（第 {self._final_clue_open_attempts} 次）",
                        cooldown_sec=0.55,
                        request_fast_rescan_ms=280,
                    )
                self._final_clue_audited = True
                self._log("终局按 Y 2次未见线索抽屉，跳过复核直接进入竞拍")

            # 根据策略确定最终竞拍出价硬上限：
            # - zero_cost: 严格不高于盲盒物理下界 (大众场 200,000)，数学上 0 亏损概率，捡到必赚否则稳吃 25% 溢价分红
            # - frugal:    严格锚定稳赚线 safe_bid_target
            # - balanced:  跟至带赢家诅咒折价的博弈红线 walk_away_ceiling
            if style == "zero_cost":
                phys_floor = self.stage_hard_mins.get(report.stage_id, 200_000)
                bid_cap = min(report.safe_bid_target, phys_floor)
            elif style == "frugal":
                bid_cap = report.safe_bid_target
            else:
                bid_cap = report.walk_away_ceiling
            nxt = max(report.next_min_raise_bid, self._final_known_floor_bid)

            if scan.wallet_coins is not None and nxt > scan.wallet_coins:
                return AutoDecision(reason=f"余额({scan.wallet_coins:,})不足下口({nxt:,})，停手观望")

            if nxt > bid_cap:
                return AutoDecision(
                    reason=f"下一口 {nxt:,} 超出上限 {bid_cap:,}，停手坐等 +{report.expected_pass_dividend:,} 分红！"
                )

            # 报价 + 估值稳定防抖：估值单帧暴涨 >22% 时复核 1 帧防噪点
            if prev_ev is not None and cur_ev > prev_ev * 1.22:
                return AutoDecision(
                    reason=f"估值单帧突涨({prev_ev:,}→{cur_ev:,})，复核稳定后再跟价...",
                    request_fast_rescan_ms=260,
                )

            # 五手配额动态规划状态机（精确适配正式服「30s开局不重置 + ≤5s加时每次出价重置回5s」机制）：
            _, small_inc, big_inc = self.stage_bid_steps.get(report.stage_id, (20000, 20000, 100000))
            bids_left = self._final_bids_left_est
            steps_to_cap = max(1, (bid_cap - nxt) // max(1, small_inc) + 1)
            hb_quiet_sec = max(0.0, t_now - self._final_hb_changed_ts)
            cd = scan.countdown_sec
            # 真正生死压哨仅 <= 2s；3~5s 为正常加时重置搏杀窗；>= 8s 为开局充裕倒计时（不重置）
            is_hard_buzzer = (cd is not None) and (cd <= 2)
            active_opp_cnt = len([b for b in (scan.final_opponent_bids or []) if b and int(b) > 0])

            # 铁律 1（开局 30s→8s 憋子弹期）：离落锤还远，绝不在 24s/19s/14s 往低价白扔前 1~2 手！
            # 等对手替我们互耗手数，或自然走到 cd <= 7s（离 5s 加时仍有 2s 安全余量）再出第一枪，零流拍且不暴露底牌！
            if cd is not None and (cd >= 10 or (cd >= 8 and steps_to_cap > bids_left)):
                # 顺手零成本焦点预摆位：大肥箱且倒计时充裕(>=12s)时，若黄框停在默认 idx=0(-步长)，提前右移至 idx=1(+步长)为加时跳档省出 1 键
                if cd >= 12 and steps_to_cap >= 5 and scan.focus_raise_idx == 0:
                    return AutoDecision(
                        actions=["R"],
                        reason=f"开局憋弹观望({cd}s)：肥箱预将调价焦点 0→1(+小步)，不提前耗手",
                        cooldown_sec=0.45,
                        request_fast_rescan_ms=360,
                    )
                return AutoDecision(
                    reason=(
                        f"开局憋弹观望：倒计时 {cd}s 充裕，不提前在 {nxt:,} 耗手"
                        f"（余 {bids_left} 手 / 距上限 {steps_to_cap} 档），待 ≤7s 或对手抬价后再出手"
                    ),
                    request_fast_rescan_ms=360,
                )

            # 铁律 2A（加时多对手互抬短观望 1.5s）：刚重置到 4~5s、场上 >=2 名对手正激烈互抬且子弹远不够一路 +1 档时，
            #         极速观望至多 1.5s 看对手是否继续互耗手数；满 1.5s 或掉到 <=3s 立刻出手！
            if (
                report.current_highest_bid > 0
                and cd is not None
                and cd >= 4
                and steps_to_cap > max(2, bids_left)
                and active_opp_cnt >= 2
                and hb_quiet_sec < 1.5
            ):
                return AutoDecision(
                    reason=(
                        f"加时保弹短观望：现价 {report.current_highest_bid:,} 远低于上限 {bid_cap:,}"
                        f"（余 {bids_left} 手 / 距上限 {steps_to_cap} 档，静默 {hb_quiet_sec:.1f}s，倒计时 {cd}s）"
                    ),
                    request_fast_rescan_ms=220,
                )

            # 铁律 2B（加时稀缺子弹极速跳档）：前 3 手低价 START 试探不浪费钱；
            #         打到仅剩 1~2 手且距安全线仍 >= 5 档（S2 ≥125万 / S3 ≥250万）时，
            #         严格仅在实打实刚重置回 4~5s 加时窗 (cd is not None and cd >= 4) 内触发极速 2 帧跳档宏：
            #         单批组合宏(~0.65s)调到位 -> 140ms 复扫核验 <= bid_cap -> 极速 X 提交（全程 ~1.3s，不盲交超价）；
            #         若 cd <= 3 或 cd=None 一律不进调价，直接走铁律 3 单键 START 秒抢，彻底杜绝 081459_S3 式超时丢箱！
            if (
                (cd is not None and cd >= 4)
                and bids_left <= 2
                and steps_to_cap >= 5
                and scan.my_bid is not None
                and scan.my_bid > 0
                and report.current_highest_bid > 0
            ):
                half_gap = ((bid_cap - nxt) // 2 // max(1, small_inc)) * small_inc
                jump_add = min(big_inc, half_gap)
                if jump_add >= 2 * small_inc:
                    jump_target = min(bid_cap, nxt + jump_add)
                    return self._final_limit_order(
                        scan=scan,
                        report=report,
                        bid_cap=bid_cap,
                        t_now=t_now,
                        target_price=jump_target,
                        fast_overtime=True,
                    )

            # 铁律 3（常规 & 压哨极速出价）：单键 ≡ (START) 一键【最低出价】；
            #         仅在紧贴上限最后 1 档且倒计时 >= 4s 充裕时复核 1 帧防同步狙击，<= 3s 或跳变帧零迟疑极速秒抢！
            near_cap = (nxt + small_inc) > bid_cap
            if near_cap and (cd is not None and cd >= 4) and self._final_bid_stable_count < 2:
                return AutoDecision(
                    reason=f"下口 {nxt:,} 紧贴上限 {bid_cap:,}，复核 1 帧防同步抬价...",
                    request_fast_rescan_ms=200,
                )

            self._final_last_submitted_bid = nxt
            min_bid_btn = self._key("final_min_bid")
            urgent = (cd is None) or (cd <= 3)
            cd_sec = 0.65 if urgent else 1.00
            rescan_ms = 200 if urgent else 260
            tag = "⚡压哨秒抢" if is_hard_buzzer else ("⚡加时急抢" if urgent else "一键最低出价")
            return AutoDecision(
                actions=[min_bid_btn],
                reason=f"{tag}按 {min_bid_btn}【最低出价】{nxt:,}（上限 {bid_cap:,}，余 {bids_left} 手）",
                cooldown_sec=cd_sec,
                request_fast_rescan_ms=rescan_ms,
                fast_input=urgent,
            )

        return AutoDecision(reason=f"当前阶段 {phase} 无需操作")

    def _final_limit_order(
        self,
        scan: ScreenScanResult,
        report: ValuationReport,
        bid_cap: int,
        t_now: Optional[float] = None,
        target_price: Optional[int] = None,
        fast_overtime: bool = False,
    ) -> AutoDecision:
        """终局精确限价单执行器：通过 - / + / ++ 调准「我的出价」至 target_price（默认最低合法口）后按 X 提交"""
        cur_my = scan.my_bid
        if cur_my is None or cur_my <= 0:
            now_v = time.monotonic() if t_now is None else t_now
            if self._final_no_my_bid_since is None:
                self._final_no_my_bid_since = now_v
            if (now_v - self._final_no_my_bid_since) >= 16.0:
                confirm_btn = self._key("notice_confirm")
                return AutoDecision(
                    actions=[confirm_btn],
                    reason=f"终局连续 {now_v - self._final_no_my_bid_since:.0f}s 未见【我的出价】（疑被提示弹窗遮挡），按 {confirm_btn} 试探关闭",
                    cooldown_sec=5.5,
                    request_fast_rescan_ms=400,
                )
            return AutoDecision(
                reason="等待识别【我的出价】精确金额（拒绝盲发市价单防狙击）...",
                request_fast_rescan_ms=280,
            )
        self._final_no_my_bid_since = None

        dec_abs, small_inc, big_inc = self.stage_bid_steps.get(report.stage_id, (20000, 20000, 100000))
        # 若游戏明确提示「请提高出价/出价过低」，记住本局实测合法下界 >= cur_my + small_inc！
        # 彻底消灭「500k 报过低 -> 加到 750k -> 下一帧因 hb 滞后以为 hi_ok=500k 又倒车回 500k」的鬼畜死循环！
        if scan.final_cannot_bid_reason == "price_low" and cur_my > 0:
            self._final_known_floor_bid = max(self._final_known_floor_bid, cur_my + small_inc)

        lo_min = max(report.next_min_raise_bid, self._final_known_floor_bid)
        if lo_min > bid_cap:
            return AutoDecision(
                reason=f"实测最低合法口 {lo_min:,} 已超上限 {bid_cap:,}，停手坐等 +{report.expected_pass_dividend:,} 分红！"
            )
        lo_ok = min(bid_cap, max(lo_min, int(target_price))) if (target_price is not None and target_price > 0) else lo_min
        # 仅在无人出价首口(hb==0 且无实测下界且未指定跳档目标价)时容忍游戏自带默认拟出价；
        # 一旦有人出价(hb>0)或指定了目标价，严卡精确 hi_ok == lo_ok，杜绝多交 1 档！
        if report.current_highest_bid == 0 and self._final_known_floor_bid == 0 and target_price is None:
            slack = max(small_inc, 30000) if report.stage_id == 1 else max(small_inc, 50000)
        else:
            slack = 0
        hi_ok = min(bid_cap, lo_ok + slack)

        need_raise = (cur_my < lo_ok) or (scan.final_cannot_bid_reason == "price_low")
        need_lower = (cur_my > hi_ok) or (cur_my > bid_cap)

        # 1) 拟出价已落在安全验收区间且严格 <= bid_cap -> 发 X 限价提交！
        # 加时跳档(fast_overtime)宽容验收：只要已超过最低合法口且严格 <= bid_cap（例如目标跳+3档，途中对手抢加1档导致拟价落到+2~+4档且仍<=bid_cap），
        # 直接秒按 X 成交，绝不为了差 1 档去反复倒车按 - 浪费宝贵 5 秒加时！
        fast_accept = (
            fast_overtime
            and (scan.final_cannot_bid_reason != "price_low")
            and (lo_min <= cur_my <= bid_cap)
            and (cur_my >= min(lo_ok, lo_min + small_inc))
        )
        if fast_accept or (not need_raise and not need_lower):
            near_cap = (cur_my + small_inc) > bid_cap
            if (not fast_overtime) and near_cap and self._final_bid_stable_count < 2:
                return AutoDecision(
                    reason=f"拟出价 {cur_my:,} 紧贴上限 {bid_cap:,}，复核 1 帧防对手同步顶穿...",
                    request_fast_rescan_ms=260,
                )
            self._final_last_submitted_bid = cur_my
            tag_l = "⚡跳档限价单" if (target_price is not None and target_price > lo_min) else "限价单"
            return AutoDecision(
                actions=[self._key("final_confirm_bid")],
                reason=f"{tag_l}按 X【确认出价】{cur_my:,}（上限 {bid_cap:,}，目标 {lo_ok:,}）",
                cooldown_sec=0.65 if fast_overtime else 1.6,
                request_fast_rescan_ms=220 if fast_overtime else 420,
                fast_input=fast_overtime,
            )

        # 2) 加时极速跳档一步合并调价宏（不含 X 绝不盲交！约 0.65s 调到位 -> 140ms 复扫核验 <= bid_cap 再交 X）
        if fast_overtime:
            cur_f = scan.focus_raise_idx
            if cur_f is None:
                return AutoDecision(
                    actions=["R"],
                    reason=f"加时跳档唤醒调价焦点（{cur_my:,}→{lo_ok:,}）",
                    cooldown_sec=0.16,
                    request_fast_rescan_ms=140,
                    fast_input=True,
                )
            if need_raise:
                macro: List[str] = []
                if cur_my <= report.current_highest_bid:
                    # 实机规律：cur_my<=hb 时在 idx=1(+小步) 按第 1 下 A 会直接同步到 lo_min (=hb+small_inc)
                    if cur_f == 0:
                        macro.append("R")
                    elif cur_f == 2:
                        macro.append("L")
                    macro.append("A")  # 同步至 lo_min
                    rem_jump = max(0, lo_ok - lo_min)
                    if rem_jump >= big_inc and (lo_min + big_inc) <= bid_cap:
                        macro.extend(["R", "A"])  # 移至 idx=2(+大步) 一步跳高
                        est_next = lo_min + big_inc
                    else:
                        max_safe_extra = max(0, (bid_cap - lo_min) // max(1, small_inc))
                        extra_small = min(3, max_safe_extra, rem_jump // max(1, small_inc))
                        if extra_small > 0:
                            macro.extend(["A"] * extra_small)
                        est_next = lo_min + extra_small * small_inc
                else:
                    gap = max(small_inc, lo_ok - cur_my)
                    if gap >= big_inc and (cur_my + big_inc) <= bid_cap and (cur_my + big_inc) <= lo_ok:
                        if cur_f < 2:
                            macro.extend(["R"] * (2 - cur_f))
                        macro.append("A")
                        est_next = cur_my + big_inc
                    else:
                        max_safe_extra = max(0, (bid_cap - cur_my) // max(1, small_inc))
                        if max_safe_extra <= 0:
                            return AutoDecision(
                                reason=f"调高一档({cur_my + small_inc:,})将超上限 {bid_cap:,}，停手保本等分红"
                            )
                        extra_small = max(1, min(3, max_safe_extra, (gap + small_inc - 1) // max(1, small_inc)))
                        if cur_f == 0:
                            macro.append("R")
                        elif cur_f == 2:
                            macro.append("L")
                        macro.extend(["A"] * extra_small)
                        est_next = cur_my + extra_small * small_inc
                return AutoDecision(
                    actions=macro,
                    reason=f"⚡加时跳档极速宏 {cur_my:,}→约{est_next:,} (目标={lo_ok:,}，不含X核验后再交)",
                    cooldown_sec=0.18,
                    request_fast_rescan_ms=140,
                    fast_input=True,
                )
            # fast_overtime 下仅当真超过 bid_cap 才需要极速调低
            over = max(dec_abs, cur_my - bid_cap)
            clicks = max(1, min(3, (over + dec_abs - 1) // max(1, dec_abs)))
            macro_low: List[str] = (["L"] * cur_f) + (["A"] * clicks)
            return AutoDecision(
                actions=macro_low,
                reason=f"⚡加时拟出价超限({cur_my:,}>{bid_cap:,})，极速宏下调 {clicks} 档核验",
                cooldown_sec=0.18,
                request_fast_rescan_ms=140,
                fast_input=True,
            )

        # 3) 常规限价单：拟出价过低 -> 单步闭环调高至精确 lo_ok（严禁连按 A×2 或在 cur_my<=hb 时按 ++！）
        # 实机证实：当 cur_my <= hb 时在 +small_inc 上按第 1 下 A，游戏客户端会直接跳升至最低合法价 hb + small_inc；
        # 若连发 A×2 或盲按 ++，第 2 下会直接多顶一档 +250k 甚至顶穿 bid_cap！
        if need_raise:
            if cur_my <= report.current_highest_bid:
                # 客户端第 1 下 +small_inc 会直接跳到 lo_ok，严格单次只按 1 下后闭环复查！
                target_idx = 1
                step_v = small_inc
                clicks = 1
                est_next = lo_ok
            else:
                gap = max(small_inc, lo_ok - cur_my)
                if gap >= big_inc and (cur_my + big_inc) <= bid_cap and (cur_my + big_inc) <= lo_ok:
                    target_idx = 2
                    step_v = big_inc
                else:
                    target_idx = 1
                    step_v = small_inc
                if (cur_my + step_v) > bid_cap:
                    return AutoDecision(
                        reason=f"调高一档({cur_my + step_v:,})将超上限 {bid_cap:,}，停手保本等分红"
                    )
                clicks = 1
                est_next = cur_my + step_v
            return self._adjust_raise_button(
                cur_focus=scan.focus_raise_idx,
                target_idx=target_idx,
                clicks=clicks,
                desc=f"单步调高拟出价 {cur_my:,}→{est_next:,} (目标={lo_ok:,})",
                fast_overtime=fast_overtime,
            )

        # 4) 常规限价单：拟出价偏高 (> hi_ok 或 > bid_cap) -> 调低至精确安全区间
        over = max(dec_abs, cur_my - hi_ok)
        clicks = max(1, min(3, (over + dec_abs - 1) // dec_abs))
        return self._adjust_raise_button(
            cur_focus=scan.focus_raise_idx,
            target_idx=0,
            clicks=clicks,
            desc=f"调低拟出价 {cur_my:,}→{max(0, cur_my - clicks * dec_abs):,} (目标≤{hi_ok:,})",
            fast_overtime=fast_overtime,
        )

    @staticmethod
    def _adjust_raise_button(
        cur_focus: Optional[int],
        target_idx: int,
        clicks: int,
        desc: str,
        fast_overtime: bool = False,
    ) -> AutoDecision:
        if cur_focus is None:
            return AutoDecision(
                actions=["R"],
                reason=f"未见调价按钮焦点框，发 R 唤醒（{desc}）",
                cooldown_sec=0.30 if fast_overtime else 0.45,
                request_fast_rescan_ms=180 if fast_overtime else 220,
            )
        if cur_focus != target_idx:
            diff = target_idx - cur_focus
            btn = "R" if diff > 0 else "L"
            return AutoDecision(
                actions=[btn] * min(2, abs(diff)),
                reason=f"移调价焦点 {cur_focus}→{target_idx}（{desc}）",
                cooldown_sec=0.28 if fast_overtime else 0.42,
                request_fast_rescan_ms=180 if fast_overtime else 220,
            )
        return AutoDecision(
            actions=["A"] * clicks,
            reason=f"按 A×{clicks} {desc}",
            cooldown_sec=0.30 if fast_overtime else 0.48,
            request_fast_rescan_ms=180 if fast_overtime else 250,
        )

    def _pick_stable_clue_card(
        self,
        clickable: List[Any],
        cur_slot: Optional[int],
        min_surplus: Optional[int],
    ) -> Any:
        """
        防 A↔B 选卡乒乓滞后锁：
        - 正常优先选净盈余最高的卡 best_c；
        - 若当前焦点已落在某张过线好卡上，且与 best_c 净益差 <= 350（或本阶段已连续切焦点 >= 2 次仍未下手），
          直接锁定当前焦点卡果断按 A，彻底斩断两张相近好卡反复横跳！
        """
        best_c = max(clickable, key=lambda x: x.net_surplus)
        if cur_slot is not None and min_surplus is not None:
            cur_card = next((c for c in clickable if c.slot_pos == cur_slot), None)
            if cur_card is not None and cur_card.net_surplus >= min_surplus:
                if (best_c.net_surplus - cur_card.net_surplus <= 350) or (self._clue_move_streak >= 2):
                    return cur_card
        return best_c

    def _focus_and_click_card(
        self,
        cur_slot: Optional[int],
        target_slot: int,
        verb: str,
        card_desc: str,
    ) -> AutoDecision:
        """右侧 3 张线索卡视觉闭环定位：先对齐黄框，再确认点击 A"""
        if cur_slot is None:
            return AutoDecision(
                actions=["D"],
                reason=f"未检测到卡片黄框，发 D 唤醒焦点（目标 {card_desc}）",
                cooldown_sec=0.55,
                request_fast_rescan_ms=260,
            )
        if cur_slot != target_slot:
            self._clue_move_streak += 1
            diff = target_slot - cur_slot
            btn = "D" if diff > 0 else "U"
            steps = min(2, abs(diff))
            return AutoDecision(
                actions=[btn] * steps,
                reason=f"移动焦点：卡#{cur_slot} → 卡#{target_slot}（准备{verb} {card_desc}）",
                cooldown_sec=0.55,
                request_fast_rescan_ms=260,
            )
        self._clue_move_streak = 0
        return AutoDecision(
            actions=[self._key("card_confirm")],
            reason=f"黄框已锁定卡#{target_slot}，按 A {verb} {card_desc}",
            cooldown_sec=1.65,
            request_fast_rescan_ms=480,
        )

    def _decide_clue_history(self, scan: ScreenScanResult, phase_age: float) -> AutoDecision:
        """
        「已有线索」右侧抽屉视觉闭环处理器：
        - 仅在 vision_ocr 确凿检测到右顶栏「记录 + 表格」胶囊（phase == 'clue_history'）时调用；
        - 保证读完「记录」页全量线索（若 >= 10 行则额外向下滚屏补扫 1 次），随即发单次 B 关闭回到对局。
        """
        close_btn = self._key("clue_history_close")
        # 1) 万一落在「表格」页签，先按 LB 切回「记录」页签（最多切 1 次）
        if scan.clue_history_tab == "table" and self._clue_history_tab_switches < 1:
            self._clue_history_tab_switches += 1
            prev_tab_btn = self._key("clue_history_prev_tab")
            return AutoDecision(
                actions=[prev_tab_btn],
                reason=f"线索抽屉当前在【表格】页，按 {prev_tab_btn} 切回【记录】页核验",
                cooldown_sec=0.50,
                request_fast_rescan_ms=260,
            )

        # 2) 在「记录」页先等待滑入动画落稳 1 帧，确保 OCR 完整读出所有行（main_hud 已在调用前完成合入）
        if scan.clue_history_tab == "record":
            self._clue_history_record_frames += 1
            if self._clue_history_record_frames == 1 and phase_age < 0.25:
                return AutoDecision(
                    reason="线索抽屉滑入稳定中，复核记录列表...",
                    request_fast_rescan_ms=220,
                )
            # 若一屏排满 (>= 10 行)，向下滚动 1 次把隐藏在底部的线索也扫出来
            if scan.clue_history_row_count >= 10 and not self._clue_history_scrolled:
                self._clue_history_scrolled = True
                return AutoDecision(
                    actions=["D", "D", "D", "D"],
                    reason=f"线索记录达 {scan.clue_history_row_count} 行，下滚查看底部补充记录",
                    cooldown_sec=0.55,
                    request_fast_rescan_ms=280,
                )

        # 3) 记录已完整读取 -> 标记本局终局复核完成，发单次 B 安全关闭抽屉
        self._final_clue_audited = True
        self._clue_history_close_attempts += 1
        if self._clue_history_close_attempts > 3:
            return AutoDecision(
                actions=[close_btn],
                reason=f"线索抽屉关闭重试中（第 {self._clue_history_close_attempts} 次），发单次 {close_btn}",
                cooldown_sec=2.5,
                request_fast_rescan_ms=420,
            )
        return AutoDecision(
            actions=[close_btn],
            reason=f"已核验「已有线索」共 {scan.clue_history_row_count} 行（累计统计线索 {self._known_stat_clue_count} 条），按 {close_btn} 关闭抽屉进入出价",
            cooldown_sec=0.80,
            request_fast_rescan_ms=280,
        )

    def _decide_warehouse_pick(self, scan: ScreenScanResult, phase_age: float) -> AutoDecision:
        """
        获拍入库页（7列×2行=14格）闭环视觉状态机：
        - keep_rz_s：自动勾选全部红(Z)+金(S)藏品并取消普通绿/蓝/紫误勾，确认对齐后按 X 放入仓库
        - keep_z_only：仅自动勾选红(Z)藏品，其余卖成硬币
        - pause_on_rz_s：检测到红(Z)或金(S)时自动暂停等待用户手动挑，无红金则全卖
        - sell_all：不带出全部折算硬币（若检测到默认勾中的格子先取消再按 X）
        """
        cfg = self.config
        if not cfg.auto_settle_skip:
            return AutoDecision(reason="获拍入库页：已关闭自动过结算，等待用户手动挑选")

        if scan.warehouse_confirm_popup:
            return AutoDecision(
                actions=[self._key("warehouse_popup_yes")],
                reason="入库二次确认弹窗：按 A 确认放入仓库/结算",
                cooldown_sec=2.0,
                request_fast_rescan_ms=500,
            )

        # 初入页面等待 0.55s 让弹窗展开与默认焦点稳定
        if phase_age < 0.55:
            return AutoDecision(reason="获拍入库页展开中，静候界面稳定...")

        mode = cfg.warehouse_keep_mode
        slots = list(scan.warehouse_slots or [])
        non_empty = [s for s in slots if not s.empty]
        z_cnt = sum(1 for s in non_empty if s.rarity_code == "Z")
        s_cnt = sum(1 for s in non_empty if s.rarity_code == "S")
        chk_cnt = sum(1 for s in non_empty if s.checked)
        btn_x = self._key("warehouse_confirm")

        # 1) 出红金暂停手动挑模式
        if mode == "pause_on_rz_s" and (z_cnt > 0 or s_cnt > 0):
            return AutoDecision(
                reason=f"获拍入库页发现红Z={z_cnt}、金S={s_cnt}，按策略暂停等待用户手动挑选入库"
            )

        # 2) 确定当前可见槽位中需要保留的品质集合
        if mode == "keep_rz_s":
            want_rarities = {"Z", "S"}
        elif mode == "keep_z_only":
            want_rarities = {"Z"}
        else:
            # sell_all 或 pause_on_rz_s(无红金) -> 全部不勾选直接卖币
            want_rarities = set()

        # 3) 安全阀：防极端识别抖动或超多格导致无限滞留
        safety_force_submit = (self._warehouse_step_count >= 28) or (phase_age >= 42.0)

        # 4) 计算当前可见 14 格中所有“勾选态与目标态不符”的待操作槽位
        todo = []
        if non_empty and not safety_force_submit:
            for s in non_empty:
                want_chk = (s.rarity_code in want_rarities)
                if s.checked != want_chk and self._warehouse_toggle_tries.get(s.slot_idx, 0) < 2:
                    todo.append((s, want_chk))

        if todo:
            self._warehouse_step_count += 1
            cur_idx = scan.warehouse_focus_idx
            if cur_idx is None:
                # 若当前帧焦点绿黄框尚未显现，先轻按一次 L 唤醒焦点（不会误勾）
                return AutoDecision(
                    actions=["L"],
                    reason=f"入库页未检测到焦点外框，发 L 唤醒焦点（待调整 {len(todo)} 格）",
                    cooldown_sec=0.55,
                    request_fast_rescan_ms=300,
                )
            cur_r, cur_c = divmod(cur_idx, 7)
            target_slot, want_chk = min(
                todo,
                key=lambda item: (abs(item[0].row - cur_r) + abs(item[0].col - cur_c), item[0].slot_idx),
            )
            rar_lbl = {"Z": "红Z", "S": "金S", "A": "紫A", "B": "蓝B", "C": "绿C"}.get(
                target_slot.rarity_code or "", "普通"
            )
            verb = "勾选入库" if want_chk else "取消勾选"

            if cur_idx == target_slot.slot_idx:
                self._warehouse_toggle_tries[target_slot.slot_idx] = (
                    self._warehouse_toggle_tries.get(target_slot.slot_idx, 0) + 1
                )
                return AutoDecision(
                    actions=["A"],
                    reason=f"入库页已对准格#{target_slot.slot_idx + 1}({rar_lbl})，按 A {verb}",
                    cooldown_sec=0.65,
                    request_fast_rescan_ms=360,
                )

            dr = target_slot.row - cur_r
            dc = target_slot.col - cur_c
            moves: List[str] = []
            if dr != 0:
                moves.append("D" if dr > 0 else "U")
            else:
                step_btn = "R" if dc > 0 else "L"
                step_n = min(3, abs(dc))
                for k in range(step_n):
                    if k > 0:
                        moves.append("WAIT:130")
                    moves.append(step_btn)
            return AutoDecision(
                actions=moves,
                reason=f"入库页移动焦点 ({cur_r + 1},{cur_c + 1})→({target_slot.row + 1},{target_slot.col + 1})（准备{verb} {rar_lbl}）",
                cooldown_sec=0.55,
                request_fast_rescan_ms=320,
            )

        # 5) 若当前 14 格全满且需要留红/金，试探向下滚一行检查是否有第 3 行隐藏物品（最多探 2 次）
        if (
            want_rarities
            and len(non_empty) == 14
            and not safety_force_submit
            and self._warehouse_scroll_probes < 2
        ):
            cur_idx = scan.warehouse_focus_idx
            if cur_idx is not None and cur_idx < 7:
                self._warehouse_step_count += 1
                return AutoDecision(
                    actions=["D"],
                    reason="入库页 14 格已满，先下移至第 2 行准备检查下方是否有更多红/金",
                    cooldown_sec=0.55,
                    request_fast_rescan_ms=300,
                )
            self._warehouse_scroll_probes += 1
            self._warehouse_step_count += 1
            return AutoDecision(
                actions=["D"],
                reason=f"入库页 14 格已满，向下试探第 {self._warehouse_scroll_probes + 2} 行（检查隐藏红/金）",
                cooldown_sec=0.65,
                request_fast_rescan_ms=360,
            )

        # 6) 全部目标格对齐完毕 -> 按 X 放入仓库/结算！
        # 防研究站仓库满格死循环：若已勾选红/金且连续按 X >= 4 次仍停在仓库页，立即安全停机提醒用户清仓库
        if self._warehouse_retry_idx >= 4 and chk_cnt > 0 and want_rarities:
            return AutoDecision(
                stop_reason=f"入库页连续按 {btn_x} 未通过（已勾 {chk_cnt} 件，可能研究站仓库已满），已暂停避免误卖红/金"
            )
        self._warehouse_retry_idx += 1
        summary_tag = (
            f"已留红Z={z_cnt}/金S={s_cnt}（实勾 {chk_cnt} 件）"
            if want_rarities
            else "无留库目标，全部折算硬币"
        )
        return AutoDecision(
            actions=[btn_x],
            reason=f"获拍入库页对齐完成（{summary_tag}），按 {btn_x} 放入仓库并结算",
            cooldown_sec=2.0,
            request_fast_rescan_ms=520,
        )
