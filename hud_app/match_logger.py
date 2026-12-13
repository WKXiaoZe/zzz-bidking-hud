# -*- coding: utf-8 -*-
r"""
迷宫诡域：拍卖大亨 (ZenkovBidKing) 对局生命周期锚点状态机与黑匣子日志系统
功能：
1. 基于画面视觉/OCR 锚点自动判定：
   - 对局开始 (MATCH_START: 进入第1回合 / 从结算或大厅切入新局)
   - 阶段流转 (ROUND_1~4 线索购买 / 公共线索 / 线索拍卖 -> 最终拍卖)
   - 对局结束 (MATCH_END: 出现 BID WON / 盲盒价值 / 获拍者花费 / 获拍者收益 / 下一步 弹窗)
2. 自动提取开箱结算真值 (盲盒价值、获拍者花费、获拍者收益、获拍者昵称)，与赛前最后一次有效 HUD 估值做偏差复盘
3. 落盘保存：
   - logs/matches_summary.jsonl (结构化每局汇总)
   - logs/matches_summary.tsv   (Excel/记事本可直接打开的对账表)
   - logs/matches/<match_id>/events.jsonl + 关键帧截图 (.jpg)
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

DATA_ROOT = Path(__file__).resolve().parent.parent
LOGS_ROOT = DATA_ROOT / "logs"
MATCHES_DIR = LOGS_ROOT / "matches"
SUMMARY_JSONL = LOGS_ROOT / "matches_summary.jsonl"
SUMMARY_TSV = LOGS_ROOT / "matches_summary.tsv"
STAGE_ENTRY_FEES = {1: 0, 2: 50_000, 3: 100_000}


@dataclass
class ActiveMatchSession:
    match_id: str
    start_ts: str
    stage_id: int = 2
    stage_name: str = "新贵场"
    last_round: int = 1
    last_phase: str = "clue_buy"
    last_sunk_cost: int = 0
    phases_seen: List[str] = field(default_factory=list)
    # 赛前最后一次有效估值快照（进入 settlement 弹窗前的最终参考，用于对比真值复盘）
    pre_settle_ev: int = 0
    pre_settle_safe_bid: int = 0
    pre_settle_ceiling: int = 0
    pre_settle_highest_bid: int = 0
    pre_settle_visible_slots: int = 0
    wallet_start: Optional[int] = None
    stat_clues_texts: List[str] = field(default_factory=list)
    settled: bool = False
    settled_box_value: Optional[int] = None
    settled_my_profit: Optional[int] = None


class MatchLifecycleLogger:
    def __init__(self, logs_root: Optional[Path] = None, persist_disk: bool = True) -> None:
        self.logs_root = logs_root or LOGS_ROOT
        self.matches_dir = self.logs_root / "matches"
        self.summary_jsonl = self.logs_root / "matches_summary.jsonl"
        self.summary_tsv = self.logs_root / "matches_summary.tsv"
        self.persist_disk = persist_disk
        if self.persist_disk:
            self.logs_root.mkdir(parents=True, exist_ok=True)
            self.matches_dir.mkdir(parents=True, exist_ok=True)
        self.current: Optional[ActiveMatchSession] = None
        self.last_anchor_state: str = "idle"     # idle | lobby | in_match | settlement
        self._last_saved_phase_key: str = ""
        self.manual_mode: bool = False           # 默认启用精细多锚点自动起止转场（同时保留【▶ 开始新局 / 🏁 结束本局】按钮随时强制接管）

    # ------------------------------------------------------------------
    # 手动按钮精确控制起止 API
    # ------------------------------------------------------------------
    def is_recording_active(self) -> bool:
        return self.current is not None and not self.current.settled

    def manual_start_match(
        self,
        stage_id: int = 2,
        pending_settle_scan: Any = None,
        pending_settle_bgr: Optional[np.ndarray] = None,
    ) -> str:
        """用户点击【▶ 开始新局】：若上一局未点结束且已有记录，先自动归档上一局，再干净开启新局"""
        if self.current is not None and not self.current.settled and len(self.current.phases_seen) > 0:
            self._finalize_settlement(
                pending_settle_scan,
                pending_settle_bgr,
                update_existing=False,
                fallback_note="未点结束(开新局自动归档)",
            )
        self._start_session(stage_id=stage_id)
        self.last_anchor_state = "in_match"
        assert self.current is not None
        return self.current.match_id

    def manual_end_match(
        self,
        scan: Any = None,
        bgr_frame: Optional[np.ndarray] = None,
        stage_id: int = 2,
    ) -> Dict[str, Any]:
        """用户点击【🏁 结束本局】：抓取结算画面并正式归档本局日志，随后进入待命状态"""
        if self.current is None:
            self._start_session(stage_id=stage_id)
        assert self.current is not None
        already = self.current.settled
        summary = self._finalize_settlement(
            scan,
            bgr_frame,
            update_existing=already,
            fallback_note="手动结束归档",
        )
        self.last_anchor_state = "settlement"
        return summary

    # ------------------------------------------------------------------
    # 核心生命周期步进判定
    # ------------------------------------------------------------------
    def on_frame_scanned(
        self,
        scan: Any,
        bgr_frame: Optional[np.ndarray] = None,
        fallback_stage_id: Optional[int] = None,
    ) -> str:
        """
        根据最新一帧 ScreenScanResult 的画面锚点判断生命周期事件：
        返回值:
          - 'new_match'     : 检测到新开一局（调用方应立刻清空上一局残留线索与网格）
          - 'in_match'      : 同一局正常推进中
          - 'match_settled' : 刚进入开箱结算画面（首次触发结算落盘）
          - 'already_settled': 仍停留在结算画面（保持冻结，不重复落盘）
          - 'lobby_or_idle' : 处于场次大厅/角色选择/非对局画面
        """
        phase = scan.phase

        # 0) 1.5秒跨回合金色横幅过场动画帧 / 抢拍二次确认弹窗 / 竞价过低等提示弹窗直接跳过，绝不写入日志或污染网格
        if phase in ("transition", "flash_confirm", "notice_popup", "exit_confirm"):
            return "transition"

        # 手动按钮控制模式：绝不自动切碎对局、绝不自动提前锁死结算，100% 听用户按钮指令
        if self.manual_mode:
            if self.current is None or self.current.settled:
                return "manual_waiting_start"
            if phase in ("settlement", "warehouse_pick", "reward_popup"):
                return "manual_settle_preview"
            if phase in ("lobby", "role_select", "matching", "match_ready"):
                return "lobby_or_idle"
            sunk_ok = (
                scan.sunk_cost is not None
                and (scan.sunk_cost == 0 or (scan.sunk_cost >= 500 and scan.sunk_cost % 100 == 0))
            )
            has_anchor = (
                (scan.round_num is not None)
                or (scan.ref_min_value is not None)
                or (phase in ("clue_buy", "clue_public", "clue_auction", "flash_bid", "final_auction"))
                or (sunk_ok and scan.wallet_coins is not None)
            )
            return "in_match" if has_anchor else "lobby_or_idle"

        # 1) 大厅 / 选代理人 / 匹配排队 / 匹配确认弹窗
        if phase in ("lobby", "role_select", "matching", "match_ready"):
            # 若上一局已打过但玩家手快跳过结算直接回到大厅，自动为上一局补归档（不附带大厅误截图）
            if self.current is not None and not self.current.settled and len(self.current.phases_seen) > 0:
                self._finalize_settlement(
                    None,
                    None,
                    update_existing=False,
                    fallback_note="回到大厅(自动归档上一局)",
                )
            self.last_anchor_state = "lobby"
            return "lobby_or_idle"

        # 2) 对局结算弹窗锚点 (BID WON / BID LOST)、获拍入库页 (warehouse_pick) 与获得硬币确认弹窗 (reward_popup)
        if phase in ("warehouse_pick", "reward_popup"):
            if self.current is not None and not self.current.settled:
                note = "获拍入库页(自动归档)" if phase == "warehouse_pick" else "获得硬币弹窗(自动归档)"
                self._finalize_settlement(None, None, update_existing=False, fallback_note=note)
            if phase == "warehouse_pick" and not getattr(scan, "warehouse_confirm_popup", False):
                self.save_warehouse_snapshot(
                    bgr_frame=bgr_frame,
                    slots=getattr(scan, "warehouse_slots", None) or [],
                )
            self.last_anchor_state = "settlement"
            return "already_settled"

        if phase == "settlement":
            if self.current is None and self.last_anchor_state != "settlement":
                self._start_session(stage_id=scan.stage_id or fallback_stage_id or 2)
            if self.current is not None:
                new_bv = scan.settle_box_value
                if not self.current.settled:
                    self._finalize_settlement(scan, bgr_frame, update_existing=False)
                    self.last_anchor_state = "settlement"
                    return "match_settled"
                # 结算前1.5秒盲盒价值有数字滚动动画(如先滚到1,365再停在最终真值)，滚动完成后自动刷新覆盖落盘记录！
                new_my_pf = getattr(scan, "settle_my_profit", None)
                need_refresh_bv = (new_bv is not None and new_bv >= 50000 and new_bv != self.current.settled_box_value)
                need_refresh_my = (new_my_pf is not None and new_my_pf != self.current.settled_my_profit)
                if need_refresh_bv or need_refresh_my:
                    self._finalize_settlement(scan, bgr_frame, update_existing=True)
                    self.last_anchor_state = "settlement"
                    return "match_settled"
            self.last_anchor_state = "settlement"
            return "already_settled"

        # 3) 对局进行中锚点 (clue_buy / clue_public / clue_auction / clue_phase / final_auction)
        # 必须满足至少一项真实游戏内锚点(有回合号、有参考估值、明确阶段标题、或合法硬币整数投入+右上角钱包)，过滤切屏残影
        sunk_is_valid_coin = (
            scan.sunk_cost is not None
            and (scan.sunk_cost == 0 or (scan.sunk_cost >= 500 and scan.sunk_cost % 100 == 0))
        )
        has_valid_game_anchor = (
            (scan.round_num is not None)
            or (scan.ref_min_value is not None)
            or (phase in ("clue_buy", "clue_public", "clue_auction", "flash_bid", "final_auction"))
            or (sunk_is_valid_coin and scan.wallet_coins is not None)
        )
        if not has_valid_game_anchor:
            return "lobby_or_idle"

        if phase in ("clue_buy", "clue_public", "clue_auction", "clue_phase", "flash_bid", "final_auction"):
            # 结算弹窗关闭瞬间会露出 ~0.5 秒旧局已结束的 final_auction(倒计时0) 底板残影，绝不能误判为新开一局！
            if self.last_anchor_state == "settlement" and phase == "final_auction":
                return "already_settled"

            is_new = False
            # 严禁将 None 默认当成 1（否则切入最终拍卖或回合过场动画时会误判为跳回第1回合而切碎对局！）
            explicit_round = scan.round_num
            cur_sunk = scan.sunk_cost

            if self.current is None or self.current.settled or self.last_anchor_state in ("lobby", "settlement"):
                is_new = True
            elif explicit_round == 1 and (self.current.last_round >= 2 or self.current.last_phase == "final_auction"):
                # 顶部胶囊明确读到汉字「第1回合」且此前已在第2~4回合或最终拍卖 -> 100% 是新开一局！
                is_new = True
            elif (
                explicit_round == 1
                and phase == "clue_buy"
                and cur_sunk is not None
                and self.current.last_sunk_cost >= 10000
                and cur_sunk <= 6000
            ):
                is_new = True

            if is_new:
                # 若上一局玩家极速跳过结算界面导致尚未归档，自动先将上一局归档保存，绝不把两局拼成一局！
                if self.current is not None and not self.current.settled and len(self.current.phases_seen) > 0:
                    self._finalize_settlement(
                        None,
                        None,
                        update_existing=False,
                        fallback_note="快速连开(自动归档上一局)",
                    )
                self._start_session(stage_id=scan.stage_id or fallback_stage_id or 2)
                self.last_anchor_state = "in_match"
                return "new_match"

            self.last_anchor_state = "in_match"
            return "in_match"

        return "lobby_or_idle"

    def record_valuation_step(
        self,
        scan: Any,
        report: Any,
        bgr_frame: Optional[np.ndarray] = None,
        all_stat_clues: Optional[List[Any]] = None,
        effective_grid_items: Optional[List[Any]] = None,
    ) -> None:
        """在对局进行中，每当阶段切换或获得新线索时记录一条事件日志与关键帧截图"""
        if self.current is None or self.current.settled:
            return
        if scan.phase == "settlement":
            return

        cur = self.current
        cur.stage_id = report.stage_id
        cur.stage_name = report.stage_name
        if scan.round_num:
            cur.last_round = scan.round_num
        cur.last_phase = scan.phase
        wc_cur = getattr(scan, "wallet_coins", None)
        if cur.wallet_start is None and wc_cur is not None and int(wc_cur) > 0:
            cur.wallet_start = int(wc_cur)
        if scan.sunk_cost is not None and 0 <= scan.sunk_cost <= 500_000:
            # 仅在线索/抢拍阶段记录沉没投入；终局获拍瞬间游戏会把成交价叠加进右上角「本局投入」，避免污染线索投入统计
            if scan.phase != "final_auction" or (cur.last_sunk_cost == 0 and scan.sunk_cost < 50_000):
                cur.last_sunk_cost = max(cur.last_sunk_cost, int(scan.sunk_cost))

        eff_slots = len(effective_grid_items) if effective_grid_items is not None else len(scan.grid_items)

        # 实时刷新赛前最后一次有效估值快照：
        # 终局倒计时 <=2 秒或被落锤/开箱白光遮挡导致 countdown_sec=None 时，一律视为白光瞬态帧，禁止覆盖赛前快照！
        cd = getattr(scan, "countdown_sec", None)
        is_settle_flash = (
            (scan.phase == "final_auction" and (cd is None or cd <= 2))
            or bool(getattr(scan, "grid_animating", False))
        )
        if not is_settle_flash or cur.pre_settle_ev <= 0:
            cur.pre_settle_ev = report.ev_total
            cur.pre_settle_safe_bid = report.safe_bid_target
            cur.pre_settle_ceiling = report.walk_away_ceiling
            cur.pre_settle_visible_slots = eff_slots
        if report.current_highest_bid > 0:
            cur.pre_settle_highest_bid = report.current_highest_bid
        clues_src = all_stat_clues if all_stat_clues is not None else (scan.stat_clues or [])
        cur.stat_clues_texts = [c.raw_text for c in clues_src]

        phase_key = f"R{cur.last_round}_{scan.phase}_slots{eff_slots}_clues{len(cur.stat_clues_texts)}_hb{report.current_highest_bid}"
        if phase_key == self._last_saved_phase_key:
            return
        self._last_saved_phase_key = phase_key

        tag = f"R{cur.last_round}_{scan.phase}"
        if tag not in cur.phases_seen:
            cur.phases_seen.append(tag)

        if not self.persist_disk:
            return

        mdir = self.matches_dir / cur.match_id
        mdir.mkdir(parents=True, exist_ok=True)

        img_rel = None
        if bgr_frame is not None and bgr_frame.size > 0:
            clue_sfx = f"_c{len(cur.stat_clues_texts)}" if cur.stat_clues_texts else ""
            img_name = f"{len(cur.phases_seen):02d}_{tag}{clue_sfx}.jpg"
            img_path = mdir / img_name
            if not img_path.exists():
                self._imwrite_unicode(img_path, bgr_frame)
            img_rel = img_name

        event = {
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "round": cur.last_round,
            "phase": scan.phase,
            "stage_id": cur.stage_id,
            "sunk_cost": scan.sunk_cost,
            "wallet_coins": getattr(scan, "wallet_coins", None),
            "countdown_sec": getattr(scan, "countdown_sec", None),
            "bids_left": getattr(scan, "final_bids_left", None),
            "my_leading": bool(getattr(scan, "my_leading_final", False)),
            "opp_bids": list(getattr(scan, "final_opponent_bids", None) or []),
            "ref_range": [scan.ref_min_value, scan.ref_max_value],
            "highest_bid": report.current_highest_bid,
            "visible_slots": eff_slots,
            "stat_clues": cur.stat_clues_texts,
            "candidate_cards": [
                {
                    "slot": ca.slot_label,
                    "name": ca.name_cn,
                    "price": ca.button_price,
                    "fair": ca.fair_value,
                    "verdict": ca.verdict_tag,
                }
                for ca in (report.card_advices or [])
            ],
            "ev_total": report.ev_total,
            "safe_bid": report.safe_bid_target,
            "walk_away": report.walk_away_ceiling,
            "headline": report.action_headline,
            "keyframe": img_rel,
        }
        with open(mdir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # 结算落盘与历史读取
    # ------------------------------------------------------------------
    def _start_session(self, stage_id: int) -> None:
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_mid = f"{now_str}_S{stage_id}"
        mid = base_mid
        seq = 2
        while (self.current is not None and self.current.match_id == mid) or (
            self.persist_disk and (self.matches_dir / mid).exists()
        ):
            mid = f"{base_mid}_{seq}"
            seq += 1
        st_names = {1: "大众场", 2: "新贵场", 3: "富豪场"}
        self.current = ActiveMatchSession(
            match_id=mid,
            start_ts=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            stage_id=stage_id,
            stage_name=st_names.get(stage_id, "新贵场"),
        )
        self._last_saved_phase_key = ""

    def save_warehouse_snapshot(
        self,
        bgr_frame: Optional[np.ndarray],
        slots: List[Any],
        note: str = "",
    ) -> None:
        """在获拍入库页自动补存 99b_WAREHOUSE.jpg 原图与 14 格红/金识别明细，便于复盘与核对"""
        if not self.persist_disk or self.current is None:
            return
        mdir = self.matches_dir / self.current.match_id
        mdir.mkdir(parents=True, exist_ok=True)
        img_path = mdir / "99b_WAREHOUSE.jpg"
        if bgr_frame is not None and bgr_frame.size > 0 and not img_path.exists():
            self._imwrite_unicode(img_path, bgr_frame)
        if slots:
            non_empty = [s for s in slots if not getattr(s, "empty", True)]
            snap = {
                "match_id": self.current.match_id,
                "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "item_count": len(non_empty),
                "z_count": sum(1 for s in non_empty if getattr(s, "rarity_code", None) == "Z"),
                "s_count": sum(1 for s in non_empty if getattr(s, "rarity_code", None) == "S"),
                "checked_count": sum(1 for s in non_empty if getattr(s, "checked", False)),
                "note": note,
                "slots": [
                    {
                        "idx": getattr(s, "slot_idx", 0),
                        "row": getattr(s, "row", 0),
                        "col": getattr(s, "col", 0),
                        "empty": bool(getattr(s, "empty", True)),
                        "rarity": getattr(s, "rarity_code", None),
                        "checked": bool(getattr(s, "checked", False)),
                        "focused": bool(getattr(s, "focused", False)),
                    }
                    for s in slots
                ],
            }
            with open(mdir / "warehouse_snapshot.json", "w", encoding="utf-8") as f:
                json.dump(snap, f, ensure_ascii=False, indent=2)

    def _finalize_settlement(
        self,
        scan: Any,
        bgr_frame: Optional[np.ndarray],
        update_existing: bool = False,
        fallback_note: str = "未知",
    ) -> Dict[str, Any]:
        assert self.current is not None
        cur = self.current
        cur.settled = True
        true_val = getattr(scan, "settle_box_value", None) if scan is not None else None
        spend = getattr(scan, "settle_winner_spend", None) if scan is not None else None
        profit = getattr(scan, "settle_winner_profit", None) if scan is not None else None
        winner = (getattr(scan, "settle_winner_name", None) if scan is not None else None) or fallback_note
        my_won = getattr(scan, "settle_my_won", None) if scan is not None else None
        ocr_my_profit = getattr(scan, "settle_my_profit", None) if scan is not None else None

        entry_fee = STAGE_ENTRY_FEES.get(cur.stage_id, 0)
        my_sunk_cost = int(cur.last_sunk_cost or 0)
        # 优先使用结算弹窗 1P 官方实测净收益，缺失时按官方精确公式回退推导
        my_net_profit: Optional[int] = ocr_my_profit
        if my_net_profit is None:
            if my_won is True and profit is not None:
                my_net_profit = int(profit)
            elif my_won is False and profit is not None:
                dividend = max(0, -int(profit)) // 4
                my_net_profit = dividend - entry_fee - my_sunk_cost

        if true_val is not None:
            cur.settled_box_value = true_val
        if my_net_profit is not None:
            cur.settled_my_profit = my_net_profit
        end_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        mdir = self.matches_dir / cur.match_id
        if self.persist_disk:
            mdir.mkdir(parents=True, exist_ok=True)
            is_real_settle = (scan is not None and getattr(scan, "phase", None) == "settlement")
            if is_real_settle and bgr_frame is not None and bgr_frame.size > 0:
                self._imwrite_unicode(mdir / "99_SETTLEMENT.jpg", bgr_frame)

        ev_diff = (cur.pre_settle_ev - true_val) if (true_val and cur.pre_settle_ev) else None
        ev_err_pct = round(ev_diff * 100.0 / true_val, 1) if (ev_diff is not None and true_val > 0) else None

        summary = {
            "match_id": cur.match_id,
            "start_ts": cur.start_ts,
            "end_ts": end_ts,
            "stage_id": cur.stage_id,
            "stage_name": cur.stage_name,
            "phases_seen": cur.phases_seen,
            "pre_settle_visible_slots": cur.pre_settle_visible_slots,
            "stat_clues": cur.stat_clues_texts,
            "pre_settle_ev": cur.pre_settle_ev,
            "pre_settle_safe_bid": cur.pre_settle_safe_bid,
            "pre_settle_ceiling": cur.pre_settle_ceiling,
            "final_naked_bid": cur.pre_settle_highest_bid,
            "wallet_start": cur.wallet_start,
            "true_box_value": true_val,
            "winner_name": winner,
            "winner_spend": spend,
            "winner_profit": profit,
            "my_won": my_won,
            "entry_fee": entry_fee,
            "my_sunk_cost": my_sunk_cost,
            "my_net_profit": my_net_profit,
            "ev_diff": ev_diff,
            "ev_err_pct": ev_err_pct,
        }

        if not self.persist_disk:
            return summary

        with open(mdir / "settlement_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        # 若是数字滚动动画结束后刷新同一局的真值，原地替换汇总文件最后一行，不产生重复行
        existing_rows: List[Dict[str, Any]] = []
        if self.summary_jsonl.exists():
            try:
                with open(self.summary_jsonl, "r", encoding="utf-8") as f:
                    existing_rows = [json.loads(ln) for ln in f if ln.strip()]
            except Exception:
                existing_rows = []
        if update_existing and existing_rows and existing_rows[-1].get("match_id") == cur.match_id:
            existing_rows[-1] = summary
        else:
            existing_rows.append(summary)

        self._write_summary_files(existing_rows)
        return summary

    def _write_summary_files(self, rows: List[Dict[str, Any]]) -> None:
        with open(self.summary_jsonl, "w", encoding="utf-8") as f:
            for r_obj in rows:
                f.write(json.dumps(r_obj, ensure_ascii=False) + "\n")

        with open(self.summary_tsv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow([
                "对局ID", "结束时间", "场次", "赛前估价", "稳赚买价", "生死红线",
                "开箱真值", "估价偏差%", "获拍者", "是否获拍", "我方投入(含门票)",
                "我的净收益", "获拍总花费", "获拍者收益", "本局线索数",
            ])
            for r_obj in rows:
                er_p = r_obj.get("ev_err_pct")
                my_won = r_obj.get("my_won")
                won_str = "获拍" if my_won is True else ("未拍" if my_won is False else "")
                my_spend = r_obj.get("winner_spend") if my_won is True else (
                    (r_obj.get("entry_fee", 0) or 0) + (r_obj.get("my_sunk_cost", 0) or 0)
                    if (r_obj.get("entry_fee") is not None or r_obj.get("my_sunk_cost") is not None)
                    else ""
                )
                my_pf = r_obj.get("my_net_profit")
                w.writerow([
                    r_obj.get("match_id", ""),
                    r_obj.get("end_ts", ""),
                    r_obj.get("stage_name", ""),
                    r_obj.get("pre_settle_ev", 0),
                    r_obj.get("pre_settle_safe_bid", 0),
                    r_obj.get("pre_settle_ceiling", 0),
                    r_obj["true_box_value"] if r_obj.get("true_box_value") is not None else "",
                    f"{er_p:+.1f}%" if er_p is not None else "",
                    r_obj.get("winner_name", ""),
                    won_str,
                    my_spend,
                    my_pf if my_pf is not None else "",
                    r_obj["winner_spend"] if r_obj.get("winner_spend") is not None else "",
                    r_obj["winner_profit"] if r_obj.get("winner_profit") is not None else "",
                    len(r_obj.get("stat_clues") or []),
                ])

    @staticmethod
    def load_all_summaries() -> List[Dict[str, Any]]:
        if not SUMMARY_JSONL.exists():
            return []
        rows: List[Dict[str, Any]] = []
        try:
            with open(SUMMARY_JSONL, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        rows.append(json.loads(s))
        except Exception:
            pass
        return rows

    @staticmethod
    def compute_profit_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """统计全部 / 当日 / 近10局的我方净收益与获拍情况（输入按时间正序）"""
        valid = [r for r in rows if r.get("my_net_profit") is not None]
        today_str = datetime.now().strftime("%Y-%m-%d")
        today_valid = [r for r in valid if str(r.get("end_ts", "")).startswith(today_str)]
        recent10 = valid[-10:]
        total_net = sum(int(r["my_net_profit"]) for r in valid)
        today_net = sum(int(r["my_net_profit"]) for r in today_valid)
        recent10_net = sum(int(r["my_net_profit"]) for r in recent10)
        won_cnt = sum(1 for r in valid if r.get("my_won") is True)
        pos_cnt = sum(1 for r in valid if int(r["my_net_profit"]) > 0)
        return {
            "total_rows": len(rows),
            "valid_count": len(valid),
            "total_net": total_net,
            "avg_net": int(round(total_net / len(valid))) if valid else 0,
            "today_count": len(today_valid),
            "today_net": today_net,
            "recent10_count": len(recent10),
            "recent10_net": recent10_net,
            "won_count": won_cnt,
            "positive_count": pos_cnt,
        }

    @staticmethod
    def load_recent_summaries(limit: int = 50) -> List[Dict[str, Any]]:
        if not SUMMARY_JSONL.exists():
            return []
        rows: List[Dict[str, Any]] = []
        try:
            with open(SUMMARY_JSONL, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        rows.append(json.loads(s))
        except Exception:
            pass
        return list(reversed(rows[-limit:]))

    @staticmethod
    def _imwrite_unicode(path: Path, bgr: np.ndarray) -> None:
        try:
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                buf.tofile(str(path))
        except Exception:
            pass
