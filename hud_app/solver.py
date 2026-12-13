# -*- coding: utf-8 -*-
"""
迷宫诡域：拍卖大亨 (ZenkovBidKing) 贝叶斯后验估值与博弈决策引擎
核心能力：
1. 融合场次盲盒池先验 (9 个子池品质分布 + 总价上下界) 与 6 大品类主题先验 (25% vs 15% 贝叶斯更新)
2. 区分「实线已知轮廓槽位」、「虚线未知轮廓槽位」与「未揭示黑格隐藏容量 (90~118格)」
3. 精确施加 39 条数值统计线索硬约束/似然权重 (总账直接锁死对应子集总值，全库透视+全仓格价精确锁死全箱价值)
4. 基于沉没成本剥离与 25% 对手溢价分红机制，计算最优停手上限、稳健建议报价、抢拍 EV 与高性价比线索推荐
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy.optimize import linprog as _scipy_linprog
except Exception:
    _scipy_linprog = None

from vision_ocr import ALL_IN_ONE_JSON, CandidateClueOption, ParsedStatClue, RecognizedGridItem

RARITY_ORDER = {"C": 1, "B": 2, "A": 3, "S": 4, "Z": 5}
ID_TO_RARITY = {v: k for k, v in RARITY_ORDER.items()}


def get_clue_surplus_threshold(bid_style: str, stage_id: int, phase: str) -> Optional[int]:
    """统一返回 HUD 推荐横幅与自动手柄共用的线索净盈余买入/竞价门槛（None=零成本模式仅领免费卡）"""
    if bid_style == "zero_cost":
        return None
    if bid_style == "frugal":
        if phase == "clue_auction":
            return 700 if stage_id == 1 else 300
        return 600 if stage_id == 1 else 250
    return -80


@dataclass
class CandidateCardAdvice:
    slot_pos: int
    slot_label: str
    clue_id: int
    star: int
    name_cn: str
    button_price: int
    fair_value: int
    net_surplus: int
    available: bool
    my_leading: bool
    verdict_tag: str                 # "✅首选" | "🟡备选" | "❌别碰" | "🔒已购/领先"
    reason: str


@dataclass
class SlotValuation:
    slot_index: int
    row: int
    col: int
    label: str
    shape_known: bool
    rarity_code: Optional[str]
    category_name: Optional[str]
    ev: float
    min_val: int
    max_val: int
    expected_cells: float
    candidate_count: int
    top_candidates: List[Dict[str, Any]] = field(default_factory=list)
    carry_out_prob: float = 0.0


@dataclass
class ValuationReport:
    stage_id: int
    stage_name: str
    all_shapes_revealed: bool
    visible_slot_count: int
    known_expected_cells: float
    hidden_expected_cells: float
    theme_posterior: Dict[str, float]          # {品类中文名: 主题后验概率}

    # 全箱总价值后验分布
    ev_total: int
    std_total: int
    p10_total: int
    p25_total: int
    p50_total: int
    p75_total: int
    p90_total: int
    hard_min_total: int
    hard_max_total: int
    visible_ev_sum: int
    hidden_ev_sum: int

    # 博弈竞拍建议
    sunk_cost: int
    current_highest_bid: int
    my_bid: int
    walk_away_ceiling: int                     # 博弈最优停手上限 E[V] - 0.25*E[max(0, P_opp - V)]
    safe_bid_target: int                       # 稳健建议报价上限 (约 P35 / 带风险折价)
    expected_pass_dividend: int                # 若此时停手让当前最高价成交，预计获得的 25% 溢价分红
    expected_next_bid_profit: int              # 若加一档报价并成交的增量期望净利 (不含沉没成本)
    next_min_raise_bid: int
    action_headline: str                       # 核心一句话操作指令
    action_detail: str                         # 详细推导依据
    action_level: str                          # 'strong_bid' | 'cautious_bid' | 'pass_dividend' | 'stop_loss' | 'clue_advice'

    # 抢拍建议与线索购买建议
    flash_bid_fee: Optional[int]
    flash_bid_ev_advantage: Optional[int]
    flash_bid_advice: str
    clue_recommendations: List[str]

    # 槽位明细与可带出迷宫诡域高价值藏品
    slot_valuations: List[SlotValuation]
    carry_out_highlights: List[Dict[str, Any]]
    card_advices: List[CandidateCardAdvice] = field(default_factory=list)
    should_flash_bid: bool = False
    my_leading_final: bool = False
    lp_min_total: Optional[int] = None
    lp_max_total: Optional[int] = None
    lp_relax_level: int = -1


class BidKingBayesianSolver:
    # 吸收社区版二维几何-价值联合先验规律 (cells^-alpha * val^-beta) 并经全量实机分场次校准：
    # - alpha_within: 桶内小件几何偏好，压低未知轮廓虚线格与黑格的大件虚高比例；
    # - alpha_cross: 跨品质装箱面积排斥 (大件平均占格越大的品质在 12x10 不可旋转装箱中存活率越低)；
    # - beta: 分场次 x 分品质价格衰减指数 (高价大件更易触发子池总价截断被拒绝采样)。
    STAGE_PRIOR_PROFILES: Dict[int, Dict[str, Any]] = {
        1: {
            "cap_ratio": 0.68,
            "use_dirichlet": True,
            "alpha_within": 0.65,
            "alpha_cross": 1.80,
            "beta": {1: 0.60, 2: 0.70, 3: 0.90, 4: 1.15, 5: 1.35},
        },
        2: {
            "cap_ratio": 0.90,
            "use_dirichlet": False,
            "alpha_within": 0.35,
            "alpha_cross": 0.25,
            "beta": {1: 0.35, 2: 0.38, 3: 0.32, 4: 0.30, 5: 0.50},
        },
        3: {
            "cap_ratio": 0.95,
            "use_dirichlet": True,
            "alpha_within": 0.40,
            "alpha_cross": 1.60,
            "beta": {1: 0.51, 2: 0.52, 3: 0.45, 4: 0.65, 5: 0.95},
        },
    }
    def __init__(self, data_bundle: Optional[Dict[str, Any]] = None):
        if data_bundle is None:
            with open(ALL_IN_ONE_JSON, "r", encoding="utf-8") as f:
                data_bundle = json.load(f)
        self.data = data_bundle
        self.stages = {s["stage_id"]: s for s in self.data["stages"]}
        self.categories = {c["category_id"]: c for c in self.data["categories"]}
        self.collectibles = self.data["collectibles"]
        self.items_by_id = {it["item_id"]: it for it in self.collectibles}
        self.clues_by_id = {c["clue_id"]: c for c in self.data["clues"]}

        # 预构建 NumPy 数组加速蒙特卡洛后验采样
        self.n_items = len(self.collectibles)
        self.arr_val = np.array([it["value"] for it in self.collectibles], dtype=np.float64)
        self.arr_cells = np.array([it["cells"] for it in self.collectibles], dtype=np.float64)
        self.arr_vpc = self.arr_val / np.maximum(1.0, self.arr_cells)
        self.arr_rar = np.array([it["rarity_id"] for it in self.collectibles], dtype=np.int32)
        self.arr_cat = np.array([it["category_id"] for it in self.collectibles], dtype=np.int32)
        self.arr_shape = np.array([it["shape_id"] for it in self.collectibles], dtype=np.int32)
        self.arr_carry = np.array([1.0 if it["can_carry_out"] else 0.0 for it in self.collectibles], dtype=np.float64)

        # 各品质、各品类内部藏品数量归一化分母（确保抽样先抽品质与品类，再在桶内均匀抽具体藏品）
        self.rc_bucket_counts = np.zeros((6, 7), dtype=np.float64)
        for it in self.collectibles:
            self.rc_bucket_counts[it["rarity_id"], it["category_id"]] += 1.0

    def _compute_theme_posterior(self, grid_items: List[RecognizedGridItem]) -> Tuple[np.ndarray, np.ndarray]:
        """
        根据已观测到的藏品品类分布，推断本局 6 大主题 (25% vs 15%) 的后验概率，
        并返回 (theme_probs[6], item_cat_prior[7])
        """
        cat_counts = np.zeros(7, dtype=np.float64)
        for gi in grid_items:
            if gi.category_id in (1, 2, 3, 4, 5, 6):
                cat_counts[gi.category_id] += 1.0
        # log P(obs | theme=t) = count[t]*log(0.25/0.15) + const
        log_lik = np.array([cat_counts[t] * math.log(0.25 / 0.15) for t in range(1, 7)], dtype=np.float64)
        log_lik -= log_lik.max()
        w = np.exp(log_lik)
        theme_probs = w / w.sum()

        cat_prior = np.zeros(7, dtype=np.float64)
        for c in range(1, 7):
            # P(cat=c) = 0.25 * P(theme=c) + 0.15 * (1 - P(theme=c))
            cat_prior[c] = 0.15 + 0.10 * theme_probs[c - 1]
        return theme_probs, cat_prior

    def _stage_rarity_prior(
        self, stage_id: int, max_rarity_cap: int = 5, obs_rar_counts: Optional[Dict[int, int]] = None
    ) -> np.ndarray:
        """
        返回长度 6 (下标 1..5 对应 C..Z) 的场次品质后验概率：
        结合场次先验 (伪计数强度=12) 与当前盲盒已观测到的各品质件数做 Dirichlet-Multinomial 贝叶斯更新，
        当多轮线索未见 S/Z 时自动下调非酋箱虚高预期，见到多件 S/Z 时自动上调欧皇箱预期。
        """
        st = self.stages[stage_id]
        rar_prob = np.zeros(6, dtype=np.float64)
        for bp in st["box_pools"]:
            for rw in bp["rarity_weights"]:
                rid = rw["rarity_id"]
                if rid <= max_rarity_cap:
                    rar_prob[rid] += rw["probability"]
        s = rar_prob.sum()
        if s > 0:
            rar_prob /= s
        else:
            rar_prob[1] = 1.0

        if obs_rar_counts:
            tot_obs = sum(obs_rar_counts.get(r, 0) for r in range(1, max_rarity_cap + 1))
            if tot_obs >= 2:
                prior_strength = 12.0
                post = prior_strength * rar_prob
                for r in range(1, max_rarity_cap + 1):
                    post[r] += float(obs_rar_counts.get(r, 0))
                rar_prob = post / post.sum()
        return rar_prob

    def _item_prior_weights(
        self,
        rar_prior: np.ndarray,
        cat_prior: np.ndarray,
        max_item_val: Optional[float] = None,
        decay_exp: float = 0.50,
        cell_alpha_within: float = 0.0,
        cell_alpha_cross: float = 0.0,
        beta_by_rarity: Optional[Dict[int, float]] = None,
    ) -> np.ndarray:
        """
        计算全部 355 件藏品在当前场次品质先验 + 主题品类后验 + 二维几何-价值联合衰减下的单件生成权重。
        """
        w = np.zeros(self.n_items, dtype=np.float64)
        feasible = (
            (self.arr_val <= max_item_val)
            if (max_item_val is not None and max_item_val > 0)
            else np.ones(self.n_items, dtype=bool)
        )
        cell_factor = (
            np.power(np.maximum(1.0, self.arr_cells), -cell_alpha_within)
            if cell_alpha_within != 0.0
            else np.ones(self.n_items, dtype=np.float64)
        )

        # 跨品质装箱面积排斥：平均占格越大的品质在 12x10 不可旋转装箱中的实际存活率越低
        eff_rar = rar_prior.copy()
        if cell_alpha_cross > 0.0:
            for r in range(1, 6):
                m_r = (self.arr_rar == r) & feasible
                if not m_r.any():
                    m_r = (self.arr_rar == r)
                if m_r.any():
                    eff_rar[r] *= float(self.arr_cells[m_r].mean()) ** (-cell_alpha_cross)
        if eff_rar.sum() > 0:
            eff_rar /= eff_rar.sum()

        for r in range(1, 6):
            if eff_rar[r] <= 0:
                continue
            b_r = float(beta_by_rarity.get(r, decay_exp)) if beta_by_rarity is not None else float(decay_exp)
            val_factor_r = (
                np.power(np.maximum(500.0, self.arr_val), -b_r)
                if b_r > 0.0
                else np.ones(self.n_items, dtype=np.float64)
            )
            joint_factor = cell_factor * val_factor_r
            for c in range(1, 7):
                mask = (self.arr_rar == r) & (self.arr_cat == c) & feasible
                if not mask.any():
                    mask = (self.arr_rar == r) & (self.arr_cat == c)
                if not mask.any():
                    continue
                sub_w = joint_factor[mask]
                sub_w = sub_w / sub_w.sum()
                w[mask] = (eff_rar[r] * cat_prior[c]) * sub_w
        total = w.sum()
        return w / total if total > 0 else np.ones(self.n_items) / self.n_items

    def _solve_lp_value_bounds(
        self,
        slot_cand_indices: List[np.ndarray],
        all_shapes_revealed: bool,
        max_rarity_cap: int,
        required_max_rarity: Optional[int],
        exhausted_rarities: set,
        feasible_item_mask: np.ndarray,
        locked_rarity_sum_val: Dict[int, int],
        locked_rarity_count: Dict[int, int],
        locked_rarity_cells: Dict[int, int],
        locked_cat_sum_val: Dict[int, int],
        locked_total_count: Optional[int],
        locked_mean_cell_val: Optional[int],
        soft_stat_clues: List[ParsedStatClue],
        ref_min_value: Optional[int],
        ref_max_value: Optional[int],
        phys_lo: float,
        phys_hi: float,
        exhausted_hidden_categories: Optional[set] = None,
        exhausted_hidden_rarities: Optional[set] = None,
        all_items_visible: bool = False,
        tot_ref_min_value: Optional[int] = None,
    ) -> Tuple[Optional[int], Optional[int], int]:
        """
        基于 scipy HiGHS 线性规划求解满足全部已知统计线索 + 槽位候选 + 空间约束的全箱数学可行区间 [lp_min, lp_max]。
        采用三级优雅松弛策略应对偶发单帧 OCR 轻微误差，返回 (lp_min, lp_max, relax_level)。
        """
        if _scipy_linprog is None:
            return None, None, -1

        try:
            n_vis = len(slot_cand_indices)
            no_hidden_items = bool(all_shapes_revealed or all_items_visible)
            if no_hidden_items:
                hid_idx = np.zeros(0, dtype=np.int32)
            else:
                hm = (self.arr_rar <= max_rarity_cap) & feasible_item_mask
                for ex_r in exhausted_rarities:
                    hm &= (self.arr_rar != ex_r)
                for ex_hr in (exhausted_hidden_rarities or ()):
                    hm &= (self.arr_rar != ex_hr)
                for ex_c in (exhausted_hidden_categories or ()):
                    hm &= (self.arr_cat != ex_c)
                hid_idx = np.where(hm)[0]
                if len(hid_idx) == 0:
                    hm_fb = (self.arr_rar <= max_rarity_cap) & feasible_item_mask
                    for ex_r in exhausted_rarities:
                        hm_fb &= (self.arr_rar != ex_r)
                    hid_idx = np.where(hm_fb)[0]
                if len(hid_idx) == 0:
                    hid_idx = np.where(self.arr_rar <= max_rarity_cap)[0]

            # 将单候选槽位折叠为常量，减小 LP 矩阵维度加速至 ~8ms
            fixed_val = 0.0
            fixed_cells = 0.0
            fixed_cnt = 0.0
            fixed_by_item = np.zeros(self.n_items, dtype=np.float64)
            var_item_idx: List[int] = []
            var_is_vis: List[bool] = []
            slot_var_ranges: List[Tuple[int, int]] = []

            for j in range(n_vis):
                cands = slot_cand_indices[j]
                if len(cands) == 1:
                    ii = int(cands[0])
                    fixed_val += float(self.arr_val[ii])
                    fixed_cells += float(self.arr_cells[ii])
                    fixed_cnt += 1.0
                    fixed_by_item[ii] += 1.0
                else:
                    st_i = len(var_item_idx)
                    for ii in cands:
                        var_item_idx.append(int(ii))
                        var_is_vis.append(True)
                    slot_var_ranges.append((st_i, len(var_item_idx)))

            for ii in hid_idx:
                var_item_idx.append(int(ii))
                var_is_vis.append(False)

            n_vars = len(var_item_idx)
            if n_vars == 0:
                v_fix = int(round(min(phys_hi, max(phys_lo, fixed_val))))
                return v_fix, v_fix, 0

            v_items = np.array(var_item_idx, dtype=np.int32)
            v_is_vis = np.array(var_is_vis, dtype=bool)
            v_val = self.arr_val[v_items]
            v_cells = self.arr_cells[v_items]
            v_rar = self.arr_rar[v_items]
            v_cat = self.arr_cat[v_items]
            bounds = [(0.0, 1.0 if v_is_vis[k] else None) for k in range(n_vars)]

            def _solve_level(use_ref: bool, stat_tol: float, use_single_sample: bool) -> Optional[Tuple[int, int]]:
                A_eq_rows: List[np.ndarray] = []
                b_eq: List[float] = []
                A_ub_rows: List[np.ndarray] = []
                b_ub: List[float] = []

                # 可见槽位归一化约束 sum_k y_{j,k} = 1
                for a, b in slot_var_ranges:
                    row = np.zeros(n_vars, dtype=np.float64)
                    row[a:b] = 1.0
                    A_eq_rows.append(row)
                    b_eq.append(1.0)

                # 场次物理总价硬区间
                A_ub_rows.append(v_val)
                b_ub.append(phys_hi - fixed_val)
                A_ub_rows.append(-v_val)
                b_ub.append(-(phys_lo - fixed_val))

                # 12x10 箱体总占格约束 (90 ~ 120)
                if not all_shapes_revealed:
                    A_ub_rows.append(v_cells)
                    b_ub.append(120.0 - fixed_cells)
                    A_ub_rows.append(-v_cells)
                    b_ub.append(-(90.0 - fixed_cells))

                # 顶部官方「参考估值」精确观测模型：
                # - (ref_min_value, ref_max_value) 仅在已确认为纯可见槽区间(或精确扣除互不重叠总账后)才约束可见槽 vis_v
                # - tot_ref_min_value (官方参考下界) 永远是全箱总价值 v_val 的合法下界
                if use_ref:
                    if n_vis > 0:
                        vis_v = np.where(v_is_vis, v_val, 0.0)
                        if ref_min_value is not None and ref_min_value > 0:
                            A_ub_rows.append(-vis_v)
                            b_ub.append(-(float(ref_min_value) * (1.0 - stat_tol) - fixed_val))
                        if ref_max_value is not None and ref_max_value > 0:
                            A_ub_rows.append(vis_v)
                            b_ub.append(float(ref_max_value) * (1.0 + stat_tol) - fixed_val)
                    if tot_ref_min_value is not None and tot_ref_min_value > 0:
                        A_ub_rows.append(-v_val)
                        b_ub.append(-(float(tot_ref_min_value) * (1.0 - stat_tol) - fixed_val))

                def _add_eq_or_band(coeff: np.ndarray, fixed_part: float, target: float) -> None:
                    rhs = float(target) - float(fixed_part)
                    tol = abs(float(target)) * stat_tol
                    if tol <= 1e-6:
                        A_eq_rows.append(coeff)
                        b_eq.append(rhs)
                    else:
                        A_ub_rows.append(coeff)
                        b_ub.append(rhs + tol)
                        A_ub_rows.append(-coeff)
                        b_ub.append(-(rhs - tol))

                # 最高品质必出至少 1 件
                if required_max_rarity is not None:
                    f_cnt = float(fixed_by_item[self.arr_rar == required_max_rarity].sum())
                    if f_cnt < 1.0:
                        A_ub_rows.append(-(v_rar == required_max_rarity).astype(np.float64))
                        b_ub.append(-(1.0 - f_cnt))

                if locked_total_count is not None:
                    _add_eq_or_band(np.ones(n_vars, dtype=np.float64), fixed_cnt, float(locked_total_count))

                for rid, cnt in locked_rarity_count.items():
                    f_c = float(fixed_by_item[self.arr_rar == rid].sum())
                    _add_eq_or_band((v_rar == rid).astype(np.float64), f_c, float(cnt))

                for rid, scells in locked_rarity_cells.items():
                    f_c = float(np.dot(fixed_by_item, np.where(self.arr_rar == rid, self.arr_cells, 0.0)))
                    _add_eq_or_band(np.where(v_rar == rid, v_cells, 0.0), f_c, float(scells))

                for rid, sval in locked_rarity_sum_val.items():
                    f_v = float(np.dot(fixed_by_item, np.where(self.arr_rar == rid, self.arr_val, 0.0)))
                    _add_eq_or_band(np.where(v_rar == rid, v_val, 0.0), f_v, float(sval))

                for cid, sval in locked_cat_sum_val.items():
                    f_v = float(np.dot(fixed_by_item, np.where(self.arr_cat == cid, self.arr_val, 0.0)))
                    _add_eq_or_band(np.where(v_cat == cid, v_val, 0.0), f_v, float(sval))

                if locked_mean_cell_val is not None:
                    mu = float(locked_mean_cell_val)
                    eps = max(1.0, mu * max(0.002, stat_tol))
                    A_ub_rows.append(v_val - (mu + eps) * v_cells)
                    b_ub.append(-(fixed_val - (mu + eps) * fixed_cells))
                    A_ub_rows.append(-(v_val - (mu - eps) * v_cells))
                    b_ub.append(fixed_val - (mu - eps) * fixed_cells)

                for scl in soft_stat_clues:
                    tv = float(scl.target_value)
                    if scl.metric == "mean_item_value":
                        if scl.filter_type == "rarity" and scl.rarity_code:
                            rid = RARITY_ORDER[scl.rarity_code]
                            sv_m, sf_m = (v_rar == rid), (self.arr_rar == rid)
                        elif scl.filter_type == "category" and scl.category_id:
                            cid = int(scl.category_id)
                            sv_m, sf_m = (v_cat == cid), (self.arr_cat == cid)
                        elif scl.filter_type == "exact_cells" and scl.exact_cells:
                            ec = int(scl.exact_cells)
                            sv_m, sf_m = (v_cells == ec), (self.arr_cells == ec)
                        else:
                            continue
                        eps = max(1.0, tv * max(0.002, stat_tol))
                        A_ub_rows.append(np.where(sv_m, v_val - (tv + eps), 0.0))
                        b_ub.append(-float(np.dot(fixed_by_item[sf_m], self.arr_val[sf_m] - (tv + eps))))
                        A_ub_rows.append(np.where(sv_m, -(v_val - (tv - eps)), 0.0))
                        b_ub.append(-float(np.dot(fixed_by_item[sf_m], -(self.arr_val[sf_m] - (tv - eps)))))
                        if tv > 0:
                            f_cnt_s = float(fixed_by_item[sf_m].sum())
                            if f_cnt_s < 1.0:
                                A_ub_rows.append(-sv_m.astype(np.float64))
                                b_ub.append(-(1.0 - f_cnt_s))
                    elif use_single_sample and scl.is_single_sample:
                        if scl.filter_type == "highest_rarity_item" and required_max_rarity is not None:
                            if scl.metric == "sum_value":
                                mv = (v_rar == required_max_rarity) & (np.abs(v_val - tv) < 1.0)
                                mf = (self.arr_rar == required_max_rarity) & (np.abs(self.arr_val - tv) < 1.0)
                            elif scl.metric == "sum_cells":
                                mv = (v_rar == required_max_rarity) & (np.abs(v_cells - tv) < 0.5)
                                mf = (self.arr_rar == required_max_rarity) & (np.abs(self.arr_cells - tv) < 0.5)
                            else:
                                continue
                            f_m = float(fixed_by_item[mf].sum())
                            if f_m < 1.0 and mv.any():
                                A_ub_rows.append(-mv.astype(np.float64))
                                b_ub.append(-(1.0 - f_m))
                        elif scl.filter_type == "largest_cells_item" and scl.metric == "sum_value":
                            cand_all = (self.arr_rar <= max_rarity_cap) & (np.abs(self.arr_val - tv) < 1.0)
                            if cand_all.any():
                                max_c_possible = float(self.arr_cells[cand_all].max())
                                mv = np.abs(v_val - tv) < 1.0
                                mf = np.abs(self.arr_val - tv) < 1.0
                                f_m = float(fixed_by_item[mf].sum())
                                if f_m < 1.0 and mv.any():
                                    A_ub_rows.append(-mv.astype(np.float64))
                                    b_ub.append(-(1.0 - f_m))
                                over_v = (v_cells > max_c_possible + 0.1).astype(np.float64)
                                over_f = float(fixed_by_item[self.arr_cells > max_c_possible + 0.1].sum())
                                if over_f == 0.0 and over_v.any():
                                    A_eq_rows.append(over_v)
                                    b_eq.append(0.0)

                A_eq = np.vstack(A_eq_rows) if A_eq_rows else None
                b_eq_arr = np.array(b_eq, dtype=np.float64) if b_eq else None
                A_ub = np.vstack(A_ub_rows) if A_ub_rows else None
                b_ub_arr = np.array(b_ub, dtype=np.float64) if b_ub else None

                r_min = _scipy_linprog(
                    c=v_val, A_ub=A_ub, b_ub=b_ub_arr, A_eq=A_eq, b_eq=b_eq_arr, bounds=bounds, method="highs"
                )
                if not r_min.success or r_min.fun is None:
                    return None
                r_max = _scipy_linprog(
                    c=-v_val, A_ub=A_ub, b_ub=b_ub_arr, A_eq=A_eq, b_eq=b_eq_arr, bounds=bounds, method="highs"
                )
                if not r_max.success or r_max.fun is None:
                    return None
                lo = int(round(max(phys_lo, fixed_val + float(r_min.fun))))
                hi = int(round(min(phys_hi, fixed_val - float(r_max.fun))))
                return (min(lo, hi), hi)

            for lvl, (use_ref, tol, use_ss) in enumerate([
                (True, 0.0, True),
                (False, 0.0, True),
                (False, 0.03, False),
            ]):
                out = _solve_level(use_ref, tol, use_ss)
                if out is not None:
                    return out[0], out[1], lvl
            return None, None, -1
        except Exception:
            return None, None, -1

    def evaluate(
        self,
        stage_id: int,
        grid_items: List[RecognizedGridItem],
        stat_clues: Optional[List[ParsedStatClue]] = None,
        all_shapes_revealed: Optional[bool] = None,
        sunk_cost: int = 0,
        current_highest_bid: int = 0,
        my_bid: int = 0,
        flash_bid_fee: Optional[int] = None,
        ref_min_value: Optional[int] = None,
        ref_max_value: Optional[int] = None,
        candidate_clues: Optional[List[CandidateClueOption]] = None,
        phase: str = "clue_or_unknown",
        round_purchased_done: bool = False,
        my_phase_ready: bool = False,
        bid_style: str = "frugal",
        opponent_flash_bid: bool = False,
        flash_bidder_seat: Optional[str] = None,
        my_flash_bid: bool = False,
        my_leading_final: bool = False,
        round_num: Optional[int] = None,
        opponent_bids: Optional[List[int]] = None,
        exhausted_categories: Optional[List[int]] = None,
        exhausted_rarities_hidden: Optional[List[str]] = None,
        all_items_visible: bool = False,
        use_lp: bool = True,
        n_mc: int = 2400,
        rng_seed: int = 20260304,
    ) -> ValuationReport:
        stat_clues = stat_clues or []
        stage_id = stage_id if stage_id in self.stages else 3
        st = self.stages[stage_id]
        rng = np.random.default_rng(rng_seed)

        # 1) 解析全局硬上限与精确总账锁死线索
        max_rarity_cap = 5
        required_max_rarity: Optional[int] = None
        locked_rarity_sum_val: Dict[int, int] = {}
        locked_rarity_count: Dict[int, int] = {}
        locked_rarity_cells: Dict[int, int] = {}
        locked_cat_sum_val: Dict[int, int] = {}
        locked_total_count: Optional[int] = None
        locked_mean_cell_val: Optional[int] = None
        soft_stat_clues: List[ParsedStatClue] = []

        for cl in stat_clues:
            if cl.metric == "max_rarity" and isinstance(cl.target_value, str):
                rid = RARITY_ORDER.get(cl.target_value.upper(), 5)
                max_rarity_cap = min(max_rarity_cap, rid)
                required_max_rarity = rid
            elif cl.metric == "sum_value" and cl.filter_type == "rarity" and cl.rarity_code:
                locked_rarity_sum_val[RARITY_ORDER[cl.rarity_code]] = int(round(float(cl.target_value)))
            elif cl.metric == "count_items" and cl.filter_type == "rarity" and cl.rarity_code:
                locked_rarity_count[RARITY_ORDER[cl.rarity_code]] = int(round(float(cl.target_value)))
            elif cl.metric == "sum_cells" and cl.filter_type == "rarity" and cl.rarity_code:
                locked_rarity_cells[RARITY_ORDER[cl.rarity_code]] = int(round(float(cl.target_value)))
            elif cl.metric == "sum_value" and cl.filter_type == "category" and cl.category_id:
                locked_cat_sum_val[int(cl.category_id)] = int(round(float(cl.target_value)))
            elif cl.metric == "count_items" and cl.filter_type == "all_items":
                locked_total_count = int(round(float(cl.target_value)))
            elif cl.metric == "mean_cell_value" and cl.filter_type == "all_items":
                locked_mean_cell_val = int(round(float(cl.target_value)))
            else:
                soft_stat_clues.append(cl)

        # 1.5) 利用全量 355 件藏品价值均为 50 整数倍的数学性质，从精确小数均价反推合法件数与精确总账
        # 例：A 级均价 31,888.89 + 件数 9 -> 精确锁死 A 级总账 287,000；战术均价 80,722.22 -> 件数必为 9 的倍数
        mean_valid_ks: Dict[int, List[int]] = {}
        visible_cat_counts: Dict[int, int] = {c: 0 for c in range(1, 7)}
        visible_cell_counts: Dict[int, int] = {}
        for gi in grid_items:
            if gi.category_id in visible_cat_counts:
                visible_cat_counts[gi.category_id] += 1
            if gi.shape_known and gi.rows_h and gi.cols_w:
                c_area = int(gi.rows_h * gi.cols_w)
                visible_cell_counts[c_area] = visible_cell_counts.get(c_area, 0) + 1

        # 如果某品质总数量已被线索证实等于当前已观测到的该品质槽位数，则其余未知品质槽位不可能是该品质
        visible_rar_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        for gi in grid_items:
            if gi.rarity_code in RARITY_ORDER:
                visible_rar_counts[RARITY_ORDER[gi.rarity_code]] += 1

        remaining_soft: List[ParsedStatClue] = []
        for idx_s, scl in enumerate(soft_stat_clues):
            if scl.metric == "mean_item_value" and isinstance(scl.target_value, (int, float)) and float(scl.target_value) > 0:
                tv = float(scl.target_value)
                promoted_exact = False
                # 情况 1：已同时知道该品质的精确件数 -> 直接乘出 50 倍数精确总账
                if scl.filter_type == "rarity" and scl.rarity_code in RARITY_ORDER:
                    rid = RARITY_ORDER[scl.rarity_code]
                    known_k = locked_rarity_count.get(rid)
                    if known_k is not None and known_k > 0 and rid not in locked_rarity_sum_val:
                        est_50 = int(round((tv * known_k) / 50.0) * 50)
                        if est_50 >= 0 and abs(est_50 / float(known_k) - tv) <= max(0.06, 0.6 / float(known_k)):
                            locked_rarity_sum_val[rid] = est_50
                            promoted_exact = True
                if promoted_exact:
                    continue

                # 情况 2：均价带两位小数（如 .89 / .22 / .33 / .67）-> 枚举 50 整数倍合法件数集合
                if abs(tv - round(tv)) > 1e-4:
                    if scl.filter_type == "rarity" and scl.rarity_code in RARITY_ORDER:
                        rid = RARITY_ORDER[scl.rarity_code]
                        sub_vals = self.arr_val[self.arr_rar == rid]
                        min_k = max(1, visible_rar_counts.get(rid, 0))
                        max_k = min(36, locked_total_count if locked_total_count else 36)
                    elif scl.filter_type == "category" and scl.category_id in (1, 2, 3, 4, 5, 6):
                        cid = int(scl.category_id)
                        sub_vals = self.arr_val[self.arr_cat == cid]
                        min_k = max(1, visible_cat_counts.get(cid, 0))
                        max_k = min(36, locked_total_count if locked_total_count else 36)
                    elif scl.filter_type == "exact_cells" and scl.exact_cells:
                        ec = int(scl.exact_cells)
                        sub_vals = self.arr_val[self.arr_cells == ec]
                        min_k = max(1, visible_cell_counts.get(ec, 0))
                        max_k = min(max(1, 118 // max(1, ec)), locked_total_count if locked_total_count else 45)
                    else:
                        sub_vals = np.zeros(0)
                        min_k, max_k = 1, 0

                    if len(sub_vals) > 0 and max_k >= min_k:
                        lo_u, hi_u = float(sub_vals.min()), float(sub_vals.max())
                        valid_ks = []
                        for k_try in range(min_k, max_k + 1):
                            est_50 = int(round((tv * k_try) / 50.0) * 50)
                            if est_50 < k_try * lo_u - 1e-6 or est_50 > k_try * hi_u + 1e-6:
                                continue
                            if abs(est_50 / float(k_try) - tv) <= 0.015:
                                valid_ks.append(k_try)
                        if valid_ks:
                            mean_valid_ks[len(remaining_soft)] = valid_ks
                            # 若合法件数唯一且为品质均价，直接顺带推导出精确件数与总账！
                            if len(valid_ks) == 1:
                                uk = valid_ks[0]
                                u_sum = int(round((tv * uk) / 50.0) * 50)
                                if scl.filter_type == "rarity" and scl.rarity_code in RARITY_ORDER:
                                    rid = RARITY_ORDER[scl.rarity_code]
                                    locked_rarity_count.setdefault(rid, uk)
                                    locked_rarity_sum_val.setdefault(rid, u_sum)
                                    continue
                                elif scl.filter_type == "category" and scl.category_id in (1, 2, 3, 4, 5, 6):
                                    cid = int(scl.category_id)
                                    locked_cat_sum_val.setdefault(cid, u_sum)
                                    continue
            remaining_soft.append(scl)
        soft_stat_clues = remaining_soft
        exhausted_rarities = {
            rid
            for rid, tot_cnt in locked_rarity_count.items()
            if visible_rar_counts.get(rid, 0) >= tot_cnt
        }
        for rid, sum_v in locked_rarity_sum_val.items():
            if sum_v == 0:
                exhausted_rarities.add(rid)
        for rid, sum_c in locked_rarity_cells.items():
            if sum_c == 0:
                exhausted_rarities.add(rid)

        # 来自叶瞬光/品类探光/专类鉴影/全品质显形的「已全部显形在盘面上」的品类与品质：
        # 仅排除在未揭示黑格池外（不误排左侧已显形但无品类图标的可见槽位！）
        ex_hid_cats = {int(c) for c in (exhausted_categories or []) if int(c) in (1, 2, 3, 4, 5, 6)}
        ex_hid_rars = {RARITY_ORDER[r.upper()] for r in (exhausted_rarities_hidden or []) if r and r.upper() in RARITY_ORDER}
        # 若某品质被统计线索证实还有隐藏需求，以统计线索为准不排空该品质
        hid_cat_mask = np.ones(self.n_items, dtype=bool)
        for ex_c in ex_hid_cats:
            hid_cat_mask &= (self.arr_cat != ex_c)
        if not hid_cat_mask.any():
            ex_hid_cats.clear()
            hid_cat_mask = np.ones(self.n_items, dtype=bool)

        # 2) 推断主题后验、品质后验及二维几何-价值联合先验权重
        pool_mins = [bp["min_box_value"] for bp in st["box_pools"]]
        pool_maxs = [bp["max_box_value"] for bp in st["box_pools"]]
        stage_hard_min = min(pool_mins)
        stage_hard_max = max(pool_maxs)
        prof = self.STAGE_PRIOR_PROFILES.get(stage_id, self.STAGE_PRIOR_PROFILES[2])
        item_val_cap = float(stage_hard_max) * float(prof["cap_ratio"])
        feasible_item_mask = self.arr_val <= item_val_cap

        theme_probs, cat_prior = self._compute_theme_posterior(grid_items)
        rar_prior = self._stage_rarity_prior(
            stage_id,
            max_rarity_cap=max_rarity_cap,
            obs_rar_counts=(visible_rar_counts if prof["use_dirichlet"] else None),
        )
        base_weights = self._item_prior_weights(
            rar_prior,
            cat_prior,
            max_item_val=item_val_cap,
            cell_alpha_within=float(prof["alpha_within"]),
            cell_alpha_cross=float(prof["alpha_cross"]),
            beta_by_rarity=prof["beta"],
        )

        # 3) 为每个已见网格槽位构建候选集与后验分布
        slot_valuations: List[SlotValuation] = []
        slot_cand_indices: List[np.ndarray] = []
        slot_cand_probs: List[np.ndarray] = []

        for gi in grid_items:
            if gi.revealed_item_id and gi.revealed_item_id in self.items_by_id:
                it = self.items_by_id[gi.revealed_item_id]
                idx = self.collectibles.index(it)
                c_idx = np.array([idx], dtype=np.int32)
                c_prob = np.array([1.0], dtype=np.float64)
            else:
                mask = feasible_item_mask.copy()
                if gi.shape_known and gi.shape_id is not None:
                    mask &= (self.arr_shape == gi.shape_id)
                if gi.rarity_code in RARITY_ORDER:
                    mask &= (self.arr_rar == RARITY_ORDER[gi.rarity_code])
                else:
                    mask &= (self.arr_rar <= max_rarity_cap)
                    for ex_r in exhausted_rarities:
                        mask &= (self.arr_rar != ex_r)
                if gi.category_id in (1, 2, 3, 4, 5, 6):
                    mask &= (self.arr_cat == gi.category_id)

                # 若场次单件裁剪后恰好无候选（例如罕见大件），自动放宽单件上限保留原始属性交集
                if not mask.any():
                    mask = np.ones(self.n_items, dtype=bool)
                    if gi.shape_known and gi.shape_id is not None:
                        mask &= (self.arr_shape == gi.shape_id)
                    if gi.rarity_code in RARITY_ORDER:
                        mask &= (self.arr_rar == RARITY_ORDER[gi.rarity_code])
                    else:
                        mask &= (self.arr_rar <= max_rarity_cap)
                        for ex_r in exhausted_rarities:
                            mask &= (self.arr_rar != ex_r)
                    if gi.category_id in (1, 2, 3, 4, 5, 6):
                        mask &= (self.arr_cat == gi.category_id)

                # 若该品质只有 1 件且总价值/占格已锁死，直接在槽位上精确裁剪!
                if gi.rarity_code in RARITY_ORDER:
                    rid = RARITY_ORDER[gi.rarity_code]
                    if locked_rarity_count.get(rid) == 1 and visible_rar_counts.get(rid) == 1:
                        if rid in locked_rarity_sum_val:
                            exact_m = mask & (self.arr_val == locked_rarity_sum_val[rid])
                            if exact_m.any():
                                mask = exact_m
                        if rid in locked_rarity_cells:
                            exact_c = mask & (self.arr_cells == locked_rarity_cells[rid])
                            if exact_c.any():
                                mask = exact_c

                c_idx = np.where(mask)[0]
                if len(c_idx) == 0:
                    # 极端识别误差回退：仅保留品质或全局池
                    fallback_mask = (
                        (self.arr_rar == RARITY_ORDER[gi.rarity_code])
                        if gi.rarity_code in RARITY_ORDER
                        else (self.arr_rar <= max_rarity_cap)
                    )
                    c_idx = np.where(fallback_mask)[0]
                w = base_weights[c_idx].copy()
                if w.sum() <= 0:
                    w = np.ones(len(c_idx), dtype=np.float64)
                c_prob = w / w.sum()

            slot_cand_indices.append(c_idx)
            slot_cand_probs.append(c_prob)

            vals = self.arr_val[c_idx]
            cells = self.arr_cells[c_idx]
            ev_slot = float(np.dot(vals, c_prob))
            exp_cells = float(np.dot(cells, c_prob))
            carry_p = float(np.dot(self.arr_carry[c_idx], c_prob))

            # 排序取概率最高的 Top 4 候选藏品供悬浮窗展示
            order = np.argsort(-c_prob)[:4]
            top_cands = []
            for oi in order:
                cit = self.collectibles[int(c_idx[oi])]
                top_cands.append(
                    {
                        "item_id": cit["item_id"],
                        "name_cn": cit["name_cn"],
                        "value": cit["value"],
                        "rarity_code": cit["rarity_code"],
                        "shape_label": cit["shape_label"],
                        "category_name": cit["category_name"],
                        "can_carry_out": cit["can_carry_out"],
                        "prob": round(float(c_prob[oi]), 3),
                    }
                )

            lbl = (
                f"{gi.cols_w}x{gi.rows_h}"
                if gi.shape_known
                else "轮廓未知"
            )
            slot_valuations.append(
                SlotValuation(
                    slot_index=gi.slot_index,
                    row=gi.row,
                    col=gi.col,
                    label=lbl,
                    shape_known=gi.shape_known,
                    rarity_code=gi.rarity_code,
                    category_name=gi.category_name,
                    ev=ev_slot,
                    min_val=int(vals.min()),
                    max_val=int(vals.max()),
                    expected_cells=exp_cells,
                    candidate_count=len(c_idx),
                    top_candidates=top_cands,
                    carry_out_prob=carry_p,
                )
            )

        known_exp_cells = sum(sv.expected_cells for sv in slot_valuations)
        visible_ev_sum = int(round(sum(sv.ev for sv in slot_valuations)))

        # 自动判定是否已全显轮廓 (仅当所有槽位实线且几乎铺满 12x10 箱体 >= 108 格，或总数量已等于全仓清点数；
        # 严禁在 86 格误判全显——叶瞬光「品类揭示」常显 85~95 格但仍有 25~35 格黑格藏着高价大货！)
        if all_shapes_revealed is None:
            if len(grid_items) > 0 and all(g.shape_known for g in grid_items) and known_exp_cells >= 108.0:
                all_shapes_revealed = True
            elif locked_total_count is not None and len(grid_items) >= locked_total_count:
                all_shapes_revealed = True
            else:
                all_shapes_revealed = False

        # 3.4) 顶栏官方「参考估值 ref_min ~ ref_max」精确观测模型：
        # 实盘验证：无统计总账时顶栏严格等于可见槽位极值之和；获取互不重叠统计总账后顶栏会精确叠加该总账（如 173712 +2,540,000）；
        # 获取均价等复合统计线索后顶栏下界也会抬升。强行把叠加后的顶栏约束到纯可见槽会破坏 LP 与 MC！
        vis_raw_lo = sum(sv.min_val for sv in slot_valuations)
        vis_raw_hi = sum(sv.max_val for sv in slot_valuations)
        disjoint_locked_sum = 0
        if slot_valuations:
            all_vis_have_cat = all(gi.category_id in (1, 2, 3, 4, 5, 6) for gi in grid_items)
            vis_cat_set = {gi.category_id for gi in grid_items if gi.category_id in (1, 2, 3, 4, 5, 6)}
            if all_vis_have_cat and locked_cat_sum_val:
                for cid, csum in locked_cat_sum_val.items():
                    if cid not in vis_cat_set:
                        disjoint_locked_sum += int(csum)
            elif not locked_cat_sum_val and locked_rarity_sum_val:
                all_vis_have_rar = all(gi.rarity_code in RARITY_ORDER for gi in grid_items)
                vis_rar_set = {RARITY_ORDER[gi.rarity_code] for gi in grid_items if gi.rarity_code in RARITY_ORDER}
                if all_vis_have_rar:
                    for rid, rsum in locked_rarity_sum_val.items():
                        if rid not in vis_rar_set:
                            disjoint_locked_sum += int(rsum)

        vis_ref_min: Optional[int] = None
        vis_ref_max: Optional[int] = None
        tot_ref_min: Optional[int] = ref_min_value if (ref_min_value is not None and ref_min_value > 0) else None
        if slot_valuations and ref_min_value is not None and ref_min_value > 0:
            rmax_eff = ref_max_value if (ref_max_value is not None and ref_max_value > 0) else None
            # 情形 A：纯可见槽极值直接吻合
            if ref_min_value <= vis_raw_hi * 1.03 + 5000 and (rmax_eff is None or rmax_eff >= vis_raw_lo * 0.97 - 5000):
                vis_ref_min = ref_min_value
                vis_ref_max = rmax_eff
            # 情形 B：精确扣除互不重叠统计总账后与可见槽极值吻合（逐元复原 173712 等场景）
            elif disjoint_locked_sum > 0:
                adj_lo = ref_min_value - disjoint_locked_sum
                adj_hi = (rmax_eff - disjoint_locked_sum) if rmax_eff is not None else None
                if adj_lo >= 0 and adj_lo <= vis_raw_hi * 1.03 + 5000 and (adj_hi is None or adj_hi >= vis_raw_lo * 0.97 - 5000):
                    vis_ref_min = adj_lo
                    vis_ref_max = adj_hi
            # 情形 C：顶栏已融合均价/复合隐藏信息（如 173344），不再误约束纯可见槽，仅保留 tot_ref_min 约束全箱下界

        # 3.5) HiGHS 线性规划精确可行边界求解 (仅 ~8ms，100% 实机覆盖真值)
        # 正式服实测：大众场 100% <= 40万；新贵场 131 局有 23 局 > 500万、9 局 > 680万（最高 771万），放宽右尾上限避免误杀顶级肥箱
        revealed_exact_sum = sum(int(g.revealed_item_value or 0) for g in grid_items)
        overflow_hi = 8_500_000 if stage_id == 2 else (14_500_000 if stage_id == 3 else stage_hard_max)
        phys_lo = float(stage_hard_min)
        phys_hi = float(max(overflow_hi, revealed_exact_sum, tot_ref_min or 0))
        no_hidden_items = bool(all_shapes_revealed or all_items_visible)
        lp_min_total: Optional[int] = None
        lp_max_total: Optional[int] = None
        lp_relax_level: int = -1
        if use_lp:
            lp_min_total, lp_max_total, lp_relax_level = self._solve_lp_value_bounds(
                slot_cand_indices=slot_cand_indices,
                all_shapes_revealed=bool(all_shapes_revealed),
                max_rarity_cap=max_rarity_cap,
                required_max_rarity=required_max_rarity,
                exhausted_rarities=exhausted_rarities,
                feasible_item_mask=feasible_item_mask,
                locked_rarity_sum_val=locked_rarity_sum_val,
                locked_rarity_count=locked_rarity_count,
                locked_rarity_cells=locked_rarity_cells,
                locked_cat_sum_val=locked_cat_sum_val,
                locked_total_count=locked_total_count,
                locked_mean_cell_val=locked_mean_cell_val,
                soft_stat_clues=soft_stat_clues,
                ref_min_value=vis_ref_min,
                ref_max_value=vis_ref_max,
                phys_lo=phys_lo,
                phys_hi=phys_hi,
                exhausted_hidden_categories=ex_hid_cats,
                exhausted_hidden_rarities=ex_hid_rars,
                all_items_visible=bool(all_items_visible),
                tot_ref_min_value=tot_ref_min,
            )

        # 4) 蒙特卡洛结构化条件采样：可见槽位 + 隐藏黑格强制补足已知品质件数/占格/最高品质 + 自由黑格填充
        # 为每个可见槽位一次性使用逆变换抽样抽出 n_mc 个样本下标
        n_vis = len(slot_cand_indices)
        vis_draw = np.zeros((n_mc, n_vis), dtype=np.int32)
        if n_vis > 0:
            u_vis = rng.random((n_mc, n_vis))
            for j in range(n_vis):
                cdf = np.cumsum(slot_cand_probs[j])
                cdf[-1] = 1.0
                picks = np.searchsorted(cdf, u_vis[:, j], side="right")
                picks = np.clip(picks, 0, len(slot_cand_indices[j]) - 1)
                vis_draw[:, j] = slot_cand_indices[j][picks]

        vis_vals = self.arr_val[vis_draw].sum(axis=1) if n_vis > 0 else np.zeros(n_mc, dtype=np.float64)
        vis_cells = self.arr_cells[vis_draw].sum(axis=1) if n_vis > 0 else np.zeros(n_mc, dtype=np.float64)

        # 4A) 强制补足隐藏黑格中的硬配额 (locked_rarity_count / required_max_rarity / locked_rarity_cells)
        forced_draws_list: List[np.ndarray] = []
        forced_masks_list: List[np.ndarray] = []
        excluded_from_free = set(exhausted_rarities) | set(ex_hid_rars)

        if not no_hidden_items:
            for rid, target_cnt in sorted(locked_rarity_count.items()):
                excluded_from_free.add(rid)
                vis_r_cnt = (self.arr_rar[vis_draw] == rid).sum(axis=1) if n_vis > 0 else np.zeros(n_mc, dtype=np.int32)
                need_cnt = np.maximum(0, int(target_cnt) - vis_r_cnt)
                max_need = int(need_cnt.max())
                if max_need > 0:
                    r_idx = np.where((self.arr_rar == rid) & feasible_item_mask & hid_cat_mask)[0]
                    if len(r_idx) == 0:
                        r_idx = np.where((self.arr_rar == rid) & feasible_item_mask)[0]
                    if len(r_idx) == 0:
                        r_idx = np.where(self.arr_rar == rid)[0]
                    if len(r_idx) > 0:
                        rp = base_weights[r_idx].copy()
                        rp = rp / rp.sum() if rp.sum() > 0 else np.ones(len(r_idx), dtype=np.float64) / len(r_idx)
                        rcdf = np.cumsum(rp)
                        rcdf[-1] = 1.0
                        pk = np.clip(np.searchsorted(rcdf, rng.random((n_mc, max_need)), side="right"), 0, len(r_idx) - 1)
                        forced_draws_list.append(r_idx[pk])
                        forced_masks_list.append(np.arange(max_need)[None, :] < need_cnt[:, None])

            if required_max_rarity is not None and required_max_rarity not in locked_rarity_count:
                vis_mr = (
                    (self.arr_rar[vis_draw] == required_max_rarity).sum(axis=1)
                    if n_vis > 0
                    else np.zeros(n_mc, dtype=np.int32)
                )
                need_mr = (vis_mr == 0).astype(np.int32)
                if int(need_mr.max()) > 0:
                    rmask = (self.arr_rar == required_max_rarity) & feasible_item_mask & hid_cat_mask
                    if not rmask.any():
                        rmask = (self.arr_rar == required_max_rarity) & feasible_item_mask
                    for scl in soft_stat_clues:
                        if scl.is_single_sample and scl.filter_type == "highest_rarity_item":
                            tv_s = float(scl.target_value)
                            if scl.metric == "sum_value":
                                em = rmask & (np.abs(self.arr_val - tv_s) < 1.0)
                                if em.any():
                                    rmask = em
                            elif scl.metric == "sum_cells":
                                em = rmask & (np.abs(self.arr_cells - tv_s) < 0.5)
                                if em.any():
                                    rmask = em
                    r_idx = np.where(rmask)[0]
                    if len(r_idx) == 0:
                        r_idx = np.where(self.arr_rar == required_max_rarity)[0]
                    if len(r_idx) > 0:
                        rp = base_weights[r_idx].copy()
                        rp = rp / rp.sum() if rp.sum() > 0 else np.ones(len(r_idx), dtype=np.float64) / len(r_idx)
                        rcdf = np.cumsum(rp)
                        rcdf[-1] = 1.0
                        pk = np.clip(np.searchsorted(rcdf, rng.random((n_mc, 1)), side="right"), 0, len(r_idx) - 1)
                        forced_draws_list.append(r_idx[pk])
                        forced_masks_list.append(need_mr[:, None] > 0)

            for rid, target_cells_r in sorted(locked_rarity_cells.items()):
                if rid in locked_rarity_count:
                    continue
                excluded_from_free.add(rid)
                vis_r_cells = (
                    (self.arr_cells[vis_draw] * (self.arr_rar[vis_draw] == rid)).sum(axis=1)
                    if n_vis > 0
                    else np.zeros(n_mc, dtype=np.float64)
                )
                rem_r_cells = np.maximum(0.0, float(target_cells_r) - vis_r_cells)
                if float(rem_r_cells.max()) >= 1.0:
                    r_idx = np.where((self.arr_rar == rid) & feasible_item_mask & hid_cat_mask)[0]
                    if len(r_idx) == 0:
                        r_idx = np.where((self.arr_rar == rid) & feasible_item_mask)[0]
                    if len(r_idx) == 0:
                        r_idx = np.where(self.arr_rar == rid)[0]
                    if len(r_idx) > 0:
                        rp = base_weights[r_idx].copy()
                        rp = rp / rp.sum() if rp.sum() > 0 else np.ones(len(r_idx), dtype=np.float64) / len(r_idx)
                        mean_c_r = float(np.dot(self.arr_cells[r_idx], rp))
                        est_k = np.clip(np.round(rem_r_cells / max(1.0, mean_c_r)).astype(np.int32), 0, 32)
                        est_k = np.where(rem_r_cells >= 1.0, np.maximum(1, est_k + rng.integers(-1, 2, size=n_mc)), 0)
                        max_ek = int(est_k.max())
                        if max_ek > 0:
                            rcdf = np.cumsum(rp)
                            rcdf[-1] = 1.0
                            pk = np.clip(np.searchsorted(rcdf, rng.random((n_mc, max_ek)), side="right"), 0, len(r_idx) - 1)
                            forced_draws_list.append(r_idx[pk])
                            forced_masks_list.append(np.arange(max_ek)[None, :] < est_k[:, None])

        if forced_draws_list:
            forced_draw = np.concatenate(forced_draws_list, axis=1)
            forced_mask = np.concatenate(forced_masks_list, axis=1)
            forced_cells = (self.arr_cells[forced_draw] * forced_mask).sum(axis=1)
            forced_cnt = forced_mask.sum(axis=1).astype(np.int32)
        else:
            forced_draw = np.zeros((n_mc, 0), dtype=np.int32)
            forced_mask = np.zeros((n_mc, 0), dtype=bool)
            forced_cells = np.zeros(n_mc, dtype=np.float64)
            forced_cnt = np.zeros(n_mc, dtype=np.int32)

        # 4B) 未揭示黑格自由填充池 (排除已耗尽品质、已全显品类/品质、已强制补足品质、超上限品质与超场次物理单件上限的大件)
        hid_mask = (self.arr_rar <= max_rarity_cap) & feasible_item_mask & hid_cat_mask
        for ex_r in excluded_from_free:
            hid_mask &= (self.arr_rar != ex_r)
        hid_indices = np.where(hid_mask)[0]
        if len(hid_indices) == 0:
            hid_fb = (self.arr_rar <= max_rarity_cap) & feasible_item_mask
            for ex_r in excluded_from_free:
                hid_fb &= (self.arr_rar != ex_r)
            hid_indices = np.where(hid_fb)[0]
        if len(hid_indices) == 0:
            hid_indices = np.where((self.arr_rar <= max_rarity_cap) & feasible_item_mask)[0]
        if len(hid_indices) == 0:
            hid_indices = np.where(self.arr_rar <= max_rarity_cap)[0]
        if len(hid_indices) == 0:
            hid_indices = np.arange(self.n_items, dtype=np.int32)
        hid_probs = base_weights[hid_indices].copy()
        hid_probs = hid_probs / hid_probs.sum() if hid_probs.sum() > 0 else np.ones(len(hid_indices)) / len(hid_indices)
        hid_mean_cells = float(np.dot(self.arr_cells[hid_indices], hid_probs))

        # 抽样目标全箱总占格数 ~ Uniform(90, 118)
        if no_hidden_items:
            target_cells = vis_cells.copy()
            n_free_items = np.zeros(n_mc, dtype=np.int32)
        else:
            target_cells = rng.integers(90, 119, size=n_mc).astype(np.float64)
            rem_free_cells = np.maximum(0.0, target_cells - vis_cells - forced_cells)
            if locked_total_count is not None:
                n_free_items = np.maximum(0, int(locked_total_count) - n_vis - forced_cnt)
            else:
                n_free_items = np.round(rem_free_cells / max(1.3, hid_mean_cells)).astype(np.int32)

        max_free_k = int(n_free_items.max()) if len(n_free_items) > 0 else 0
        if max_free_k > 0:
            hid_cdf = np.cumsum(hid_probs)
            hid_cdf[-1] = 1.0
            u_hid = rng.random((n_mc, max_free_k))
            hid_picks = np.clip(np.searchsorted(hid_cdf, u_hid, side="right"), 0, len(hid_indices) - 1)
            free_draw = hid_indices[hid_picks]
            free_mask = np.arange(max_free_k)[None, :] < n_free_items[:, None]
        else:
            free_draw = np.zeros((n_mc, 0), dtype=np.int32)
            free_mask = np.zeros((n_mc, 0), dtype=bool)

        if forced_draw.shape[1] > 0 and free_draw.shape[1] > 0:
            hid_draw_matrix = np.concatenate([forced_draw, free_draw], axis=1)
            k_grid = np.concatenate([forced_mask, free_mask], axis=1)
        elif forced_draw.shape[1] > 0:
            hid_draw_matrix, k_grid = forced_draw, forced_mask
        else:
            hid_draw_matrix, k_grid = free_draw, free_mask

        max_hid_k = hid_draw_matrix.shape[1]
        hid_vals = (self.arr_val[hid_draw_matrix] * k_grid).sum(axis=1) if max_hid_k > 0 else np.zeros(n_mc, dtype=np.float64)
        actual_hid_cells = (
            (self.arr_cells[hid_draw_matrix] * k_grid).sum(axis=1) if max_hid_k > 0 else np.zeros(n_mc, dtype=np.float64)
        )

        tot_vals = vis_vals + hid_vals
        tot_cells = np.clip(vis_cells + actual_hid_cells, 1.0, 120.0)

        # 5) 精确覆盖所有已由「总账」或「全仓格价」锁死的部分!
        # 防重复修正交集物品：仅同时存在品质总账和品类总账时，对品质总账做精确替换，品类总账转入后文紧致高斯似然联合约束（LP 已在矩阵中精确联立）
        deferred_cat_sums: Dict[int, int] = {}
        if locked_rarity_sum_val or locked_cat_sum_val:
            for rid, exact_sum in locked_rarity_sum_val.items():
                vis_r_val = (
                    (self.arr_val[vis_draw] * (self.arr_rar[vis_draw] == rid)).sum(axis=1)
                    if n_vis > 0
                    else 0.0
                )
                hid_r_val = (
                    (self.arr_val[hid_draw_matrix] * k_grid * (self.arr_rar[hid_draw_matrix] == rid)).sum(axis=1)
                    if max_hid_k > 0
                    else 0.0
                )
                tot_vals = tot_vals - (vis_r_val + hid_r_val) + float(exact_sum)

            if locked_rarity_sum_val and locked_cat_sum_val:
                deferred_cat_sums = dict(locked_cat_sum_val)
            else:
                for cid, exact_csum in locked_cat_sum_val.items():
                    vis_c_val = (
                        (self.arr_val[vis_draw] * (self.arr_cat[vis_draw] == cid)).sum(axis=1)
                        if n_vis > 0
                        else 0.0
                    )
                    hid_c_val = (
                        (self.arr_val[hid_draw_matrix] * k_grid * (self.arr_cat[hid_draw_matrix] == cid)).sum(axis=1)
                        if max_hid_k > 0
                        else 0.0
                    )
                    tot_vals = tot_vals - (vis_c_val + hid_c_val) + float(exact_csum)

        if locked_mean_cell_val is not None:
            # 全仓格价: 总价值 = 每格均价 * 实际占格数 (仅全显轮廓或全显物品且用粒子抽样占格时才用 vis_cells)
            cell_ref = vis_cells if no_hidden_items else target_cells
            tot_vals = float(locked_mean_cell_val) * cell_ref

        # 6) 计算盲盒池区间似然权重 + 均价/单样统计线索似然权重
        log_w = np.zeros(n_mc, dtype=np.float64)

        # 交集品类总账联合似然（当同时有品质总账时，不破坏无交集替换的前提下精确收束品类总账）
        for cid, exact_csum in deferred_cat_sums.items():
            vis_c_val = (
                (self.arr_val[vis_draw] * (self.arr_cat[vis_draw] == cid)).sum(axis=1)
                if n_vis > 0
                else 0.0
            )
            hid_c_val = (
                (self.arr_val[hid_draw_matrix] * k_grid * (self.arr_cat[hid_draw_matrix] == cid)).sum(axis=1)
                if max_hid_k > 0
                else 0.0
            )
            c_diff = (vis_c_val + hid_c_val) - float(exact_csum)
            c_sig = max(12000.0, float(exact_csum) * 0.04)
            log_w -= 0.5 * np.minimum(20.0, (c_diff / c_sig) ** 2)

        # 场次 3 个子池等权混合 (1/3 概率选中每个子池 k，真正按子池宽度归一化密度；S2/S3 平滑衔接右尾溢出至 overflow_hi)
        pool_density = np.zeros(n_mc, dtype=np.float64)
        full_span = max(1.0, float(stage_hard_max - stage_hard_min))
        for pmin, pmax in zip(pool_mins, pool_maxs):
            span_ratio = max(0.20, float(pmax - pmin) / full_span)
            pool_density += ((tot_vals >= pmin) & (tot_vals <= pmax)).astype(np.float64) / span_ratio
        if stage_id in (2, 3) and overflow_hi > stage_hard_max:
            # 实测 S2 131 局有 23 局 > 500万、9 局 > 680万（最高 771万），从 500万处平滑衔接密度 1.0 避免人为向 300万以下猛拽
            in_overflow = (tot_vals > stage_hard_max) & (tot_vals <= overflow_hi)
            tail_decay = np.exp(-2.0 * np.maximum(0.0, tot_vals - stage_hard_max) / float(overflow_hi - stage_hard_max))
            pool_density += np.where(in_overflow, 1.0 * tail_decay, 0.0)
        under_gap = np.maximum(0.0, stage_hard_min - tot_vals) / max(1.0, float(stage_hard_min) * 0.12)
        over_gap = np.maximum(0.0, tot_vals - overflow_hi) / max(1.0, float(overflow_hi) * 0.12)
        safe_density = np.maximum(1e-9, pool_density)
        log_w += np.where(pool_density > 0, np.log(safe_density), -4.0 - 4.0 * (under_gap ** 2 + over_gap ** 2))

        # 顶部官方「参考估值」正确观测模型：
        # - 仅当 vis_ref_min/max 已确认为纯可见槽区间（或精确扣除互不重叠总账后）才约束 vis_vals
        # - tot_ref_min 永远作为全箱总价值 tot_vals 的合法下界
        if n_vis > 0:
            if vis_ref_min is not None and vis_ref_min > 0:
                gap_lo = np.maximum(0.0, float(vis_ref_min) - vis_vals) / max(3500.0, float(vis_ref_min) * 0.05)
                log_w -= 3.0 * np.minimum(25.0, gap_lo ** 2)
            if vis_ref_max is not None and vis_ref_max > 0:
                gap_hi = np.maximum(0.0, vis_vals - float(vis_ref_max)) / max(8000.0, float(vis_ref_max) * 0.08)
                log_w -= 2.5 * np.minimum(25.0, gap_hi ** 2)
        if tot_ref_min is not None and tot_ref_min > 0:
            gap_tot_lo = np.maximum(0.0, float(tot_ref_min) - tot_vals) / max(5000.0, float(tot_ref_min) * 0.04)
            log_w -= 3.5 * np.minimum(25.0, gap_tot_lo ** 2)

        # 品质总占格 (测绘线索) 与箱体总占格合理性似然
        for rid, tc_r in locked_rarity_cells.items():
            vr_c = (self.arr_cells[vis_draw] * (self.arr_rar[vis_draw] == rid)).sum(axis=1) if n_vis > 0 else 0.0
            hr_c = (
                (self.arr_cells[hid_draw_matrix] * k_grid * (self.arr_rar[hid_draw_matrix] == rid)).sum(axis=1)
                if max_hid_k > 0
                else 0.0
            )
            diff_c = (vr_c + hr_c) - float(tc_r)
            sigma_c = max(2.0, float(tc_r) * 0.10)
            log_w -= 0.5 * np.minimum(16.0, (diff_c / sigma_c) ** 2)
        if not all_shapes_revealed:
            over_c = np.maximum(0.0, (vis_cells + actual_hid_cells) - 120.0) / 4.0
            under_c = np.maximum(0.0, 88.0 - (vis_cells + actual_hid_cells)) / 5.0
            log_w -= 1.5 * (over_c ** 2 + under_c ** 2)

        # 软约束线索似然加权 (如 专类均价、定格估价、紫色/金色/红色均价、顶阶估价、巨物估价)
        for scl_i, scl in enumerate(soft_stat_clues):
            target_v = float(scl.target_value)
            if scl.metric == "mean_item_value":
                if scl.filter_type == "rarity" and scl.rarity_code:
                    rid = RARITY_ORDER[scl.rarity_code]
                    v_sum = ((self.arr_val[vis_draw] * (self.arr_rar[vis_draw] == rid)).sum(axis=1) if n_vis > 0 else 0.0) + (
                        (self.arr_val[hid_draw_matrix] * k_grid * (self.arr_rar[hid_draw_matrix] == rid)).sum(axis=1) if max_hid_k > 0 else 0.0
                    )
                    v_cnt = ((self.arr_rar[vis_draw] == rid).sum(axis=1) if n_vis > 0 else 0.0) + (
                        ((self.arr_rar[hid_draw_matrix] == rid) * k_grid).sum(axis=1) if max_hid_k > 0 else 0.0
                    )
                elif scl.filter_type == "category" and scl.category_id:
                    cid = int(scl.category_id)
                    v_sum = ((self.arr_val[vis_draw] * (self.arr_cat[vis_draw] == cid)).sum(axis=1) if n_vis > 0 else 0.0) + (
                        (self.arr_val[hid_draw_matrix] * k_grid * (self.arr_cat[hid_draw_matrix] == cid)).sum(axis=1) if max_hid_k > 0 else 0.0
                    )
                    v_cnt = ((self.arr_cat[vis_draw] == cid).sum(axis=1) if n_vis > 0 else 0.0) + (
                        ((self.arr_cat[hid_draw_matrix] == cid) * k_grid).sum(axis=1) if max_hid_k > 0 else 0.0
                    )
                elif scl.filter_type == "exact_cells" and scl.exact_cells:
                    ec = int(scl.exact_cells)
                    v_sum = ((self.arr_val[vis_draw] * (self.arr_cells[vis_draw] == ec)).sum(axis=1) if n_vis > 0 else 0.0) + (
                        (self.arr_val[hid_draw_matrix] * k_grid * (self.arr_cells[hid_draw_matrix] == ec)).sum(axis=1) if max_hid_k > 0 else 0.0
                    )
                    v_cnt = ((self.arr_cells[vis_draw] == ec).sum(axis=1) if n_vis > 0 else 0.0) + (
                        ((self.arr_cells[hid_draw_matrix] == ec) * k_grid).sum(axis=1) if max_hid_k > 0 else 0.0
                    )
                else:
                    continue
                mean_est = np.where(v_cnt > 0, v_sum / np.maximum(1.0, v_cnt), 0.0)
                sigma = max(4500.0, target_v * 0.045)
                log_w += np.where(v_cnt > 0, -0.5 * np.minimum(25.0, ((mean_est - target_v) / sigma) ** 2), -6.0)
                if scl_i in mean_valid_ks:
                    # 50 倍数小数均价反推出的合法件数集合：对非法件数施以温和惩罚保留容错
                    vk_arr = np.array(mean_valid_ks[scl_i], dtype=np.int32)
                    cnt_int = np.rint(v_cnt).astype(np.int32)
                    in_valid_k = np.isin(cnt_int, vk_arr)
                    log_w += np.where(in_valid_k, 0.0, -2.2)
            elif scl.is_single_sample and scl.filter_type in ("largest_cells_item", "highest_rarity_item"):
                # 单件极值抽样约束 (如 8402 巨物估价: 随机1件占格最多藏品的价值为 2,250；8401 顶阶估价)
                all_draw = np.concatenate([vis_draw, np.where(k_grid, hid_draw_matrix, -1)], axis=1) if max_hid_k > 0 else vis_draw
                if all_draw.shape[1] > 0:
                    valid_m = all_draw >= 0
                    safe_idx = np.maximum(0, all_draw)
                    item_vals = np.where(valid_m, self.arr_val[safe_idx], -1.0)
                    if scl.filter_type == "largest_cells_item":
                        key_mat = np.where(valid_m, self.arr_cells[safe_idx], -1.0)
                    else:
                        key_mat = np.where(valid_m, self.arr_rar[safe_idx].astype(np.float64), -1.0)
                    max_key = key_mat.max(axis=1, keepdims=True)
                    in_ext = valid_m & (key_mat == max_key)
                    if scl.metric == "sum_value":
                        # 极值集合中是否存在价值接近 target_v 的单件（例如巨物仅值 2,250 说明最大占格不可能是纯 S/Z 大件！）
                        diff_mat = np.where(in_ext, np.abs(item_vals - target_v), 1e12)
                        min_diff = diff_mat.min(axis=1)
                        sigma_s = max(2500.0, target_v * 0.12)
                        log_w += -0.5 * np.minimum(16.0, (min_diff / sigma_s) ** 2)
                    elif scl.metric == "sum_cells":
                        # 顶阶量尺：最高品质单件占格匹配
                        item_cs = np.where(valid_m, self.arr_cells[safe_idx], -1.0)
                        min_diff = np.where(in_ext, np.abs(item_cs - target_v), 1e12).min(axis=1)
                        log_w += -0.5 * np.minimum(16.0, (min_diff / 0.8) ** 2)

        # 融合 HiGHS LP 数学硬边界（仅当 Level 0/1 精确求解可行时收束样本空间，彻底杜绝数学不可行外推）
        eff_lo, eff_hi = phys_lo, phys_hi
        if lp_min_total is not None and lp_max_total is not None and lp_relax_level in (0, 1):
            lp_span = max(20000.0, float(lp_max_total - lp_min_total) * 0.12)
            g_lo = np.maximum(0.0, float(lp_min_total) - tot_vals) / lp_span
            g_hi = np.maximum(0.0, tot_vals - float(lp_max_total)) / lp_span
            log_w -= 3.0 * np.minimum(16.0, g_lo ** 2 + g_hi ** 2)
            eff_lo = max(phys_lo, float(lp_min_total))
            eff_hi = min(phys_hi, float(lp_max_total))
            if eff_lo > eff_hi:
                eff_lo, eff_hi = phys_lo, phys_hi

        # 自适应 ESS 退火（Tempered Importance Sampling）：
        # 当多条约束或 OCR 噪点引发权重坍缩（有效样本量 ESS < min_ess）时，自动二分求解退火温度 beta，
        # 彻底杜绝 1 个怪胎样本独裁 100% 权重导致 std=0、safe_bid==ev_total 盲目高价接盘！
        lw_centered = log_w - float(log_w.max())
        weights = np.exp(lw_centered)
        weights /= weights.sum()
        min_ess = min(80.0, max(25.0, float(n_mc) * 0.04))
        ess = 1.0 / max(1e-12, float(np.sum(weights ** 2)))
        if ess < min_ess and n_mc > 1:
            lo_b, hi_b = 0.0, 1.0
            for _ in range(14):
                mid_b = 0.5 * (lo_b + hi_b)
                w_try = np.exp(lw_centered * mid_b)
                w_try /= w_try.sum()
                ess_try = 1.0 / max(1e-12, float(np.sum(w_try ** 2)))
                if ess_try >= min_ess:
                    lo_b = mid_b
                    weights = w_try
                else:
                    hi_b = mid_b

        # 场次物理硬边界 + HiGHS LP 精确界钳制
        tot_vals_clamped = np.clip(tot_vals, eff_lo, eff_hi)

        # 7) 计算加权分位数与期望
        order_tot = np.argsort(tot_vals_clamped)
        sorted_vals = tot_vals_clamped[order_tot]
        sorted_w = weights[order_tot]
        cum_w = np.cumsum(sorted_w)

        def w_quantile(q: float) -> int:
            idx = int(np.searchsorted(cum_w, q, side="left"))
            idx = min(max(0, idx), len(sorted_vals) - 1)
            return int(round(float(sorted_vals[idx])))

        ev_total = int(round(float(np.dot(tot_vals_clamped, weights))))
        var_total = float(np.dot((tot_vals_clamped - ev_total) ** 2, weights))
        std_total = int(round(math.sqrt(max(0.0, var_total))))
        p10 = w_quantile(0.10)
        p20 = w_quantile(0.20)
        p25 = w_quantile(0.25)
        p50 = w_quantile(0.50)
        p75 = w_quantile(0.75)
        p90 = w_quantile(0.90)

        # 硬上下界：结合槽位最低/最高可能与场次盲盒池物理边界
        vis_hard_min = sum(sv.min_val for sv in slot_valuations)
        vis_hard_max = sum(sv.max_val for sv in slot_valuations)
        hard_min_total = max(stage_hard_min, vis_hard_min)
        if ref_min_value is not None and ref_min_value > 0:
            hard_min_total = max(hard_min_total, min(int(phys_hi), ref_min_value))
        hard_max_total = int(phys_hi)
        if all_shapes_revealed:
            if locked_mean_cell_val:
                est_exact = int(round(locked_mean_cell_val * known_exp_cells))
                hard_min_total = max(hard_min_total, min(int(phys_hi), est_exact))
                hard_max_total = max(hard_min_total, min(int(phys_hi), est_exact))
            else:
                hard_max_total = max(hard_min_total, min(int(phys_hi), vis_hard_max))
                if ref_max_value is not None and ref_max_value > 0:
                    hard_max_total = max(hard_min_total, min(hard_max_total, ref_max_value))
        if lp_min_total is not None and lp_max_total is not None and lp_relax_level in (0, 1):
            hard_min_total = max(hard_min_total, min(int(phys_hi), lp_min_total))
            hard_max_total = max(hard_min_total, min(hard_max_total, lp_max_total))

        hidden_exp_cells = 0.0 if no_hidden_items else float(np.dot(actual_hid_cells, weights))
        hidden_ev_sum = max(0, ev_total - visible_ev_sum)

        # 8) 博弈竞拍最优解计算 (剥离沉没成本 + 计入 25% 溢价分红期权 + 4人共同价值拍卖赢家诅咒折价)
        min_inc = st["min_bid_increment"]
        start_bid = st["starting_bid"]
        next_min_raise = max(start_bid, current_highest_bid + min_inc) if current_highest_bid > 0 else start_bid

        # 若此时停手，对手以 current_highest_bid 成交时我方获得的 25% 溢价分红期望
        # 实盘证实分红基数为获拍者总花费（裸拍价 + 门票 + 线索/抢拍费），按场次补入保守对手附加成本估计
        if current_highest_bid > 0:
            opp_extra_fee = {1: 6_000, 2: 60_000, 3: 120_000}.get(stage_id, 0)
            if opponent_flash_bid:
                opp_extra_fee += int(flash_bid_fee or {1: 20_000, 2: 100_000, 3: 200_000}.get(stage_id, 0))
            overpay_samples = np.maximum(0.0, float(current_highest_bid + opp_extra_fee) - tot_vals_clamped)
            exp_pass_div = int(round(0.25 * float(np.dot(overpay_samples, weights))))
        else:
            exp_pass_div = 0

        # 博弈最优停手上限：
        # 4人共同价值拍卖存在「赢家诅咒」逆向选择折价；大众场(0门票/高溢价)折价更严防接盘非酋箱，新贵/富豪场适度温和防错失大肥箱
        unk_ratio = min(1.0, hidden_exp_cells / 90.0)
        wc_base = int(round((1.0 - 0.45 * unk_ratio) * ev_total + (0.45 * unk_ratio) * p50))
        if stage_id == 1:
            common_val_discount = int(round(std_total * (0.26 + 0.14 * unk_ratio)))
        else:
            common_val_discount = int(round(std_total * (0.20 + 0.14 * unk_ratio)))
        wc_adjusted_ref = max(stage_hard_min, wc_base - common_val_discount)
        p18 = w_quantile(0.18)

        # 吸收社区版终局对手行为观测信号 (严控防疯子红线)：
        # 仅当终局有 >=2 名独立对手竞相出价、且次高对手价超过当前估值但仍严格低于 HiGHS 上界时，
        # 才认为存在多人共享的看多私密线索，对参考锚点做至多 +7% 的轻度顺势校准；单人独疯绝不跟进！
        opp_signal_note = ""
        if phase == "final_auction" and not opponent_flash_bid and opponent_bids:
            active_opp = sorted((int(b) for b in opponent_bids if b and int(b) > 0), reverse=True)
            if len(active_opp) >= 2:
                second_opp = active_opp[1]
                lp_cap_val = lp_max_total if (lp_max_total is not None and lp_relax_level in (0, 1)) else int(phys_hi)
                if second_opp > ev_total and second_opp <= lp_cap_val:
                    max_lift = int(round(ev_total * 0.07))
                    lift = min(max_lift, int(round((second_opp - ev_total) * 0.35)))
                    if lift > 0:
                        wc_adjusted_ref = min(lp_cap_val, wc_adjusted_ref + lift)
                        opp_signal_note = f"（检测到多名对手竞价至次高 {second_opp:,}，已温和校准红线 +{lift:,}）"

        # 若对手(2P/3P/4P)发起了提前抢拍，其独占「仅抢拍者可查看」私密线索（更强非对称信息逆向选择）
        flash_tag = f"{flash_bidder_seat}抢拍" if (opponent_flash_bid and flash_bidder_seat) else "对手抢拍"
        if opponent_flash_bid:
            info_spread = max(0, p75 - p25)
            adverse_discount = int(round(info_spread * (0.20 + 0.18 * unk_ratio) + std_total * 0.15))
            wc_adjusted_ref = max(p18, wc_adjusted_ref - adverse_discount)
            walk_away_ceiling = max(start_bid, min(ev_total, wc_adjusted_ref) - exp_pass_div)
            safe_bid_target = max(
                start_bid,
                min(walk_away_ceiling, int(round(0.20 * wc_adjusted_ref + 0.80 * p18)) - exp_pass_div),
            )
        else:
            walk_away_ceiling = max(start_bid, min(ev_total + int(round(ev_total * 0.07)) if opp_signal_note else ev_total, wc_adjusted_ref) - exp_pass_div)
            # 稳赚买价上限: 锚定在下五分位 P20 ~ 下四分位 P25 之间，严防非酋箱亏损
            safe_bid_target = max(
                start_bid,
                min(walk_away_ceiling, int(round(0.25 * wc_adjusted_ref + 0.45 * p25 + 0.30 * p20)) - exp_pass_div),
            )
            if lp_min_total is not None and lp_relax_level in (0, 1) and lp_min_total > safe_bid_target:
                # 若 HiGHS 严格证明全箱最低值高于 P20 估价，安全托底至 lp_min 的 95%（仍不超过红线）
                safe_bid_target = min(walk_away_ceiling, max(safe_bid_target, int(round(lp_min_total * 0.95)) - exp_pass_div))
        exp_next_bid_profit = wc_adjusted_ref - next_min_raise

        # 8) 抢拍 (Flash Bid) 决策评估
        # 实盘铁证：第 2 回合信息不足且抢拍费最高(15万/30万)，盲目抢拍既砍掉 R3/R4 免费线索又向对手广播肥箱信号，严重负 EV！
        # 因此：严禁第 2 回合抢拍；仅在 R3/R4 信息充分(隐藏黑格 <= 45)、且保底分位 P25 扣除抢拍费后仍远超真实场均时才建议抢拍。
        stage_mid = int(round(sum((a + b) * 0.5 for a, b in zip(pool_mins, pool_maxs)) / len(pool_mins)))
        # 新贵/富豪场真实分布右偏，基准线对齐实测真实均值（18局 S3 实测均值约 535万）
        emp_base = {1: 315_000, 2: 3_150_000, 3: 5_350_000}.get(stage_id, stage_mid)
        flash_ref_mid = max(stage_mid, emp_base)
        flash_adv = None
        should_flash_bid = False
        has_enough_info = (
            (round_num in (3, 4))
            and (hidden_exp_cells <= 45.0)
            and ((len(grid_items) >= 12) or (len(stat_clues) >= 2))
        )
        if flash_bid_fee and flash_bid_fee > 0 and not opponent_flash_bid and not my_flash_bid:
            info_edge = ev_total - flash_ref_mid
            flash_adv = info_edge - flash_bid_fee
            min_edge_req = max(min_inc * 2.0, flash_bid_fee * 2.5)
            if (
                has_enough_info
                and flash_adv > min_edge_req
                and p25 > (flash_ref_mid + flash_bid_fee * 2.0)
            ):
                should_flash_bid = True
                flash_advice = (
                    f"强烈建议抢拍！当前估值 ({ev_total:,}，保底P25={p25:,}) 远超本场真实均值 ({flash_ref_mid:,})，"
                    f"支付 {flash_bid_fee:,} 抢拍费锁箱优势约 +{flash_adv:,}。"
                )
            else:
                flash_advice = (
                    f"不建议抢拍（抢拍费 {flash_bid_fee:,}）。保留第3~4回合免费情报、省下高额沉没抢拍费进终局博弈期望更高。"
                )
        elif opponent_flash_bid or my_flash_bid:
            flash_advice = "本局抢拍已触发，无需再抢拍。"
        else:
            flash_advice = "当前非抢拍窗口（第2~4回合线索阶段可评估抢拍性价比）。"

        # 9) 生成大白话行动结论（一眼看懂该买还是该停）
        opp_prefix = f"【⚡防{flash_tag}甩锅已折价】" if opponent_flash_bid else ""
        if phase == "final_auction" and my_leading_final and current_highest_bid > 0:
            action_level = "leading"
            action_headline = (
                f"✅ {opp_prefix}我方当前最高价领先（{current_highest_bid:,}），静待结算！"
                f"（稳赚 ≤ {safe_bid_target:,} ｜ 红线 {walk_away_ceiling:,}）"
            )
            action_detail = (
                f"当前我方已在 1st 领先无需加价。若对手反超：下一口在红线 {walk_away_ceiling:,} 以内再跟，"
                f"超过红线立刻放手吃 25% 溢价分红。"
            )
        elif phase == "flash_bid":
            if opponent_flash_bid:
                action_level = "cautious_bid"
                action_headline = (
                    f"⚡ {flash_tag}生效（对手握有私密线索）！防看空甩锅：终局超 {walk_away_ceiling:,} 绝不接盘"
                )
                action_detail = (
                    f"右侧线索『仅抢拍者可查看』！对手若私密看到大货会自己猛抬（你白拿25%分红）；"
                    f"若他私密开出烂货在终局突然停手，千万别高价接盘，仅在 ≤ {safe_bid_target:,} 抄底才稳赚。"
                )
            else:
                action_level = "strong_bid"
                action_headline = (
                    f"⚡ 我方抢拍已锁定！奖励线索已计入：终局稳赚 ≤ {safe_bid_target:,} ｜ 红线 {walk_away_ceiling:,}"
                )
                action_detail = (
                    f"这箱货当前估值 {ev_total:,}（正常范围 {p10:,} ~ {p90:,}），等倒计时结束进入最终出价阶段即可。"
                )
        elif phase == "final_auction" and current_highest_bid <= 0:
            if next_min_raise <= safe_bid_target:
                action_level = "strong_bid"
                action_headline = f"🟢 {opp_prefix}终局无人出价！起拍价 {next_min_raise:,} 远低于稳赚线，直接按【最低出价】抢先手！"
                action_detail = (
                    f"这箱估价 {ev_total:,}（稳赚 ≤ {safe_bid_target:,}，红线 {walk_away_ceiling:,}），直接底价出价避免流拍。"
                )
            elif next_min_raise <= walk_away_ceiling:
                action_level = "cautious_bid"
                action_headline = f"🟡 {opp_prefix}起拍价 {next_min_raise:,} 贴近红线 {walk_away_ceiling:,}，可谨慎出一口底价"
                action_detail = f"这箱估价 {ev_total:,}，底价利润较薄，出完底价后别人再抬就直接停手。"
            else:
                action_level = "stop_loss"
                action_headline = f"🛑 {opp_prefix}连起拍价 {next_min_raise:,} 都超过红线 {walk_away_ceiling:,}，直接放弃！"
                action_detail = f"这箱货估价仅 {ev_total:,}，起拍价都不划算，果断旁观。"
        elif current_highest_bid <= 0 and phase == "clue_public":
            action_level = "clue_advice"
            if my_phase_ready:
                action_headline = f"✅ 公共线索已确认【继续】，静候其他玩家...（这箱约值 {ev_total:,}）"
            elif should_flash_bid:
                action_level = "strong_bid"
                action_headline = f"📢 公共线索已读入：这箱超肥（约值 {ev_total:,}），建议长按 X【提前竞拍({flash_bid_fee:,})】！"
            else:
                action_headline = f"📢 公共线索已自动计入：点右下角【继续】即可（这箱目前约值 {ev_total:,}）"
            action_detail = (
                f"公共线索全员免费共享无需购买。当前估算稳赚买价 ≤ {safe_bid_target:,}，终局生死红线 {walk_away_ceiling:,}。"
            )
        elif current_highest_bid <= 0:
            action_level = "clue_advice"
            action_headline = (
                f"💡 {opp_prefix}终局出价线：≤ {safe_bid_target:,} 抄底稳赚 ｜ 超过 {walk_away_ceiling:,} 立刻停手"
            )
            action_detail = (
                f"{opp_prefix}这箱公开信息估价 {ev_total:,}（正常落在 {p10:,} ~ {p90:,}）。"
                + (
                    f"{flash_tag}者独占私密线索，防其看空弃拍甩锅，已自动收紧安全接盘上限至 {walk_away_ceiling:,}。"
                    if opponent_flash_bid
                    else f"前面已花的 {sunk_cost:,} 门票线索费不管拍不拍都回不来，终局千万别为了回本硬追超过 {walk_away_ceiling:,}。"
                )
            )
        elif current_highest_bid >= ev_total:
            action_level = "pass_dividend"
            action_headline = f"🎁 立刻停手别加价！对手买贵当冤大头了，坐等系统白送你 +{exp_pass_div:,} 分红"
            action_detail = (
                f"场上最高价 {current_highest_bid:,} 已经超过这箱货的价值 {ev_total:,}！"
                f"按规则买贵的部分会分给没买的3人各25%（预计白拿 +{exp_pass_div:,}）；你若反超到 {next_min_raise:,} 反而倒亏 {next_min_raise - ev_total:,}。"
            )
        elif next_min_raise > walk_away_ceiling:
            action_level = "stop_loss"
            action_headline = f"🛑 {opp_prefix}别再加价！下一口 {next_min_raise:,} 已超红线 {walk_away_ceiling:,}"
            action_detail = (
                f"{opp_prefix}再加一口风险过高（预计净亏 {abs(exp_next_bid_profit):,}），立即停手让对手自己买单，还能白分 25% 溢价分红（当前约 +{exp_pass_div:,}）。"
            )
        elif next_min_raise <= safe_bid_target:
            action_level = "strong_bid"
            action_headline = f"🟢 {opp_prefix}放心加价到 {next_min_raise:,}！（预计净赚 +{exp_next_bid_profit:,}）"
            action_detail = (
                f"加完这口（{next_min_raise:,}）仍在安全抄底线 {safe_bid_target:,} 以内，就算对手抢拍看空弃拍你也能稳赚。"
                if opponent_flash_bid
                else f"加完这口（{next_min_raise:,}）仍在稳赚安全线 {safe_bid_target:,} 以内，离生死红线 {walk_away_ceiling:,} 还有很大赚钱空间。"
            )
        else:
            action_level = "cautious_bid"
            action_headline = f"🟡 {opp_prefix}谨慎跟一口到 {next_min_raise:,}（逼近红线 {walk_away_ceiling:,}，跟完即停）"
            action_detail = (
                f"{opp_prefix}已超过稳赚线 {safe_bid_target:,}，利润变薄；跟完这口别人再加就立刻放手坐等分红。"
            )
        if opp_signal_note and phase == "final_auction":
            action_detail = action_detail + opp_signal_note

        # 10) 评估当前画面右侧 3 张实时候选线索卡（线索购买 / 线索拍卖 直接给出点哪张）
        stage_mid_val = int(round(sum((a + b) * 0.5 for a, b in zip(pool_mins, pool_maxs)) / len(pool_mins)))
        top_theme_cat = max(range(1, 7), key=lambda c: theme_probs[c - 1])
        top_theme_name = self.categories[top_theme_cat]["name_cn"]

        card_advices: List[CandidateCardAdvice] = []
        if candidate_clues:
            for opt in candidate_clues:
                fair_v, why = self._estimate_clue_fair_value(
                    clue_id=opt.clue_id,
                    stage_id=stage_id,
                    stage_mid=stage_mid_val,
                    all_shapes_revealed=bool(all_shapes_revealed),
                    has_mean_cell_val=(locked_mean_cell_val is not None),
                    locked_rarity_sum_val=locked_rarity_sum_val,
                    locked_cat_sum_val=locked_cat_sum_val,
                    top_theme_cat=top_theme_cat,
                    ref_max_value=ref_max_value,
                    ev_total=ev_total,
                    std_total=std_total,
                    round_num=round_num,
                    max_rarity_cap=max_rarity_cap,
                    required_max_rarity=required_max_rarity,
                    locked_rarity_count=locked_rarity_count,
                    locked_rarity_cells=locked_rarity_cells,
                    exhausted_rarities=exhausted_rarities | ex_hid_rars,
                    exhausted_categories=ex_hid_cats,
                    all_items_visible=bool(all_items_visible),
                    lp_min_total=lp_min_total,
                    lp_max_total=lp_max_total,
                )
                surplus = fair_v - opt.button_price
                style_min_surplus = get_clue_surplus_threshold(bid_style, stage_id, phase)
                if opt.my_leading:
                    v_tag = "🔒我方领先"
                elif not opt.available:
                    v_tag = "🔒不可点"
                elif style_min_surplus is None:
                    v_tag = "✅免费必领" if opt.button_price == 0 else "⏭️零成本跳过"
                elif surplus >= style_min_surplus:
                    v_tag = "✅超值推荐" if surplus >= max(300, style_min_surplus) else "🟡保本可选"
                elif surplus >= 0:
                    v_tag = "⏭️未达策略线"
                else:
                    v_tag = "❌溢价别碰"
                card_advices.append(
                    CandidateCardAdvice(
                        slot_pos=opt.slot_pos,
                        slot_label=opt.slot_label,
                        clue_id=opt.clue_id,
                        star=opt.star,
                        name_cn=opt.name_cn,
                        button_price=opt.button_price,
                        fair_value=fair_v,
                        net_surplus=surplus,
                        available=opt.available,
                        my_leading=opt.my_leading,
                        verdict_tag=v_tag,
                        reason=why,
                    )
                )

            # 在线索购买或线索拍卖阶段，直接用最醒目的顶部主标题告诉用户点哪一张卡！
            if current_highest_bid <= 0 and phase in ("clue_buy", "clue_auction", "clue_phase"):
                phase_cn = "线索拍卖" if phase == "clue_auction" else "线索购买"
                clickable = [ca for ca in card_advices if ca.available and not ca.my_leading]
                leading_mine = [ca for ca in card_advices if ca.my_leading]

                if my_phase_ready and phase == "clue_buy":
                    action_level = "clue_advice"
                    action_headline = f"✅ 本轮线索购买已确认【继续】，静候其他玩家...（箱子约值 {ev_total:,}）"
                elif round_purchased_done and phase == "clue_buy":
                    if should_flash_bid:
                        action_level = "strong_bid"
                        action_headline = f"⚡ 本轮已买完：长按 X【提前竞拍({flash_bid_fee:,})】锁箱（估值 {ev_total:,}）"
                    else:
                        action_level = "clue_advice"
                        action_headline = f"✅ 本轮线索已买完：点右下角【继续】（当前盲盒期望 {ev_total:,}，封顶 {walk_away_ceiling:,}）"
                elif leading_mine:
                    lm = leading_mine[0]
                    action_level = "clue_advice"
                    action_headline = f"✅ {phase_cn}：你已锁定【{lm.slot_label} {lm.name_cn}】，按钮已灰等倒计时结束即可（箱子约值 {ev_total:,}）"
                elif not clickable and phase == "clue_auction":
                    action_level = "clue_advice"
                    action_headline = f"⏳ 线索拍卖已锁定/截止：无需操作，等自动进入下一阶段（这箱大概值 {ev_total:,}）"
                elif clickable:
                    best_c = max(clickable, key=lambda x: x.net_surplus)
                    worst_c = min(clickable, key=lambda x: x.net_surplus)
                    style_min_surplus = get_clue_surplus_threshold(bid_style, stage_id, phase)
                    if style_min_surplus is None:
                        free_cands = [ca for ca in clickable if ca.button_price == 0]
                        if free_cands and phase == "clue_buy":
                            bf = max(free_cands, key=lambda x: x.fair_value)
                            action_level = "strong_bid"
                            action_headline = f"👉 线索购买(零成本)：免费领【{bf.slot_label}】{bf.star}★{bf.name_cn}（免费 / 值 {bf.fair_value:,}）"
                        else:
                            action_level = "pass_dividend"
                            action_headline = (
                                f"🛑 {phase_cn}(零成本)：0 线索费不花钱，直接跳过省硬币！（箱子约值 {ev_total:,}）"
                            )
                    elif best_c.net_surplus >= style_min_surplus:
                        action_level = "strong_bid" if best_c.net_surplus >= max(300, style_min_surplus) else "cautious_bid"
                        warn_tail = (
                            f" ｜ ❌别点{worst_c.slot_label.split()[0]}({worst_c.button_price:,}亏)"
                            if worst_c.slot_pos != best_c.slot_pos and worst_c.net_surplus < -250
                            else f" ｜ 箱子约值 {ev_total:,}"
                        )
                        verb = "买" if phase == "clue_buy" else "点"
                        action_headline = (
                            f"👉 {phase_cn}：{verb}【{best_c.slot_label}】{best_c.star}★{best_c.name_cn}"
                            f"（花 {best_c.button_price:,} / 值 {best_c.fair_value:,}）{warn_tail}"
                        )
                    else:
                        action_level = "pass_dividend"
                        sty_tag = "精打细算" if bid_style == "frugal" else "均衡博弈"
                        if phase == "clue_buy":
                            action_headline = (
                                f"🛑 线索购买({sty_tag})：最高【{best_c.slot_label}】净益 {best_c.net_surplus:+,} 未达 {style_min_surplus:+,} 门槛，直接点【继续】省钱！"
                            )
                        else:
                            action_headline = (
                                f"🛑 线索拍卖({sty_tag})：最高净益 {best_c.net_surplus:+,} 未达 {style_min_surplus:+,} 门槛，观望省钱！（箱子约值 {ev_total:,}）"
                            )
                # 将 3 张卡完整估值对比写入副标题
                card_summary_parts = [
                    f"{ca.slot_label}[{ca.star}★{ca.name_cn} 现价{ca.button_price:,}/估效{ca.fair_value:,} {ca.verdict_tag}]"
                    for ca in card_advices
                ]
                action_detail = " ｜ ".join(card_summary_parts)

        # 动态生成通用线索选购优先级提示
        clue_recs: List[str] = []
        if not all_shapes_revealed and locked_mean_cell_val is not None:
            clue_recs.append("【王炸组合】已获「全仓格价」，立刻找 6★「全库透视」数清总格数即可 100% 锁死全箱精确总价！")
        elif all_shapes_revealed and locked_mean_cell_val is None:
            clue_recs.append("【王炸组合】已全显轮廓，若刷出 6★「全仓格价」可直接乘出全箱精确总价！")
        if 5 not in locked_rarity_sum_val and max_rarity_cap >= 5:
            clue_recs.append("优先拿 6★「红色总账 / 红色清点 / 顶阶现身」：Z级红货单件差价达 20万~400万（如骸影·太初梦魇仅20万）。")
        if 4 not in locked_rarity_sum_val and stage_id >= 2:
            clue_recs.append("次选 5★「金色总账 / 金色均价」：直接消除 S 级大件（保险箱/雕塑/武备）的最大估值方差。")
        if top_theme_cat not in locked_cat_sum_val:
            clue_recs.append(f"本局疑似【{top_theme_name}】主题加成（后验 {theme_probs[top_theme_cat-1]*100:.0f}%），对应「专类总账/品类开箱」性价比最高。")
        clue_recs.append("避坑低星随机单件线索（如 2~3★ 随机品类/巨物寻踪），信息收益低于线索费。")

        # 11) 汇总可带入迷宫诡域仓库的高价值候选藏品
        carry_highlights: List[Dict[str, Any]] = []
        seen_cids = set()
        for sv in slot_valuations:
            for tc in sv.top_candidates:
                if tc["can_carry_out"] and tc["prob"] >= 0.18 and tc["value"] >= (50000 if stage_id == 1 else 180000):
                    if tc["item_id"] not in seen_cids:
                        seen_cids.add(tc["item_id"])
                        carry_highlights.append(
                            {
                                "slot": f"({sv.row+1},{sv.col+1})",
                                "name_cn": tc["name_cn"],
                                "rarity_code": tc["rarity_code"],
                                "value": tc["value"],
                                "prob": tc["prob"],
                            }
                        )
        carry_highlights.sort(key=lambda x: (-x["value"] * x["prob"]))

        theme_dict = {
            self.categories[c]["name_cn"]: round(float(theme_probs[c - 1]), 3)
            for c in range(1, 7)
        }

        return ValuationReport(
            stage_id=stage_id,
            stage_name=st["name_cn"],
            all_shapes_revealed=bool(all_shapes_revealed),
            visible_slot_count=len(slot_valuations),
            known_expected_cells=round(known_exp_cells, 1),
            hidden_expected_cells=round(hidden_exp_cells, 1),
            theme_posterior=theme_dict,
            ev_total=ev_total,
            std_total=std_total,
            p10_total=p10,
            p25_total=p25,
            p50_total=p50,
            p75_total=p75,
            p90_total=p90,
            hard_min_total=hard_min_total,
            hard_max_total=hard_max_total,
            visible_ev_sum=visible_ev_sum,
            hidden_ev_sum=hidden_ev_sum,
            sunk_cost=sunk_cost,
            current_highest_bid=current_highest_bid,
            my_bid=my_bid,
            walk_away_ceiling=walk_away_ceiling,
            safe_bid_target=safe_bid_target,
            expected_pass_dividend=exp_pass_div,
            expected_next_bid_profit=exp_next_bid_profit,
            next_min_raise_bid=next_min_raise,
            action_headline=action_headline,
            action_detail=action_detail,
            action_level=action_level,
            flash_bid_fee=flash_bid_fee,
            flash_bid_ev_advantage=flash_adv,
            flash_bid_advice=flash_advice,
            clue_recommendations=clue_recs[:4],
            card_advices=card_advices,
            should_flash_bid=should_flash_bid,
            my_leading_final=bool(my_leading_final and current_highest_bid > 0),
            lp_min_total=lp_min_total,
            lp_max_total=lp_max_total,
            lp_relax_level=lp_relax_level,
            slot_valuations=slot_valuations,
            carry_out_highlights=carry_highlights[:6],
        )

    def _estimate_clue_fair_value(
        self,
        clue_id: int,
        stage_id: int,
        stage_mid: int,
        all_shapes_revealed: bool,
        has_mean_cell_val: bool,
        locked_rarity_sum_val: Dict[int, int],
        locked_cat_sum_val: Dict[int, int],
        top_theme_cat: int,
        ref_max_value: Optional[int],
        ev_total: int = 0,
        std_total: int = 0,
        round_num: Optional[int] = None,
        max_rarity_cap: int = 5,
        required_max_rarity: Optional[int] = None,
        locked_rarity_count: Optional[Dict[int, int]] = None,
        locked_rarity_cells: Optional[Dict[int, int]] = None,
        exhausted_rarities: Optional[set] = None,
        exhausted_categories: Optional[set] = None,
        all_items_visible: bool = False,
        lp_min_total: Optional[int] = None,
        lp_max_total: Optional[int] = None,
    ) -> Tuple[int, str]:
        """计算单张候选线索在当前盘面下的动态信息增益心理最高价（硬币）与简短理由"""
        cl = self.clues_by_id.get(clue_id)
        if not cl:
            return 800, "常规线索"
        locked_rarity_count = locked_rarity_count or {}
        locked_rarity_cells = locked_rarity_cells or {}
        exhausted_rarities = exhausted_rarities or set()
        exhausted_categories = exhausted_categories or set()

        stage_key = f"stage_{stage_id}"
        # 个人线索商店统一售价: 大众场1,000 / 新贵场3,000 / 富豪场6,000
        shop_p = {1: 1000, 2: 3000, 3: 6000}.get(stage_id, 1000)
        rp = cl.get("rule_parsed") or {}
        kind = rp.get("kind", "")
        fields = rp.get("reveal_fields", [])
        metric = rp.get("metric", "")
        flt = rp.get("filter") or rp.get("target") or ""

        # 动态盘面不确定度系数 + 回合复利系数（吸收社区版动态线索价值思想）
        rel_unc = (float(std_total) / max(1.0, float(ev_total))) if ev_total > 0 else 0.18
        lp_narrow = (
            lp_min_total is not None
            and lp_max_total is not None
            and ev_total > 0
            and (lp_max_total - lp_min_total) <= ev_total * 0.12
        )
        if (all_shapes_revealed and has_mean_cell_val) or rel_unc < 0.04 or lp_narrow:
            unc_mult = 0.35
        elif rel_unc < 0.09:
            unc_mult = 0.72
        elif rel_unc > 0.22:
            unc_mult = 1.22
        else:
            unc_mult = 1.0

        # 前期买全局/统计线索有跨回合协同复利；第4回合低星单件卡衰减
        rnd_mult_global = {1: 1.08, 2: 1.04, 3: 1.00, 4: 0.96}.get(round_num or 2, 1.0)
        rnd_mult_random = {1: 1.05, 2: 1.00, 3: 0.94, 4: 0.84}.get(round_num or 2, 1.0)

        # 1) 全库透视 / 明镜之眼 / 全仓格价
        if clue_id == 1001:  # 全库透视
            if all_shapes_revealed:
                return 0, "已全显轮廓，无需重买"
            if has_mean_cell_val:
                return int(stage_mid * 0.08), "配合全仓格价100%锁死真值"
            return int(round(shop_p * 4.5 * unc_mult * rnd_mult_global)), "全箱轮廓一次看清"
        if clue_id == 8002:  # 全仓格价
            if has_mean_cell_val:
                return 0, "已有全仓格价"
            if all_shapes_revealed:
                return int(stage_mid * 0.08), "配合已知总格数100%锁死真值"
            return int(round(shop_p * 5.0 * unc_mult * rnd_mult_global)), "直接锁定全箱总价±12%"
        if kind == "reveal_all" and "rarity" in fields:
            if all_items_visible:
                return int(shop_p * 0.15), "全箱品质已亮，无需重买"
            return int(round(shop_p * 4.2 * unc_mult * rnd_mult_global)), "全箱品质颜色一次全亮"

        # 2) 数值统计类 (总账 / 均价 / 清点 / 测绘 / 顶阶探测)
        if kind.startswith("stat_"):
            if metric == "max_rarity":
                if required_max_rarity is not None:
                    return 0, "已探明最高品质，无需重买"
                return int(round(shop_p * (1.25 if stage_id == 1 else 1.6) * unc_mult * rnd_mult_global)), "探明全箱最高品质天花板"
            if metric == "count_items" and flt == "all_items":
                return int(round(shop_p * 2.1 * unc_mult * rnd_mult_global)), "获知全箱总件数"
            if flt == "rarity":
                rc = rp.get("rarity_code", "A")
                rid = RARITY_ORDER.get(rc, 3)
                if rid > max_rarity_cap:
                    return 0, f"已证实箱内无{rc}级藏品，废卡别买"
                if rid in locked_rarity_sum_val:
                    return int(shop_p * 0.20), "该品质总账已锁，重复度高"
                if rid in exhausted_rarities and metric in ("count_items", "sum_cells"):
                    return int(shop_p * 0.20), f"{rc}级已全部摸清，无需重复统计"
                mult_table = {
                    "sum_value": {"Z": 4.2 if stage_id >= 2 else 1.4, "S": 3.6 if stage_id >= 2 else 1.6, "A": 2.2, "B": 1.05, "C": 0.70},
                    "mean_item_value": {"Z": 3.4 if stage_id >= 2 else 1.2, "S": 2.8 if stage_id >= 2 else 1.4, "A": 1.9, "B": 0.85, "C": 0.60},
                    "count_items": {"Z": 3.0 if stage_id >= 2 else 1.3, "S": 2.2 if stage_id >= 2 else 1.2, "A": 1.35, "B": 0.75, "C": 0.55},
                    "sum_cells": {"Z": 2.6 if stage_id >= 2 else 1.2, "S": 2.1 if stage_id >= 2 else 1.2, "A": 1.30, "B": 0.75, "C": 0.55},
                }
                m = mult_table.get(metric, {}).get(rc, 1.0)
                syn_tag = ""
                if rc == "Z" and required_max_rarity == 5:
                    m *= 1.35
                    syn_tag = "·已确认有Z协同提权"
                elif rc == "Z" and ref_max_value is not None and 0 < ref_max_value < 450000:
                    m *= 0.65
                if metric == "mean_item_value" and rid in locked_rarity_count and locked_rarity_count[rid] > 0:
                    m *= 1.28
                    syn_tag = "·配合清点件数直算总账"
                elif metric == "count_items" and rid in locked_rarity_cells:
                    m *= 1.15
                return int(round(shop_p * m * unc_mult * rnd_mult_global)), f"量化{rc}级藏品估值{syn_tag}"
            if flt == "category":
                cid = rp.get("category_id", 1)
                if cid in locked_cat_sum_val:
                    return int(shop_p * 0.25), "该品类总账已锁"
                m = 2.8 if metric == "sum_value" else 1.9
                if cid == top_theme_cat:
                    m *= 1.22
                if cid in (3, 4, 5):
                    m *= 1.15
                return int(round(shop_p * m * unc_mult * rnd_mult_global)), "锁定单品类价值分布"
            if flt == "exact_cells":
                ec = rp.get("cells", 2)
                m = 1.85 if ec in (1, 2, 4) else (1.52 if stage_id == 1 else 1.8)
                return int(round(shop_p * m * unc_mult * rnd_mult_global)), f"约束{ec}格藏品均价"
            if kind == "stat_single_sample":
                m = 1.9 if flt == "highest_rarity_item" and metric == "sum_value" else 1.15
                if flt == "highest_rarity_item" and required_max_rarity == 5:
                    m *= 1.25
                return int(round(shop_p * m * unc_mult * rnd_mult_global)), "单件极值抽样"

        # 3) 极值单件揭示类 (头筹现身 / 顶阶现身 / 巨物现身 / 最大占格多属性)
        if kind == "reveal_extremum_item":
            if "full_item" in fields:
                m = 3.8 if flt in ("highest_value_item", "highest_rarity_item") else 2.8
                if flt in ("highest_value_item", "highest_rarity_item") and required_max_rarity == 5:
                    m *= 1.20
                return int(round(shop_p * m * unc_mult * rnd_mult_global)), "直接亮出极值大货真身"
            n_f = len(fields)
            m = {3: 2.48, 2: 1.65, 1: 0.78}.get(n_f, 1.1)
            return int(round(shop_p * m * unc_mult * rnd_mult_random)), f"揭示极值大件{n_f}项属性"

        # 4) 按条件整批揭示（修复 14 张卡实际 rule_parsed.kind 分派：reveal_by_rarity / reveal_random_categories / reveal_fixed_category）
        if kind == "reveal_by_rarity":
            rc = rp.get("rarity_code", "A")
            rid = RARITY_ORDER.get(rc, 3)
            if rid > max_rarity_cap:
                return 0, f"已证实箱内无{rc}级藏品，废卡别买"
            if rid in exhausted_rarities:
                return int(shop_p * 0.20), f"{rc}级已全部摸清，无需重买"
            m_map = {
                "Z": 3.6 if stage_id >= 2 else 1.30,
                "S": 2.8 if stage_id >= 2 else 1.40,
                "A": 1.65,
                "B": 0.95,
                "C": 0.60,
            }
            m = m_map.get(rc, 1.2)
            syn_tag = ""
            if rc == "Z" and required_max_rarity == 5:
                m *= 1.25
                syn_tag = "·已确认有Z协同提权"
            return int(round(shop_p * m * unc_mult * rnd_mult_global)), f"整组揭示全部{rc}级轮廓{syn_tag}"

        if kind == "reveal_random_categories":
            rem_ratio = max(0.20, float(6 - len(exhausted_categories)) / 6.0)
            cnt = rp.get("count") or 1
            if "full_item" in fields:
                m = 4.2 * (0.40 + 0.60 * rem_ratio)
                return int(round(shop_p * m * unc_mult * rnd_mult_global)), "整类藏品直接开箱现身"
            m = (2.35 if cnt >= 2 else 1.55) * (0.35 + 0.65 * rem_ratio)
            return int(round(shop_p * m * unc_mult * rnd_mult_global)), f"随机{cnt}品类全亮品质与品类"

        if kind == "reveal_fixed_category":
            cid = rp.get("category_id")
            if cid in exhausted_categories:
                return int(shop_p * 0.25), "该品类已被揭示，避免重复购买"
            m = 1.55
            if cid == top_theme_cat:
                m *= 1.22
            if cid in (3, 4, 5):
                m *= 1.18
            return int(round(shop_p * m * unc_mult * rnd_mult_global)), "专类整组轮廓鉴影"

        if kind == "reveal_filtered_items":
            if "full_item" in fields:
                return int(round(shop_p * 4.2 * unc_mult * rnd_mult_global)), "整类藏品直接开箱现身"
            n_f = len(fields)
            cnt = rp.get("count") or 2
            m = 2.4 if n_f >= 2 else (1.7 if "rarity" in fields else 1.3)
            if cnt >= 2 and flt == "category":
                m *= 1.25
            return int(round(shop_p * m * unc_mult * rnd_mult_global)), "批量揭示同组藏品"

        # 5) 随机 N 件普通揭示 (如 随机显示1/3件藏品的品类 / 4件品质)
        if kind == "reveal_random_items":
            cnt = rp.get("count") or 3
            if "full_item" in fields:
                return int(round(shop_p * (1.8 + 0.25 * cnt) * unc_mult * rnd_mult_random)), f"随机亮出{cnt}件真身"
            if len(fields) >= 2:
                return int(round(shop_p * (1.15 + 0.18 * cnt) * unc_mult * rnd_mult_random)), f"随机揭示{cnt}件双属性"
            if "rarity" in fields:
                return int(round(shop_p * (0.95 + 0.18 * cnt) * unc_mult * rnd_mult_random)), f"随机揭示{cnt}件品质"
            if "shape" in fields:
                return int(round(shop_p * (0.65 + 0.12 * cnt) * unc_mult * rnd_mult_random)), f"随机揭示{cnt}件轮廓"
            return int(round(shop_p * (0.29 + 0.13 * cnt) * unc_mult * rnd_mult_random)), "仅显虚线品类，信息量极低"

        return int(round(shop_p * 1.2 * unc_mult)), "常规情报线索"
