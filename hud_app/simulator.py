# -*- coding: utf-8 -*-
"""
迷宫诡域：拍卖大亨 (ZenkovBidKing) 离线可玩全流程模拟器
完全基于正式服 3.4.0 解包数据表驱动：
- 12x10 不旋转盲盒装箱生成（90~118格、场次子池总价区间校验、25%/15% 主题品类加权）
- 12 名可选代理人回合技能（妮可/雅/艾莲/薇薇安/叶瞬光/南宫羽/佩洛伊斯/蕾米埃尔/挽昼/赛维里安/菲欧妮/卡芙卡）
- 第 1~4 回合：回合技能 -> 公共线索 -> 个人线索选购 -> 高阶线索竞拍 -> 抢拍窗口
- 终局盲盒竞拍：4 人博弈（每人限 5 次出价，含 3 名不同性格 AI 拍手与 25% 溢价慈善分红结算）
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from vision_ocr import ALL_IN_ONE_JSON, ParsedStatClue, RecognizedGridItem

RARITY_ORDER = {"C": 1, "B": 2, "A": 3, "S": 4, "Z": 5}


@dataclass
class PlacedTrueItem:
    slot_index: int
    row: int
    col: int
    rows_h: int
    cols_w: int
    item: Dict[str, Any]
    # 对玩家当前可见的状态
    shape_known: bool = False
    rarity_known: bool = False
    category_known: bool = False
    full_known: bool = False


@dataclass
class OfferClueCard:
    clue: Dict[str, Any]
    price: int
    purchased: bool = False
    source_tag: str = "personal"     # personal | auction | public


@dataclass
class OpponentBotState:
    bot_index: int
    name_cn: str
    avatar_name_cn: str
    style_desc: str
    aggressiveness: float            # 0.85(保守) ~ 1.14(上头富豪)
    noise_sigma: float               # 估值噪声比例
    private_est_value: int = 0
    sunk_cost: int = 0
    current_bid: int = 0
    bids_used: int = 0
    folded: bool = False


class BidKingMatchSimulator:
    def __init__(self, data_bundle: Optional[Dict[str, Any]] = None, seed: Optional[int] = None):
        if data_bundle is None:
            with open(ALL_IN_ONE_JSON, "r", encoding="utf-8") as f:
                data_bundle = json.load(f)
        self.data = data_bundle
        self.rng = random.Random(seed)
        self.stages = {s["stage_id"]: s for s in self.data["stages"]}
        self.agents = {a["avatar_id"]: a for a in self.data["agents"]}
        self.categories = {c["category_id"]: c for c in self.data["categories"]}
        self.collectibles = self.data["collectibles"]
        self.clues = self.data["clues"]

        # 按 (rarity_id, category_id) 分桶便于生成盲盒
        self.rc_buckets: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for it in self.collectibles:
            self.rc_buckets.setdefault((it["rarity_id"], it["category_id"]), []).append(it)

        # 当前对局状态
        self.stage_id: int = 2
        self.player_avatar_id: int = 1031
        self.wallet_coins: int = 5000000
        self.round_num: int = 0                    # 1..4 线索期, 5 终局竞拍, 6 开箱结算
        self.phase: str = "idle"                   # idle | clue_round | final_auction | settled
        self.chosen_pool: Dict[str, Any] = {}
        self.chosen_theme_cat_id: int = 1
        self.true_items: List[PlacedTrueItem] = []
        self.true_total_value: int = 0
        self.true_total_cells: int = 0

        # 玩家本局信息与账本
        self.player_sunk_cost: int = 0
        self.player_free_clues_left: int = 0
        self.used_agent_categories: List[int] = []
        self.personal_offers: List[OfferClueCard] = []
        self.auction_offer: Optional[OfferClueCard] = None
        self.auction_clue_rival_price: int = 0
        self.obtained_stat_clues: List[ParsedStatClue] = []
        self.event_logs: List[str] = []

        # 终局竞拍状态
        self.bots: List[OpponentBotState] = []
        self.player_bid: int = 0
        self.player_bids_used: int = 0
        self.proposed_bid: int = 0
        self.highest_bid: int = 0
        self.highest_bidder: str = ""              # "player" or bot.name_cn
        self.settlement_summary: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 开新局与真实 12x10 不旋转装箱算法
    # ------------------------------------------------------------------
    def start_new_match(self, stage_id: int = 2, avatar_id: int = 1031) -> None:
        self.stage_id = stage_id if stage_id in self.stages else 2
        self.player_avatar_id = avatar_id if avatar_id in self.agents else 1031
        st = self.stages[self.stage_id]
        ag = self.agents[self.player_avatar_id]

        # 初始体验资金按场次推荐资金自动充裕配置（若低于门槛则补足）
        rec_funds = max(500000, st["recommend_funds"] * 2)
        if self.wallet_coins < st["min_entry_funds"] + st["starting_bid"] * 2:
            self.wallet_coins = rec_funds

        self.round_num = 0
        self.phase = "clue_round"
        self.player_sunk_cost = st["entry_fee"]
        self.wallet_coins -= st["entry_fee"]
        self.player_free_clues_left = 3 if ag["skill_group_id"] == 7 else 0  # skill_group 7 (佩洛伊斯): 免费额外选购3条线索
        self.used_agent_categories = []
        self.obtained_stat_clues = []
        self.event_logs = []
        self.settlement_summary = {}

        # 1) 生成符合场次子池总价范围的 12x10 盲盒
        self._generate_valid_blind_box()

        # 2) 初始化 3 名性格各异的 AI 竞拍对手
        other_avatars = [a for a in self.data["agents"] if a["avatar_id"] != self.player_avatar_id]
        self.rng.shuffle(other_avatars)
        bot_profiles = [
            ("稳健精算师", 0.91, 0.08, "绝不溢价，接近估值即果断停手吃分红"),
            ("均衡老手", 0.99, 0.11, "围绕估值上下正常出价，偶尔争抢大货"),
            ("上头阔少", 1.12, 0.16, "看到红金大格容易上头溢价，常给全场发25%慈善分红"),
        ]
        self.bots = []
        for idx, (b_title, aggr, sigma, desc) in enumerate(bot_profiles):
            av = other_avatars[idx % len(other_avatars)]
            noisy_est = int(round(self.true_total_value * self.rng.gauss(aggr, sigma)))
            noisy_est = max(st["starting_bid"], noisy_est)
            self.bots.append(
                OpponentBotState(
                    bot_index=idx,
                    name_cn=f"{av['avatar_name_cn']}({b_title})",
                    avatar_name_cn=av["avatar_name_cn"],
                    style_desc=desc,
                    aggressiveness=aggr,
                    noise_sigma=sigma,
                    private_est_value=noisy_est,
                    sunk_cost=st["entry_fee"],
                )
            )

        self.log(
            f"🎬 开局！【{st['name_cn']}】入场费 {st['entry_fee']:,}，执场代理人：{ag['avatar_name_cn']}（技能：{ag['skill']['name_cn']}）。"
        )
        self.log(
            "📖 玩法目标：前4回合通过线索摸清左侧 12×10 盲盒真实总价；终局竞拍低买则净赚差价，若对手报价高于盲盒真值则果断停手白嫖其溢价 25% 分红！"
        )
        self.advance_to_next_round()

    def _generate_valid_blind_box(self) -> None:
        st = self.stages[self.stage_id]
        best_attempt = None
        best_dist = float("inf")

        for _ in range(80):
            bp = self.rng.choice(st["box_pools"])
            theme_cat = self.rng.randint(1, 6)
            target_cells = self.rng.randint(bp["target_min_cells"], bp["target_max_cells"])
            rar_ids = [rw["rarity_id"] for rw in bp["rarity_weights"]]
            rar_ws = [rw["weight"] for rw in bp["rarity_weights"]]
            cat_ids = [1, 2, 3, 4, 5, 6]
            cat_ws = [25 if c == theme_cat else 15 for c in cat_ids]

            grid = [[False] * 12 for _ in range(10)]
            placed: List[PlacedTrueItem] = []
            used_cells = 0
            fails = 0

            while used_cells < target_cells and fails < 90:
                rid = self.rng.choices(rar_ids, weights=rar_ws, k=1)[0]
                cid = self.rng.choices(cat_ids, weights=cat_ws, k=1)[0]
                bucket = self.rc_buckets.get((rid, cid))
                if not bucket:
                    # 如收藏纪念无 C/B 级，重抽品类
                    non_empty = [b for (r2, _), b in self.rc_buckets.items() if r2 == rid and b]
                    if not non_empty:
                        fails += 1
                        continue
                    bucket = self.rng.choice(non_empty)

                cand = self.rng.choice(bucket)
                rh, cw = cand["rows_h"], cand["cols_w"]
                if used_cells + rh * cw > 118:
                    # 尝试换小件填缝
                    smalls = [x for x in bucket if used_cells + x["cells"] <= 118]
                    if not smalls:
                        fails += 1
                        continue
                    cand = self.rng.choice(smalls)
                    rh, cw = cand["rows_h"], cand["cols_w"]

                # 随机找一个合法空位放入 (不旋转!)
                valid_pos = []
                for r in range(10 - rh + 1):
                    for c in range(12 - cw + 1):
                        ok = True
                        for dr in range(rh):
                            for dc in range(cw):
                                if grid[r + dr][c + dc]:
                                    ok = False
                                    break
                            if not ok:
                                break
                        if ok:
                            valid_pos.append((r, c))
                if not valid_pos:
                    fails += 1
                    continue

                pr, pc = self.rng.choice(valid_pos)
                for dr in range(rh):
                    for dc in range(cw):
                        grid[pr + dr][pc + dc] = True
                placed.append(
                    PlacedTrueItem(
                        slot_index=len(placed),
                        row=pr,
                        col=pc,
                        rows_h=rh,
                        cols_w=cw,
                        item=cand,
                    )
                )
                used_cells += rh * cw

            # 按 (row, col) 排序重新编号
            placed.sort(key=lambda x: (x.row, x.col))
            for idx, p in enumerate(placed):
                p.slot_index = idx
            tot_v = sum(p.item["value"] for p in placed)

            if used_cells >= 90 and bp["min_box_value"] <= tot_v <= bp["max_box_value"]:
                self.chosen_pool = bp
                self.chosen_theme_cat_id = theme_cat
                self.true_items = placed
                self.true_total_value = tot_v
                self.true_total_cells = used_cells
                return

            mid = 0.5 * (bp["min_box_value"] + bp["max_box_value"])
            dist = abs(tot_v - mid) + (0 if used_cells >= 90 else (90 - used_cells) * 50000)
            if dist < best_dist:
                best_dist = dist
                best_attempt = (bp, theme_cat, placed, tot_v, used_cells)

        assert best_attempt is not None
        self.chosen_pool, self.chosen_theme_cat_id, self.true_items, self.true_total_value, self.true_total_cells = best_attempt

    # ------------------------------------------------------------------
    # 回合推进、代理人被动触发、线索执行与转化
    # ------------------------------------------------------------------
    def log(self, msg: str) -> None:
        self.event_logs.append(msg)

    def advance_to_next_round(self) -> None:
        if self.round_num >= 4:
            self.start_final_auction()
            return

        self.round_num += 1
        self.phase = "clue_round"
        self.log(f"── 第 {self.round_num} / 4 回合开始 ──")

        # 1) 触发代理人回合开始技能
        self._trigger_agent_round_skill(self.round_num)

        # 2) 每回合自动揭示 1 条免费公共线索（全场共享）
        pub_clue = self._sample_clues(count=1, min_star=2, max_star=4)[0]
        pub_msg = self._apply_clue_effect(pub_clue, source="公共线索")
        self.log(f"📢 【公共线索】{pub_clue['name_cn']}：{pub_msg}")

        # 3) 刷新个人选购线索卡（skill_group 9 挽昼只刷 4★+；skill_group 11 菲欧妮第1回合可额外买1条）
        ag_sgid = self.agents[self.player_avatar_id]["skill_group_id"]
        min_st = 4 if ag_sgid == 9 else 1
        offer_cnt = 4 if (ag_sgid == 11 and self.round_num == 1) else 3
        stage_key = f"stage_{self.stage_id}"
        sampled = self._sample_clues(count=offer_cnt, min_star=min_st, max_star=6)
        self.personal_offers = [
            OfferClueCard(clue=c, price=c["prices_by_stage"][stage_key], source_tag="personal")
            for c in sampled
        ]

        # 4) 刷新 1 张本回合高阶竞拍线索卡 (4★~6★)，模拟 AI 竞争底价
        auc_clue = self._sample_clues(count=1, min_star=4, max_star=6)[0]
        base_p = auc_clue["prices_by_stage"][stage_key]
        inc_p = auc_clue["auction_increment_by_stage"][stage_key]
        rival_steps = self.rng.randint(0, 3)
        self.auction_clue_rival_price = base_p + rival_steps * inc_p
        self.auction_offer = OfferClueCard(
            clue=auc_clue,
            price=self.auction_clue_rival_price + inc_p,
            source_tag="auction",
        )

    def _sample_clues(self, count: int, min_star: int = 1, max_star: int = 6) -> List[Dict[str, Any]]:
        stage_key = f"stage_{self.stage_id}"
        pool = [
            c
            for c in self.clues
            if min_star <= c["star"] <= max_star and c["stage_weights"][stage_key]["weight"] > 0
        ]
        if not pool:
            pool = [c for c in self.clues if min_star <= c["star"] <= max_star]
        weights = [max(1, c["stage_weights"][stage_key]["weight"]) for c in pool]
        chosen: List[Dict[str, Any]] = []
        used_ids: Set[int] = set()
        for _ in range(count * 4):
            if len(chosen) >= count:
                break
            pick = self.rng.choices(pool, weights=weights, k=1)[0]
            if pick["clue_id"] not in used_ids:
                used_ids.add(pick["clue_id"])
                chosen.append(pick)
        while len(chosen) < count:
            chosen.append(self.rng.choice(pool))
        return chosen

    def _trigger_agent_round_skill(self, r: int) -> None:
        ag = self.agents[self.player_avatar_id]
        ag_name = ag["avatar_name_cn"]
        sgid = ag["skill_group_id"]
        if sgid == 1:  # 轮廓透视 (妮可)
            if r in (1, 2):
                avail = [c for c in range(1, 7) if c not in self.used_agent_categories]
                cid = self.rng.choice(avail)
                self.used_agent_categories.append(cid)
                cnt = 0
                for p in self.true_items:
                    if p.item["category_id"] == cid:
                        p.rarity_known = True
                        p.category_known = True
                        cnt += 1
                self.log(f"✨ {ag_name}技能【轮廓透视】：揭示【{self.categories[cid]['name_cn']}】全部 {cnt} 件藏品的品质与品类！")
            elif r == 4:
                cnt = 0
                for p in self.true_items:
                    if p.rarity_known and not p.shape_known:
                        p.shape_known = True
                        cnt += 1
                self.log(f"✨ {ag_name}技能【轮廓透视】：第4回合将所有已知品质藏品的轮廓全部转为实线（共 {cnt} 件）！")
        elif sgid == 10 and r == 1:  # Z级检测 (卡芙卡)
            z_cnt = sum(1 for p in self.true_items if p.item["rarity_code"] == "Z")
            self._add_stat_clue(8206, "红色清点", "count_items", "rarity", z_cnt, rarity_code="Z", raw_text=f"所有Z级藏品的总数量为{z_cnt}件。")
            self.log(f"✨ {ag_name}技能【Z级检测】：获知本场 Z 级红货总数量 = {z_cnt} 件！")
        elif sgid == 5 and r in (1, 2, 3):  # 品类揭示 (叶瞬光)
            avail = [c for c in range(1, 7) if c not in self.used_agent_categories]
            cid = self.rng.choice(avail)
            self.used_agent_categories.append(cid)
            cnt = 0
            for p in self.true_items:
                if p.item["category_id"] == cid:
                    p.shape_known = True
                    p.rarity_known = True
                    p.category_known = True
                    cnt += 1
            self.log(f"✨ {ag_name}技能【品类揭示】：显示【{self.categories[cid]['name_cn']}】全部 {cnt} 件藏品的轮廓与品质！")
        elif sgid == 3:  # 收藏揭示 (艾莲)
            c5 = [p for p in self.true_items if p.item["category_id"] == 5]
            if r == 1:
                self.log(f"✨ {ag_name}技能【收藏揭示】：获知【收藏纪念】类藏品总数量 = {len(c5)} 件！")
            elif r == 2:
                for p in c5:
                    p.shape_known = True
                self.log(f"✨ {ag_name}技能：显示全部 {len(c5)} 件【收藏纪念】轮廓！")
            elif r == 3:
                for p in c5:
                    p.rarity_known = True
                    p.category_known = True
                self.log(f"✨ {ag_name}技能：显示全部【收藏纪念】品质与品类！")
            elif r == 4 and c5:
                k = max(1, len(c5) // 3)
                for p in self.rng.sample(c5, k):
                    p.shape_known = p.rarity_known = p.category_known = p.full_known = True
                self.log(f"✨ {ag_name}技能：直接亮出 {k} 件【收藏纪念】藏品真身！")
        elif sgid == 12 and r == 1:  # 贵重检测 (南宫羽)
            cnt = 0
            for p in self.true_items:
                if p.item["category_id"] in (3, 5):
                    p.shape_known = True
                    cnt += 1
            self.log(f"✨ {ag_name}技能【贵重检测】：显示珠宝饰品与收藏纪念共 {cnt} 件藏品的轮廓！")
        elif sgid == 2 and r in (1, 2, 3):  # 逐级揭示 (雅)
            target_r = {1: "C", 2: "B", 3: "A"}[r]
            cnt = 0
            for p in self.true_items:
                if p.item["rarity_code"] == target_r:
                    p.shape_known = True
                    p.rarity_known = True
                    cnt += 1
            self.log(f"✨ {ag_name}技能【逐级揭示】：显示全部 {target_r} 级藏品的轮廓与品质（{cnt} 件）！")
        elif sgid == 8 and r == 4:  # 品质全显 (蕾米埃尔)
            for p in self.true_items:
                p.rarity_known = True
            self.log(f"✨ {ag_name}技能【品质全显】：第4回合显示箱内全部藏品的品质颜色！")

    def buy_personal_clue(self, idx: int) -> Tuple[bool, str]:
        if self.phase != "clue_round" or not (0 <= idx < len(self.personal_offers)):
            return False, "当前不在个人线索选购阶段。"
        card = self.personal_offers[idx]
        if card.purchased:
            return False, "该线索已购买。"

        cost = 0 if self.player_free_clues_left > 0 else card.price
        if self.wallet_coins < cost:
            return False, "竞拍硬币不足。"

        if self.player_free_clues_left > 0:
            self.player_free_clues_left -= 1
            cost_tag = f"免费券抵扣（剩余 {self.player_free_clues_left} 次）"
        else:
            self.wallet_coins -= cost
            self.player_sunk_cost += cost
            cost_tag = f"花费 {cost:,}"

        card.purchased = True
        eff = self._apply_clue_effect(card.clue, source="个人选购")
        msg = f"🔍 购入个人线索【{card.clue['name_cn']}】（{cost_tag}）→ {eff}"
        self.log(msg)

        # skill_group 4 (薇薇安·反舌鸟) 第2/3回合窃取额外线索
        ag = self.agents[self.player_avatar_id]
        if ag["skill_group_id"] == 4 and self.round_num in (2, 3):
            already_bought = sum(1 for c in self.personal_offers if c.purchased)
            if already_bought == 1:
                stolen = self._sample_clues(1, 3, 6)[0]
                seff = self._apply_clue_effect(stolen, source="线索窃取")
                self.log(f"🕵️ {ag['avatar_name_cn']}技能【线索窃取】：白嫖对手一条私密线索【{stolen['name_cn']}】→ {seff}")

        return True, msg

    def win_auction_clue(self) -> Tuple[bool, str]:
        if self.phase != "clue_round" or self.auction_offer is None:
            return False, "当前无竞拍线索。"
        if self.auction_offer.purchased:
            return False, "本回合高阶竞拍线索已拍得。"
        cost = self.auction_offer.price
        if self.wallet_coins < cost:
            return False, "竞拍硬币不足。"

        self.wallet_coins -= cost
        self.player_sunk_cost += cost
        self.auction_offer.purchased = True
        eff = self._apply_clue_effect(self.auction_offer.clue, source="高阶竞拍")
        msg = f"🔨 拍下高阶私密线索【{self.auction_offer.clue['name_cn']}】（出价 {cost:,} 击败对手）→ {eff}"
        self.log(msg)

        # skill_group 6 (赛维里安·治安局): 每次拍得线索额外显示 2 件完整信息
        ag = self.agents[self.player_avatar_id]
        if ag["skill_group_id"] == 6:
            unrev = [p for p in self.true_items if not p.full_known]
            picks = self.rng.sample(unrev, min(2, len(unrev)))
            for p in picks:
                p.shape_known = p.rarity_known = p.category_known = p.full_known = True
            if picks:
                names = "、".join(f"{p.item['name_cn']}({p.item['value']:,})" for p in picks)
                self.log(f"✨ {ag['avatar_name_cn']}技能【额外揭示】：额外亮出 2 件藏品真身：{names}！")

        return True, msg

    def trigger_flash_bid(self) -> Tuple[bool, str]:
        """第 2~4 回合发起抢拍：支付抢拍费 + 起拍价直接提前拿下盲盒（若无上头 AI 硬抢）"""
        if self.phase != "clue_round" or self.round_num not in (2, 3, 4):
            return False, "仅第 2～4 回合可发起抢拍。"
        st = self.stages[self.stage_id]
        fee = st["flash_bid_fees_by_round"][f"round_{self.round_num}"]
        deal_price = st["starting_bid"]
        if self.wallet_coins < fee + deal_price:
            return False, "硬币不足以支付抢拍费与底价。"

        self.wallet_coins -= fee
        self.player_sunk_cost += fee
        # skill_group 11 (菲欧妮·坎卜斯黑枝): 抢拍额外送 2 条线索
        if self.agents[self.player_avatar_id]["skill_group_id"] == 11:
            for extra in self._sample_clues(2, 3, 6):
                self._apply_clue_effect(extra, source="抢拍奖励")

        # 检查是否有估值极高的 AI 跟抢；若无则玩家直接以起拍价锁定成交，否则直接进入终局竞拍但起拍价抬高
        rivals_flashing = [b for b in self.bots if b.private_est_value > deal_price * 2.1 and self.rng.random() < 0.25]
        if not rivals_flashing:
            self.log(f"⚡ 抢拍成功！支付抢拍费 {fee:,}，无对手跟抢，以底价 {deal_price:,} 提前直接锁箱成交！")
            self.highest_bid = deal_price
            self.highest_bidder = "player"
            self._settle_match()
            return True, "抢拍直接成交！"
        else:
            rb = rivals_flashing[0]
            rb.sunk_cost += fee
            self.log(f"⚡ 支付抢拍费 {fee:,} 发起抢拍，但 {rb.name_cn} 同步按下抢拍！提前进入终局竞拍对决！")
            self.start_final_auction()
            return True, "触发多人抢拍，提前进入终局竞拍！"

    # ------------------------------------------------------------------
    # 线索效果真实结算引擎 (支持网格揭示线索与全部 39 条统计线索)
    # ------------------------------------------------------------------
    def _add_stat_clue(
        self,
        clue_id: int,
        name_cn: str,
        metric: str,
        filter_type: str,
        val: Any,
        rarity_code: Optional[str] = None,
        category_id: Optional[int] = None,
        exact_cells: Optional[int] = None,
        is_single: bool = False,
        raw_text: str = "",
    ) -> None:
        for ex in self.obtained_stat_clues:
            if ex.clue_id == clue_id and ex.target_value == val:
                return
        self.obtained_stat_clues.append(
            ParsedStatClue(
                clue_id=clue_id,
                name_cn=name_cn,
                metric=metric,
                filter_type=filter_type,
                target_value=val,
                rarity_code=rarity_code,
                category_id=category_id,
                exact_cells=exact_cells,
                is_single_sample=is_single,
                raw_text=raw_text,
            )
        )

    def _apply_reveal_fields(self, targets: List[PlacedTrueItem], fields: List[str]) -> None:
        for p in targets:
            if "full_item" in fields:
                p.shape_known = p.rarity_known = p.category_known = p.full_known = True
            else:
                if "shape" in fields:
                    p.shape_known = True
                if "rarity" in fields:
                    p.rarity_known = True
                if "category" in fields:
                    p.category_known = True

    def _apply_clue_effect(self, clue: Dict[str, Any], source: str = "") -> str:
        rp = clue.get("rule_parsed") or {}
        kind = rp.get("kind", "")
        fields = rp.get("reveal_fields", [])

        if kind == "reveal_all":
            self._apply_reveal_fields(self.true_items, fields)
            return clue["desc_template_cn"]

        if kind in ("reveal_random_items", "reveal_filtered_items", "reveal_extremum_item"):
            cands = list(self.true_items)
            flt = rp.get("filter") or rp.get("target")
            if flt == "rarity" and rp.get("rarity_code"):
                cands = [p for p in cands if p.item["rarity_code"] == rp["rarity_code"]]
            elif flt == "min_rarity" and rp.get("min_rarity_id"):
                cands = [p for p in cands if p.item["rarity_id"] >= rp["min_rarity_id"]]
            elif flt == "category" and rp.get("category_id"):
                cands = [p for p in cands if p.item["category_id"] == rp["category_id"]]
            elif flt == "shape_group" and rp.get("shape_ids"):
                sids = set(rp["shape_ids"])
                cands = [p for p in cands if p.item["shape_id"] in sids]
            elif flt == "highest_rarity_item" and cands:
                mx_r = max(p.item["rarity_id"] for p in cands)
                cands = [p for p in cands if p.item["rarity_id"] == mx_r]
            elif flt == "largest_cells_item" and cands:
                mx_c = max(p.item["cells"] for p in cands)
                cands = [p for p in cands if p.item["cells"] == mx_c]
            elif flt == "highest_value_item" and cands:
                mx_v = max(p.item["value"] for p in cands)
                cands = [p for p in cands if p.item["value"] == mx_v]

            cnt = rp.get("count")
            if cnt is not None and cnt > 0 and len(cands) > cnt:
                # 优先挑尚未完全揭晓该维度的槽位
                unrev = [p for p in cands if not p.full_known]
                pool = unrev if len(unrev) >= cnt else cands
                picks = self.rng.sample(pool, cnt)
            else:
                picks = cands

            self._apply_reveal_fields(picks, fields)
            if not picks:
                return f"箱内没有符合该条件的藏品（0件）！"
            if "full_item" in fields:
                shown = "、".join(f"{p.item['name_cn']}({p.item['value']:,})" for p in picks[:3])
                return f"揭示 {len(picks)} 件真身：{shown}"
            return f"已在盲盒网格上揭示 {len(picks)} 件藏品的{'/'.join(fields)}信息。"

        if kind.startswith("stat_"):
            metric = rp["metric"]
            flt = rp["filter"]
            sub = list(self.true_items)
            if flt == "rarity" and rp.get("rarity_code"):
                sub = [p for p in sub if p.item["rarity_code"] == rp["rarity_code"]]
            elif flt == "category" and rp.get("category_id"):
                sub = [p for p in sub if p.item["category_id"] == rp["category_id"]]
            elif flt == "exact_cells" and rp.get("cells"):
                sub = [p for p in sub if p.item["cells"] == rp["cells"]]
            elif flt == "highest_rarity_item" and sub:
                mx_r = max(p.item["rarity_id"] for p in sub)
                sub = [self.rng.choice([p for p in sub if p.item["rarity_id"] == mx_r])]
            elif flt == "largest_cells_item" and sub:
                mx_c = max(p.item["cells"] for p in sub)
                sub = [self.rng.choice([p for p in sub if p.item["cells"] == mx_c])]

            if metric == "max_rarity":
                mx_r = max(p.item["rarity_id"] for p in self.true_items)
                val: Any = {1: "C", 2: "B", 3: "A", 4: "S", 5: "Z"}[mx_r]
            elif metric == "mean_cell_value":
                val = int(round(self.true_total_value / max(1, self.true_total_cells)))
            elif metric == "sum_cells":
                val = sum(p.item["cells"] for p in sub)
            elif metric == "count_items":
                val = len(sub)
            elif metric == "sum_value":
                val = sum(p.item["value"] for p in sub)
            elif metric == "mean_item_value":
                val = int(round(sum(p.item["value"] for p in sub) / len(sub))) if sub else 0
            else:
                val = 0

            val_fmt = f"{val:,}" if isinstance(val, int) else str(val)
            txt = clue["desc_template_cn"].replace("{0}", val_fmt)
            self._add_stat_clue(
                clue_id=clue["clue_id"],
                name_cn=clue["name_cn"],
                metric=metric,
                filter_type=flt,
                val=val,
                rarity_code=rp.get("rarity_code"),
                category_id=rp.get("category_id"),
                exact_cells=rp.get("cells"),
                is_single=(kind == "stat_single_sample"),
                raw_text=txt,
            )
            return txt

        return clue["desc_template_cn"]

    # ------------------------------------------------------------------
    # 终局 4 人竞拍与开箱结算（验证 25% 溢价分红）
    # ------------------------------------------------------------------
    def start_final_auction(self) -> None:
        st = self.stages[self.stage_id]
        self.round_num = 5
        self.phase = "final_auction"
        self.player_bid = 0
        self.player_bids_used = 0
        self.highest_bid = 0
        self.highest_bidder = ""
        for b in self.bots:
            b.current_bid = 0
            b.bids_used = 0
            b.folded = False

        # AI 先进行首轮试探报价，形成真实的竞拍场面
        self._run_ai_bidding_wave()
        min_inc = st["min_bid_increment"]
        self.proposed_bid = max(st["starting_bid"], self.highest_bid + min_inc)
        self.log(
            f"🔔 进入【终局盲盒竞拍】！每人最多 5 次报价机会。当前最高价：{self.highest_bid:,}（{self.highest_bidder or '无人出价'}）。"
        )

    def adjust_proposed_bid(self, delta: int) -> int:
        st = self.stages[self.stage_id]
        floor = max(st["starting_bid"], self.highest_bid + st["min_bid_increment"]) if self.highest_bid > 0 else st["starting_bid"]
        self.proposed_bid = max(floor, min(self.wallet_coins, self.proposed_bid + delta))
        return self.proposed_bid

    def submit_player_bid(self) -> Tuple[bool, str]:
        if self.phase != "final_auction":
            return False, "当前不在终局竞拍阶段。"
        st = self.stages[self.stage_id]
        if self.player_bids_used >= st["max_final_auction_bids"]:
            return False, "已用完 5 次报价机会。"
        floor = max(st["starting_bid"], self.highest_bid + st["min_bid_increment"]) if self.highest_bid > 0 else st["starting_bid"]
        bid_val = max(floor, self.proposed_bid)
        if bid_val > self.wallet_coins:
            return False, "报价超过当前持有竞拍硬币。"

        self.player_bid = bid_val
        self.player_bids_used += 1
        self.highest_bid = bid_val
        self.highest_bidder = "我方"
        self.log(f"🙋 我方第 {self.player_bids_used}/5 次出价：{bid_val:,}！")

        # AI 响应出价
        ai_raised = self._run_ai_bidding_wave()
        if not ai_raised:
            self.log(f"🏆 其余 3 名拍手全部放弃跟价！我方以 {self.highest_bid:,} 拍下盲盒！")
            self._settle_match()
            return True, "竞拍获胜，进入开箱结算！"

        self.proposed_bid = self.highest_bid + st["min_bid_increment"]
        if self.player_bids_used >= st["max_final_auction_bids"]:
            self.log("⚠️ 我方 5 次报价次数已耗尽，按当前最高价进入开箱结算！")
            self._settle_match()
        return True, f"对手跟价至 {self.highest_bid:,}（{self.highest_bidder}）！"

    def pass_and_settle(self) -> Tuple[bool, str]:
        """玩家主动放弃继续加价，让当前最高出价者成交（或无人出价流拍/底价成交）"""
        if self.phase != "final_auction":
            return False, "当前不在终局竞拍阶段。"
        if self.highest_bid == 0:
            # 若全场0出价，AI 保底起拍
            self._run_ai_bidding_wave(force_at_least_one=True)
        else:
            # 让剩余未出局 AI 彼此竞争到其各自心理上限
            for _ in range(4):
                if not self._run_ai_bidding_wave():
                    break
        self.log(f"🛑 我方选择停手观望！最终由【{self.highest_bidder}】以 {self.highest_bid:,} 成交开箱！")
        self._settle_match()
        return True, "已停手结算！"

    def _run_ai_bidding_wave(self, force_at_least_one: bool = False) -> bool:
        st = self.stages[self.stage_id]
        min_inc = st["min_bid_increment"]
        raised = False
        order = list(self.bots)
        self.rng.shuffle(order)

        for b in order:
            if b.folded or b.bids_used >= st["max_final_auction_bids"]:
                continue
            if self.highest_bidder == b.name_cn:
                continue
            next_p = max(st["starting_bid"], self.highest_bid + min_inc) if self.highest_bid > 0 else st["starting_bid"]
            if next_p <= b.private_est_value or (force_at_least_one and self.highest_bid == 0):
                # 有时阔少会直接跳加一档大额按钮
                big_btn = st["bid_adjust_buttons"][-1]
                if b.aggressiveness > 1.05 and next_p + big_btn <= b.private_est_value and self.rng.random() < 0.35:
                    next_p += big_btn - min_inc
                b.current_bid = next_p
                b.bids_used += 1
                self.highest_bid = next_p
                self.highest_bidder = b.name_cn
                raised = True
                self.log(f"🤖 {b.name_cn} 出价：{next_p:,}")
                break
            else:
                b.folded = True
        return raised

    def _settle_match(self) -> None:
        self.round_num = 6
        self.phase = "settled"
        deal = self.highest_bid
        true_v = self.true_total_value
        overpay = max(0, deal - true_v)
        dividend_each = int(round(overpay * 0.25))

        won_by_player = (self.highest_bidder in ("player", "我方"))
        if won_by_player:
            self.wallet_coins += (true_v - deal)
            auction_delta = true_v - deal
            net_total = auction_delta - self.player_sunk_cost
            dividend_got = 0
        else:
            self.wallet_coins += dividend_each
            dividend_got = dividend_each
            auction_delta = dividend_each
            net_total = dividend_each - self.player_sunk_cost

        carry_items = [p.item for p in self.true_items if p.item["can_carry_out"]]
        carry_items.sort(key=lambda x: -x["value"])

        self.settlement_summary = {
            "winner": "我方" if won_by_player else self.highest_bidder,
            "won_by_player": won_by_player,
            "deal_price": deal,
            "true_value": true_v,
            "overpay": overpay,
            "dividend_each_loser": dividend_each,
            "player_dividend": dividend_got,
            "player_sunk_cost": self.player_sunk_cost,
            "player_auction_delta": auction_delta,
            "player_net_profit": net_total,
            "theme_category_name": self.categories[self.chosen_theme_cat_id]["name_cn"],
            "pool_range": (self.chosen_pool["min_box_value"], self.chosen_pool["max_box_value"]),
            "carry_out_count": len(carry_items),
            "top_carry_out": carry_items[:5],
        }
        if won_by_player:
            self.log(
                f"📦 【开箱结果】盲盒真值 {true_v:,}｜成交价 {deal:,}｜本局投入 {self.player_sunk_cost:,} → 综合净收益 {net_total:+,}！（可带入迷宫诡域物资 {len(carry_items)} 件）"
            )
        else:
            self.log(
                f"📦 【开箱结果】盲盒真值 {true_v:,}｜{self.highest_bidder} 成交价 {deal:,}（溢价 {overpay:,}）→ 我方分得 25% 溢价分红 +{dividend_got:,}，扣本局线索费后净收益 {net_total:+,}！"
            )

    # ------------------------------------------------------------------
    # 导出当前玩家视角下的可见槽位列表（直接喂给 BidKingBayesianSolver 实时估值！）
    # ------------------------------------------------------------------
    def export_visible_grid_items(self) -> Tuple[List[RecognizedGridItem], bool]:
        """将模拟局当前已揭示的信息转换为与 OCR 识别完全一致的 RecognizedGridItem 列表"""
        out: List[RecognizedGridItem] = []
        reveal_all_now = (self.phase == "settled")
        for p in self.true_items:
            if not (reveal_all_now or p.shape_known or p.rarity_known or p.category_known or p.full_known):
                continue
            sk = True if (reveal_all_now or p.shape_known or p.full_known) else False
            rh = p.rows_h if sk else 1
            cw = p.cols_w if sk else 1
            sid = p.item["shape_id"] if sk else None
            rc = p.item["rarity_code"] if (reveal_all_now or p.rarity_known or p.full_known) else None
            cid = p.item["category_id"] if (reveal_all_now or p.category_known or p.full_known) else None
            cname = p.item["category_name"] if cid is not None else None
            rev_id = p.item["item_id"] if (reveal_all_now or p.full_known) else None
            rev_name = p.item["name_cn"] if rev_id is not None else None
            rev_val = p.item["value"] if rev_id is not None else None
            out.append(
                RecognizedGridItem(
                    slot_index=len(out),
                    row=p.row,
                    col=p.col,
                    rows_h=rh,
                    cols_w=cw,
                    shape_known=sk,
                    shape_id=sid,
                    rarity_code=rc,
                    category_id=cid,
                    category_name=cname,
                    revealed_item_id=rev_id,
                    revealed_item_name=rev_name,
                    revealed_item_value=rev_val,
                    confidence=1.0,
                )
            )
        all_shapes_known = all((reveal_all_now or p.shape_known or p.full_known) for p in self.true_items) if self.true_items else False
        return out, all_shapes_known
