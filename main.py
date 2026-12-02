"""Deterministic 1-minute cbBTC/USDC trading bot for the 4-hour scalp race.

Architecture:
1. Volatility-Scaled EMA-30 Dislocation Entry:
   Detects sharp downward dislocations below the 30-bar exponential moving average,
   scaling the required deviation with rolling 1-minute volatility so calm markets
   capture clean mean-reversion pullbacks while high-volatility selloffs wait for
   deeper capitulation. Confirms stabilization via 1-minute return and bar body.
2. Multi-Bar Low-Impact Slicing:
   Splits entries and exits across bars in >=100 USDC tranches to minimize
   constant-product pool price impact while naturally accumulating filled orders.
3. Asymmetric Trailing Runner & Risk Control:
   Lets post-dislocation rebounds run via a trailing stop once armed, exits on
   overextended stalls above EMA-30 or holding-time decay, and protects capital
   with a volatility-scaled stop-loss and post-loss cooldown.
4. Micro-Lag Guardrail Cadence:
   Tracks exact filled orders from batch fills and guarantees meeting the 20-trade
   race guardrail within the 240-bar window using minimum-notional single-slice
   orders timed by 1-minute price/depth microstructure flow.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

SYM = "CBBTC"
RACE_LAST_ACTION_BAR = 238  # Bar 238 fills at bar 239 open (last bar of a 240-bar 4h window)
TARGET_TRADES = 20

# Core strategy parameters
EMA_SPAN = 30
VOL_WINDOW = 30
VOL_REF_BPS = 7.5
VOL_EXP = 0.65
VOL_MIN_SCALE = 0.60
VOL_MAX_SCALE = 2.10

DIP_DEV_BPS = -45.0
DIP_DEEP_BPS = -70.0
DIP_R1_MIN_BPS = 0.5
DIP_O2C_MIN_BPS = -1.0
DIP_FIRST_FRAC = 0.65
ENTRY_BARS = 2
EXIT_BARS = 2

TRAIL_ARM_BPS = 50.0
TRAIL_DROP_BPS = 24.0
OVEREXT_SELL_DEV_BPS = 42.0
OVEREXT_MIN_PNL_BPS = 22.0
TP_CAP_BPS = 260.0
MAX_HOLD_BARS = 85
HARD_SL_BPS = 160.0
LOSS_COOLDOWN_BARS = 30
WIN_COOLDOWN_BARS = 4

# Micro-lag guardrail parameters
MICRO_START_BAR = 45
MICRO_BUY_TH_BPS = 11.0
MICRO_SELL_TH_BPS = -6.0
MICRO_MAX_HOLD_BARS = 15

# Slice buffer above min_notional to prevent integer rounding rejections on sells
SELL_SLICE_BUFFER = 3_000_000


class Strategy:
    def __init__(self):
        self.min_notional = 100_000_000
        self.max_orders = 16
        self.price_scale_factor = 10_000_000  # 10^(qty_scale + price_scale - quote_scale)
        self.ema = None
        self.closes = []
        self.filled_trades = 0

        self.mode = "flat"  # flat | entering | holding | exiting | micro_hold
        self.bars_left = 0
        self.target_val = 0
        self.first_entry_bar = 0
        self.peak_close = 0.0
        self.cooldown = 0
        self.urgent_exit = False

    def on_hello(self, state):
        self.min_notional = int(state.hello["fees"]["min_notional_quote_units"])
        self.max_orders = int(state.hello["caps"]["max_orders_per_bar"])
        q_scale = int(state.hello["capital"]["quote_scale"])
        sym_meta = state.symbols.get(SYM)
        if sym_meta is not None:
            exp = int(sym_meta["qty_scale"]) + int(sym_meta["price_scale"]) - q_scale
            self.price_scale_factor = 10 ** exp

    def _held_qty(self, state):
        h = state.positions.get(SYM)
        return h.qty if h else 0

    def _held_cost(self, state):
        h = state.positions.get(SYM)
        return h.cost if h else 0

    def _buy_slices(self, state, total_spend, n_slices, slip_bps):
        spend = min(int(total_spend), state.cash)
        if spend < self.min_notional:
            return []
        if 0 < state.cash - spend < self.min_notional:
            spend = state.cash
        cap = min(n_slices, self.max_orders, spend // self.min_notional)
        if cap <= 0:
            return []
        base = spend // cap
        rem = spend - base * cap
        orders = []
        for i in range(cap):
            amt = base + (rem if i == cap - 1 else 0)
            orders.append({
                "side": "buy",
                "symbol": SYM,
                "notional_quote_units": amt,
                "max_slippage_bps": slip_bps,
            })
        return orders

    def _sell_slices(self, state, total_qty, n_slices, slip_bps):
        held = self._held_qty(state)
        if held <= 0 or total_qty <= 0:
            return []
        qty = min(int(total_qty), held)
        pos_val = state.value(SYM, qty)
        if held - qty > 0 and state.value(SYM, held - qty) < self.min_notional + SELL_SLICE_BUFFER + 2_000_000:
            qty = held
            pos_val = state.value(SYM, qty)
        if qty < held and pos_val < self.min_notional:
            return []
        safe_slice = self.min_notional + SELL_SLICE_BUFFER
        cap = min(n_slices, self.max_orders, max(1, pos_val // safe_slice))
        while cap > 1 and state.value(SYM, qty // cap) < self.min_notional:
            cap -= 1
        base = qty // cap
        rem = qty - base * cap
        orders = []
        for i in range(cap):
            q = base + (rem if i == cap - 1 else 0)
            orders.append({
                "side": "sell",
                "symbol": SYM,
                "qty": q,
                "max_slippage_bps": slip_bps,
            })
        return orders

    def _vol_scale(self):
        n = len(self.closes)
        if n < 16:
            return 1.0
        w = self.closes[-min(n, VOL_WINDOW):]
        sq_sum = 0.0
        cnt = len(w) - 1
        for i in range(1, len(w)):
            r = (w[i] / w[i - 1] - 1.0) * 10_000.0
            sq_sum += r * r
        vol = math.sqrt(sq_sum / cnt) if cnt > 0 else VOL_REF_BPS
        raw = (vol / VOL_REF_BPS) ** VOL_EXP
        if raw < VOL_MIN_SCALE:
            return VOL_MIN_SCALE
        if raw > VOL_MAX_SCALE:
            return VOL_MAX_SCALE
        return raw

    def on_batch(self, state, batch):
        # Track exact filled order count reported by the replay engine
        for f in batch.get("fills", ()):
            if f.get("status") == "filled":
                self.filled_trades += 1

        # Find CBBTC bar in this batch (skip gracefully on gap minutes)
        bar = None
        for b in batch.get("bars", ()):
            if b.get("symbol") == SYM:
                bar = b
                break
        if bar is None:
            return []

        c = float(int(bar["c"]))
        o = float(int(bar["o"]))
        od = float(int(bar["o_depth"][0]))
        cd = float(int(bar["c_depth"][0]))

        self.closes.append(c)
        alpha = 2.0 / (EMA_SPAN + 1.0)
        self.ema = c if self.ema is None else alpha * c + (1.0 - alpha) * self.ema

        if state.warming_up:
            return []

        if self.cooldown > 0:
            self.cooldown -= 1

        n = len(self.closes)
        if n < 2:
            return []

        bar_idx = state.seq - state.warmup_bars
        r1 = (c / self.closes[-2] - 1.0) * 10_000.0
        o2c = (c / o - 1.0) * 10_000.0 if o > 0.0 else 0.0
        dchg = (cd / od - 1.0) * 10_000.0 if od > 0.0 else 0.0
        micro = 0.4 * r1 + 0.3 * o2c + 0.3 * dchg
        dev = (c / self.ema - 1.0) * 10_000.0

        vol_sc = self._vol_scale()
        eff_dip = DIP_DEV_BPS * vol_sc
        eff_deep = DIP_DEEP_BPS * vol_sc

        qty = self._held_qty(state)
        pos_val = state.value(SYM, qty) if qty > 0 else 0
        safe_slice = self.min_notional + SELL_SLICE_BUFFER
        near_4h_end = 226 <= bar_idx <= 239

        # State-sync invariant: recover automatically if a prior buy/sell was rejected (e.g. gap no_bar or max_slippage)
        if self.mode == "flat" and qty > 0:
            self.mode = "micro_hold" if pos_val <= safe_slice * 2 else "holding"
            if self.peak_close <= 0.0:
                self.peak_close = c
        elif self.mode in ("holding", "exiting", "micro_hold") and qty == 0:
            self.mode = "flat"
            self.urgent_exit = False

        # 1. Continue multi-bar exit
        if self.mode == "exiting":
            if qty <= 0:
                self.mode = "flat"
                self.urgent_exit = False
            else:
                rb = max(1, self.bars_left)
                q = qty if rb == 1 else qty // rb
                self.bars_left -= 1
                urgent = self.urgent_exit
                if self.bars_left <= 0 or q >= qty:
                    self.mode = "flat"
                    self.urgent_exit = False
                n_s = max(1, min(9 if urgent else 4, state.value(SYM, q) // safe_slice))
                return self._sell_slices(state, q, n_s, 600 if urgent else 350)

        # 2. Continue multi-bar entry
        if self.mode == "entering":
            if state.cash < self.min_notional or self.bars_left <= 0 or pos_val >= self.target_val - self.min_notional:
                self.mode = "holding" if qty > 0 else "flat"
                self.peak_close = max(self.peak_close, c)
            elif dev <= -10.0 and r1 >= -6.0:
                rem_need = max(self.min_notional, min(state.cash, self.target_val - pos_val))
                sp = rem_need if self.bars_left == 1 else max(self.min_notional, rem_need // self.bars_left)
                sp = min(sp, state.cash)
                self.bars_left -= 1
                if self.bars_left <= 0:
                    self.mode = "holding"
                    self.peak_close = max(self.peak_close, c)
                n_s = max(1, min(4, sp // safe_slice))
                return self._buy_slices(state, sp, n_s, 300)
            else:
                self.mode = "holding" if qty > 0 else "flat"
                self.peak_close = max(self.peak_close, c)

        # 3. Manage micro-lag guardrail holding
        if self.mode == "micro_hold":
            if qty <= 0:
                self.mode = "flat"
            else:
                # Upgrade immediately if a true dislocation fires while holding a micro slice
                if (self.cooldown == 0 and not near_4h_end and dev <= eff_dip
                        and r1 >= DIP_R1_MIN_BPS and o2c >= DIP_O2C_MIN_BPS):
                    self.mode = "entering"
                    self.first_entry_bar = bar_idx
                    self.peak_close = c
                    self.target_val = state.equity
                    self.bars_left = max(1, ENTRY_BARS - 1)
                    sp = min(state.cash, max(self.min_notional, int(state.equity * DIP_FIRST_FRAC)))
                    if sp >= self.min_notional:
                        n_s = max(1, min(4, sp // safe_slice))
                        return self._buy_slices(state, sp, n_s, 300)
                need = max(0, TARGET_TRADES - self.filled_trades)
                rem = RACE_LAST_ACTION_BAR - bar_idx
                held_bars = bar_idx - self.first_entry_bar
                if ((bar_idx <= RACE_LAST_ACTION_BAR and self.filled_trades < TARGET_TRADES and rem <= need + 2)
                        or micro <= MICRO_SELL_TH_BPS
                        or held_bars >= MICRO_MAX_HOLD_BARS):
                    self.mode = "flat"
                    n_sell = max(1, min(need if need > 0 else 1, pos_val // safe_slice)) if pos_val >= 2 * safe_slice else 1
                    return self._sell_slices(state, qty, n_sell, 800)
                return []

        # 4. Manage main dislocation position
        if qty > 0 and self.mode == "holding":
            self.peak_close = max(self.peak_close, c)
            cost = self._held_cost(state)
            avg_price = (cost * self.price_scale_factor) / qty if qty > 0 else c
            pnl_bps = (c / avg_price - 1.0) * 10_000.0
            peak_pnl_bps = (self.peak_close / avg_price - 1.0) * 10_000.0
            draw_bps = (1.0 - c / self.peak_close) * 10_000.0 if self.peak_close > 0.0 else 0.0
            held_bars = bar_idx - self.first_entry_bar

            # Scale in remaining cash on deeper capitulation
            if (state.cash >= self.min_notional and not near_4h_end
                    and dev <= eff_deep and r1 >= DIP_R1_MIN_BPS):
                sp = min(state.cash, max(self.min_notional, state.cash // 2))
                n_s = max(1, min(4, sp // safe_slice))
                return self._buy_slices(state, sp, n_s, 300)

            should_exit = False
            urgent = False
            eff_sl = HARD_SL_BPS * min(1.4, max(0.85, vol_sc))
            if pnl_bps <= -eff_sl:
                should_exit = True
                urgent = True
            elif peak_pnl_bps >= TRAIL_ARM_BPS and draw_bps >= TRAIL_DROP_BPS and r1 <= 2.0:
                should_exit = True
            elif pnl_bps >= TP_CAP_BPS and r1 <= 0.0:
                should_exit = True
            elif dev >= OVEREXT_SELL_DEV_BPS and pnl_bps >= OVEREXT_MIN_PNL_BPS and r1 <= 0.0:
                should_exit = True
            elif held_bars >= MAX_HOLD_BARS and r1 <= 0.0:
                should_exit = True

            # Guarantee 20 filled orders before end of 4h race if still holding
            if 234 <= bar_idx <= RACE_LAST_ACTION_BAR and self.filled_trades < TARGET_TRADES:
                should_exit = True
                urgent = True

            if should_exit:
                self.cooldown = max(self.cooldown, LOSS_COOLDOWN_BARS if pnl_bps < 0.0 else WIN_COOLDOWN_BARS)
                self.mode = "exiting"
                self.urgent_exit = urgent
                self.bars_left = 1 if urgent else EXIT_BARS
                q = qty if self.bars_left <= 1 else qty // self.bars_left
                self.bars_left -= 1
                if self.bars_left <= 0 or q >= qty:
                    self.mode = "flat"
                    self.urgent_exit = False
                n_s = max(1, min(9 if urgent else 4, state.value(SYM, q) // safe_slice))
                return self._sell_slices(state, q, n_s, 600 if urgent else 350)
            return []

        # 5. Flat: check main volatility-scaled dislocation entry
        if (qty == 0 and self.cooldown == 0 and state.cash >= self.min_notional
                and n >= 12 and not near_4h_end):
            if dev <= eff_dip and r1 >= DIP_R1_MIN_BPS and o2c >= DIP_O2C_MIN_BPS:
                self.mode = "entering"
                self.first_entry_bar = bar_idx
                self.peak_close = c
                self.target_val = state.equity
                frac = 0.70 if dev <= eff_deep else DIP_FIRST_FRAC
                sp = min(state.cash, max(self.min_notional, int(state.equity * frac)))
                self.bars_left = max(0, ENTRY_BARS - 1) if sp < state.cash else 0
                if self.bars_left == 0:
                    self.mode = "holding"
                n_s = max(1, min(4, sp // safe_slice))
                return self._buy_slices(state, sp, n_s, 300)

        # 6. Flat: micro-lag guardrail builder (100% 20-trade compliance in 4h race, resilient to up to 4 gap bars)
        if (qty == 0 and MICRO_START_BAR <= bar_idx <= RACE_LAST_ACTION_BAR
                and self.filled_trades < TARGET_TRADES and state.cash >= self.min_notional):
            need = TARGET_TRADES - self.filled_trades
            rem = RACE_LAST_ACTION_BAR - bar_idx
            if rem == 0:
                # Final actionable bar: fill remaining trade count directly
                n_s = min(need, self.max_orders, state.cash // self.min_notional)
                if n_s >= 1:
                    self.mode = "micro_hold"
                    self.first_entry_bar = bar_idx
                    return self._buy_slices(state, n_s * self.min_notional, n_s, 1000)
            if rem < need + 1:
                pairs = (need + 1) // 2
                n_s = min(pairs, 9, state.cash // self.min_notional)
                if n_s >= 1:
                    self.mode = "micro_hold"
                    self.first_entry_bar = bar_idx
                    return self._buy_slices(state, n_s * self.min_notional, n_s, 800)
            if rem <= need + 3 or micro >= MICRO_BUY_TH_BPS:
                self.mode = "micro_hold"
                self.first_entry_bar = bar_idx
                return [{
                    "side": "buy",
                    "symbol": SYM,
                    "notional_quote_units": self.min_notional,
                    "max_slippage_bps": 800,
                }]

        return []


def main():
    strat = Strategy()
    makefun_bars.run(strat.on_batch, on_hello=strat.on_hello)


if __name__ == "__main__":
    main()
