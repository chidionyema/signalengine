import re
import os

FILES = [
    "signal_engine/strategies/ts_momentum.py",
    "signal_engine/strategies/library/atr_channel.py",
    "signal_engine/strategies/library/bollinger_breakout.py",
    "signal_engine/strategies/library/breakout.py",
    "signal_engine/strategies/library/donchian_position.py",
    "signal_engine/strategies/library/dual_momentum.py",
    "signal_engine/strategies/library/ma_slope.py",
    "signal_engine/strategies/library/ma_trend.py",
    "signal_engine/strategies/library/macd_trend.py",
    "signal_engine/strategies/library/mean_reversion.py",
    "signal_engine/strategies/library/rsi_reversal.py",
    "signal_engine/strategies/library/short_term_reversal.py",
    "signal_engine/strategies/library/vol_breakout.py"
]

def add_imports(content):
    if "import collections" not in content:
        content = re.sub(r'import datetime', 'import collections\nimport dataclasses\nimport math\nimport datetime', content)
    return content

def add_state_and_generics(content, class_name, state_class_name, state_body):
    # Add state dataclass before the strategy class
    state_def = f"@dataclasses.dataclass\nclass {state_class_name}:\n{state_body}\n\n\n@register"
    content = re.sub(r'@register', state_def, content, count=1)
    
    # Change class generic
    content = re.sub(f'class {class_name}\\(Strategy\\):', f'class {class_name}(Strategy[{state_class_name}]):', content)
    
    return content

def add_methods(content, state_class_name, methods_body):
    return content + f"\n    def initial_state(self) -> {state_class_name}:\n        return {state_class_name}()\n\n{methods_body}\n"

def process_file(filepath):
    with open(filepath, "r") as f:
        content = f.read()
    
    content = add_imports(content)
    
    if "ts_momentum" in filepath:
        content = add_state_and_generics(content, "TimeSeriesMomentum", "TSMomentumState", "    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: TSMomentumState, params: dict[str, Any]
    ) -> tuple[float, TSMomentumState]:
        lookback = params.get("lookback", self.meta.params["lookback"])
        state.closes.append(row["close"])
        if len(state.closes) > lookback + 1:
            state.closes.popleft()
        if len(state.closes) < lookback + 1:
            return 0.0, state
        momentum = state.closes[-1] / state.closes[0] - 1.0
        weight = 1.0 if momentum > 0 else -1.0 if momentum < 0 else 0.0
        return max(-1.0, min(1.0, weight)), state"""
        content = add_methods(content, "TSMomentumState", step)
        
    elif "atr_channel" in filepath:
        content = add_state_and_generics(content, "ATRChannel", "ATRChannelState", "    prior_close: float | None = None\n    trs: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: ATRChannelState, params: dict[str, Any]
    ) -> tuple[float, ATRChannelState]:
        window = params.get("window", self.meta.params["window"])
        m = params.get("m", self.meta.params["m"])
        close = row["close"]
        high = row["high"]
        low = row["low"]
        
        weight = 0.0
        if state.prior_close is not None:
            tr = max(high - low, abs(high - state.prior_close), abs(low - state.prior_close))
            state.trs.append(tr)
            if len(state.trs) > window:
                state.trs.popleft()
            
            if len(state.trs) == window:
                atr = sum(state.trs) / window
                band = m * atr
                if close > state.prior_close + band:
                    weight = 1.0
                elif close < state.prior_close - band:
                    weight = -1.0
                    
        state.prior_close = close
        return weight, state"""
        content = add_methods(content, "ATRChannelState", step)

    elif "bollinger_breakout" in filepath:
        content = add_state_and_generics(content, "BollingerBreakout", "BollingerBreakoutState", "    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: BollingerBreakoutState, params: dict[str, Any]
    ) -> tuple[float, BollingerBreakoutState]:
        window = params.get("window", self.meta.params["window"])
        threshold = params.get("threshold", self.meta.params["threshold"])
        close = row["close"]
        state.closes.append(close)
        if len(state.closes) > window:
            state.closes.popleft()
            
        weight = 0.0
        if len(state.closes) == window:
            mean = sum(state.closes) / window
            variance = sum((x - mean) ** 2 for x in state.closes) / window
            # Standard deviation typically uses n-1 for sample in pandas/polars default
            std = math.sqrt(sum((x - mean) ** 2 for x in state.closes) / (window - 1)) if window > 1 else 0
            if std > 0:
                z = (close - mean) / std
                if z > threshold:
                    weight = 1.0
                elif z < -threshold:
                    weight = -1.0
                    
        return weight, state"""
        content = add_methods(content, "BollingerBreakoutState", step)
        
    elif "breakout" in filepath and "donchian_position" not in filepath and "vol_breakout" not in filepath:
        content = add_state_and_generics(content, "DonchianBreakout", "DonchianBreakoutState", "    highs: collections.deque[float] = dataclasses.field(default_factory=collections.deque)\n    lows: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: DonchianBreakoutState, params: dict[str, Any]
    ) -> tuple[float, DonchianBreakoutState]:
        window = params.get("window", self.meta.params["window"])
        close, high, low = row["close"], row["high"], row["low"]
        
        weight = 0.0
        if len(state.highs) == window:
            donchian_high = max(state.highs)
            donchian_low = min(state.lows)
            if close > donchian_high:
                weight = 1.0
            elif close < donchian_low:
                weight = -1.0
                
        state.highs.append(high)
        state.lows.append(low)
        if len(state.highs) > window:
            state.highs.popleft()
            state.lows.popleft()
            
        return weight, state"""
        content = add_methods(content, "DonchianBreakoutState", step)
        
    elif "donchian_position" in filepath:
        content = add_state_and_generics(content, "DonchianPosition", "DonchianPositionState", "    highs: collections.deque[float] = dataclasses.field(default_factory=collections.deque)\n    lows: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: DonchianPositionState, params: dict[str, Any]
    ) -> tuple[float, DonchianPositionState]:
        window = params.get("window", self.meta.params["window"])
        close, high, low = row["close"], row["high"], row["low"]
        
        weight = 0.0
        if len(state.highs) == window:
            donchian_high = max(state.highs)
            donchian_low = min(state.lows)
            if donchian_high > donchian_low:
                weight = 2.0 * (close - donchian_low) / (donchian_high - donchian_low) - 1.0
                weight = max(-1.0, min(1.0, weight))
                
        state.highs.append(high)
        state.lows.append(low)
        if len(state.highs) > window:
            state.highs.popleft()
            state.lows.popleft()
            
        return weight, state"""
        content = add_methods(content, "DonchianPositionState", step)

    elif "dual_momentum" in filepath:
        content = add_state_and_generics(content, "DualMomentum", "DualMomentumState", "    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: DualMomentumState, params: dict[str, Any]
    ) -> tuple[float, DualMomentumState]:
        a = params.get("lookback_a", self.meta.params["lookback_a"])
        b = params.get("lookback_b", self.meta.params["lookback_b"])
        max_lb = max(a, b)
        
        state.closes.append(row["close"])
        if len(state.closes) > max_lb + 1:
            state.closes.popleft()
            
        weight = 0.0
        if len(state.closes) == max_lb + 1:
            ma = state.closes[-1] / state.closes[-(a + 1)] - 1.0
            mb = state.closes[-1] / state.closes[-(b + 1)] - 1.0
            if ma > 0 and mb > 0:
                weight = 1.0
            elif ma < 0 and mb < 0:
                weight = -1.0
                
        return weight, state"""
        content = add_methods(content, "DualMomentumState", step)

    elif "ma_slope" in filepath:
        content = add_state_and_generics(content, "MASlope", "MASlopeState", "    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: MASlopeState, params: dict[str, Any]
    ) -> tuple[float, MASlopeState]:
        f = params.get("fast", self.meta.params["fast"])
        s = params.get("slow", self.meta.params["slow"])
        deadband = params.get("deadband", self.meta.params["deadband"])
        max_lb = max(f, s)
        
        state.closes.append(row["close"])
        if len(state.closes) > max_lb:
            state.closes.popleft()
            
        weight = 0.0
        if len(state.closes) == max_lb:
            fast_ma = sum(list(state.closes)[-f:]) / f
            slow_ma = sum(list(state.closes)[-s:]) / s
            spread = (fast_ma - slow_ma) / state.closes[-1]
            if abs(spread) <= deadband:
                weight = 0.0
            elif spread > 0:
                weight = 1.0
            else:
                weight = -1.0
                
        return weight, state"""
        content = add_methods(content, "MASlopeState", step)

    elif "ma_trend" in filepath:
        content = add_state_and_generics(content, "MovingAverageTrend", "MATrendState", "    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: MATrendState, params: dict[str, Any]
    ) -> tuple[float, MATrendState]:
        f = params.get("fast", self.meta.params["fast"])
        s = params.get("slow", self.meta.params["slow"])
        max_lb = max(f, s)
        
        if f >= s:
            return 0.0, state
            
        state.closes.append(row["close"])
        if len(state.closes) > max_lb:
            state.closes.popleft()
            
        weight = 0.0
        if len(state.closes) == max_lb:
            fast_ma = sum(list(state.closes)[-f:]) / f
            slow_ma = sum(list(state.closes)[-s:]) / s
            spread = (fast_ma - slow_ma) / state.closes[-1]
            if spread > 0:
                weight = 1.0
            elif spread < 0:
                weight = -1.0
                
        return weight, state"""
        content = add_methods(content, "MATrendState", step)

    elif "macd_trend" in filepath:
        content = add_state_and_generics(content, "MACDTrend", "MACDTrendState", "    ema_fast: float | None = None\n    ema_slow: float | None = None\n    macd_signal: float | None = None")
        step = """    def step(
        self, row: dict[str, Any], state: MACDTrendState, params: dict[str, Any]
    ) -> tuple[float, MACDTrendState]:
        f = params.get("fast", self.meta.params["fast"])
        s = params.get("slow", self.meta.params["slow"])
        sig = params.get("signal", self.meta.params["signal"])
        close = row["close"]
        
        alpha_fast = 2 / (f + 1)
        alpha_slow = 2 / (s + 1)
        alpha_sig = 2 / (sig + 1)
        
        if state.ema_fast is None:
            state.ema_fast = close
        else:
            state.ema_fast = (close - state.ema_fast) * alpha_fast + state.ema_fast
            
        if state.ema_slow is None:
            state.ema_slow = close
        else:
            state.ema_slow = (close - state.ema_slow) * alpha_slow + state.ema_slow
            
        macd = state.ema_fast - state.ema_slow
        
        if state.macd_signal is None:
            state.macd_signal = macd
        else:
            state.macd_signal = (macd - state.macd_signal) * alpha_sig + state.macd_signal
            
        hist = macd - state.macd_signal
        
        weight = 0.0
        if hist > 0:
            weight = 1.0
        elif hist < 0:
            weight = -1.0
            
        return weight, state"""
        content = add_methods(content, "MACDTrendState", step)

    elif "mean_reversion" in filepath:
        content = add_state_and_generics(content, "MeanReversion", "MeanReversionState", "    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: MeanReversionState, params: dict[str, Any]
    ) -> tuple[float, MeanReversionState]:
        window = params.get("window", self.meta.params["window"])
        entry_z = params.get("entry_z", self.meta.params["entry_z"])
        close = row["close"]
        
        state.closes.append(close)
        if len(state.closes) > window:
            state.closes.popleft()
            
        weight = 0.0
        if len(state.closes) == window:
            mean = sum(state.closes) / window
            std = math.sqrt(sum((x - mean) ** 2 for x in state.closes) / (window - 1)) if window > 1 else 0
            if std > 0:
                z = (close - mean) / std
                if abs(z) >= entry_z:
                    weight = max(-1.0, min(1.0, -z / (2.0 * entry_z)))
                    
        return weight, state"""
        content = add_methods(content, "MeanReversionState", step)

    elif "rsi_reversal" in filepath:
        content = add_state_and_generics(content, "RSIReversal", "RSIReversalState", "    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)\n    gains: collections.deque[float] = dataclasses.field(default_factory=collections.deque)\n    losses: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: RSIReversalState, params: dict[str, Any]
    ) -> tuple[float, RSIReversalState]:
        window = params.get("window", self.meta.params["window"])
        upper = params.get("upper", self.meta.params["upper"])
        lower = params.get("lower", self.meta.params["lower"])
        close = row["close"]
        
        if len(state.closes) > 0:
            delta = close - state.closes[-1]
            gain = delta if delta > 0 else 0.0
            loss = -delta if delta < 0 else 0.0
            state.gains.append(gain)
            state.losses.append(loss)
            
        state.closes.append(close)
        
        if len(state.closes) > window + 1:
            state.closes.popleft()
        if len(state.gains) > window:
            state.gains.popleft()
            state.losses.popleft()
            
        weight = 0.0
        if len(state.gains) == window:
            avg_gain = sum(state.gains) / window
            avg_loss = sum(state.losses) / window
            
            if avg_loss == 0:
                rsi = 100.0
            else:
                rs = avg_gain / avg_loss
                rsi = 100.0 - (100.0 / (1.0 + rs))
                
            if rsi >= upper:
                weight = -1.0
            elif rsi <= lower:
                weight = 1.0
                
        return weight, state"""
        content = add_methods(content, "RSIReversalState", step)

    elif "short_term_reversal" in filepath:
        content = add_state_and_generics(content, "ShortTermReversal", "ShortTermReversalState", "    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: ShortTermReversalState, params: dict[str, Any]
    ) -> tuple[float, ShortTermReversalState]:
        lookback = params.get("lookback", self.meta.params["lookback"])
        close = row["close"]
        
        state.closes.append(close)
        if len(state.closes) > lookback + 1:
            state.closes.popleft()
            
        weight = 0.0
        if len(state.closes) == lookback + 1:
            m = close / state.closes[0] - 1.0
            weight = max(-1.0, min(1.0, -m * 20.0))
            
        return weight, state"""
        content = add_methods(content, "ShortTermReversalState", step)

    elif "vol_breakout" in filepath:
        content = add_state_and_generics(content, "VolBreakout", "VolBreakoutState", "    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)\n    returns: collections.deque[float] = dataclasses.field(default_factory=collections.deque)")
        step = """    def step(
        self, row: dict[str, Any], state: VolBreakoutState, params: dict[str, Any]
    ) -> tuple[float, VolBreakoutState]:
        sw = params.get("short_window", self.meta.params["short_window"])
        lw = params.get("long_window", self.meta.params["long_window"])
        lb = params.get("lookback", self.meta.params["lookback"])
        threshold = params.get("threshold", self.meta.params["threshold"])
        close = row["close"]
        
        if len(state.closes) > 0:
            ret = close / state.closes[-1] - 1.0
            state.returns.append(ret)
            
        state.closes.append(close)
        
        max_closes = max(lw + 1, lb + 1)
        if len(state.closes) > max_closes:
            state.closes.popleft()
            
        if len(state.returns) > lw:
            state.returns.popleft()
            
        weight = 0.0
        if len(state.closes) >= lb + 1 and len(state.returns) == lw:
            short_rets = list(state.returns)[-sw:]
            long_rets = list(state.returns)
            
            mean_short = sum(short_rets) / sw
            mean_long = sum(long_rets) / lw
            
            var_short = sum((x - mean_short) ** 2 for x in short_rets) / (sw - 1) if sw > 1 else 0
            var_long = sum((x - mean_long) ** 2 for x in long_rets) / (lw - 1) if lw > 1 else 0
            
            std_short = math.sqrt(var_short)
            std_long = math.sqrt(var_long)
            
            if std_long > 0:
                vr = std_short / std_long
                if vr > threshold:
                    m = close / state.closes[-(lb + 1)] - 1.0
                    if m > 0:
                        weight = 1.0
                    elif m < 0:
                        weight = -1.0
                        
        return weight, state"""
        content = add_methods(content, "VolBreakoutState", step)

    with open(filepath, "w") as f:
        f.write(content)

for f in FILES:
    process_file(f)
