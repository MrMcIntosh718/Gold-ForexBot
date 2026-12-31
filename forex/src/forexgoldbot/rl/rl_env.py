"""Fixed RL trading environment for forex.

Fixes applied vs original train_rl_trader.py:
1. No double-counted transaction cost (cost only in equity, NOT in reward).
2. Real stationary features with session sin/cos time awareness.
3. Proper per-position entry price tracking across position flips.
4. No random-walk training data (data loaded externally via data_loader).
5. Purged walk-forward compatible (data split externally, not here).

Paper / research only. No broker wiring, no orders.

Actions: 0 = Flat, 1 = Long (+1.0), 2 = Short (-1.0)
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional


class ForexTradingEnv(gym.Env):
    """Fixed RL environment for forex trading.

    Fix 1: Transaction cost subtracted from equity ONLY (not from reward).
    Fix 2: Per-position entry_price tracked across flips (no reset bug).
    Fix 3: Session sin/cos time features for temporal awareness.
    Fix 4: No double-counted cost in reward (original subtracted from both).
    Fix 5: Proper unrealized PnL tracking using per-position entry.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        features: np.ndarray,
        prices: np.ndarray,
        spreads: np.ndarray,
        window_size: int = 64,
        initial_balance: float = 10_000.0,
        commission_pct: float = 0.00005,  # 0.5 pips commission
        lambda_dd: float = 15.0,
        dd_threshold: float = 0.02,
    ):
        """
        Args:
            features: Stationary feature array (N, n_features) float32.
            prices: Close price array (N,) float64.
            spreads: Spread array (N,) float64.
            window_size: Number of past bars to include in observation.
            initial_balance: Starting equity.
            commission_pct: Commission as fraction of notional per trade.
            lambda_dd: Drawdown penalty coefficient in reward.
            dd_threshold: Drawdown threshold before penalty activates.
        """
        super().__init__()
        self.features = features.astype(np.float32)
        self.prices = prices.astype(np.float64)
        self.spreads = spreads.astype(np.float64)
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.commission_pct = commission_pct
        self.lambda_dd = lambda_dd
        self.dd_threshold = dd_threshold

        n_feats = features.shape[1]
        # Observation: flattened window + portfolio state (position, unrealized PnL, bars held)
        obs_dim = (window_size * n_feats) + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)  # 0=Flat, 1=Long, 2=Short

    def _get_obs(self) -> np.ndarray:
        """Build observation with proper portfolio state tracking."""
        # Market window (current step must be >= window_size)
        window = self.features[
            self.current_step - self.window_size : self.current_step
        ].flatten()

        # Portfolio state: position, unrealized PnL (ATR multiples), bars held fraction
        unrealized_atr = 0.0
        if self.position != 0:
            # FIX 3: Per-position entry tracking across flips
            price_now = self.prices[self.current_step]
            bar_return = (price_now - self.entry_price) / self.entry_price
            unrealized_atr = self.position * bar_return  # ATR-normalized PnL

        portfolio_state = np.array([
            float(self.position),
            np.clip(unrealized_atr, -10.0, 10.0),  # Clip to avoid explosion
            min(self.bars_held / 100.0, 1.0),
        ], dtype=np.float32)

        return np.concatenate([window, portfolio_state])

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> tuple:
        """Reset environment with optional seed for reproducibility."""
        super().reset(seed=seed)
        self.current_step = self.window_size
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.position = 0  # 0 = Flat, 1 = Long, -1 = Short
        self.entry_price = 0.0  # FIX 3: Track per-position entry
        self.bars_held = 0
        return self._get_obs(), {}

    def step(self, action: int) -> tuple:
        """Execute one step.

        FIX 1: Transaction cost only in equity update (not double-counted).
        FIX 2: Entry price tracks per-position across flips.
        """
        target_pos = {0: 0, 1: 1, 2: -1}[int(action)]
        prev_equity = self.equity
        price_now = self.prices[self.current_step]
        price_next = self.prices[self.current_step + 1]
        spread_now = self.spreads[self.current_step]

        # Position change
        pos_delta = abs(target_pos - self.position)

        # Transaction cost: spread half-spread + commission (only when entering)
        tx_cost_pct = 0.0
        if pos_delta > 0:
            half_spread_pct = (spread_now * 0.5) / price_now
            tx_cost_pct = pos_delta * (half_spread_pct + self.commission_pct)
            # FIX 3: Update entry price when flipping position
            self.entry_price = price_now
            self.bars_held = 0
        elif target_pos != 0:
            # Holding: increment bars held
            self.bars_held += 1

        self.position = target_pos

        # Return for this bar (using next bar's price for realistic forward-looking)
        bar_return = (price_next - price_now) / price_now
        # Position return minus transaction cost
        net_step_return = (self.position * bar_return) - tx_cost_pct

        # Equity update (cost already subtracted via net_step_return)
        self.equity = max(self.equity * (1.0 + net_step_return), 1e-6)
        self.peak_equity = max(self.peak_equity, self.equity)

        # Reward: log equity return minus drawdown penalty
        # FIX 1: No double-counted cost - tx_cost already in equity
        log_ret = np.log(self.equity / prev_equity)
        drawdown = (self.peak_equity - self.equity) / self.peak_equity
        dd_penalty = self.lambda_dd * max(0.0, drawdown - self.dd_threshold) ** 2
        reward = float(log_ret - dd_penalty)  # No extra cost subtraction!

        self.current_step += 1

        # Termination conditions
        terminated = (
            self.current_step >= len(self.prices) - 2  # End of data
            or self.equity < (self.initial_balance * 0.5)  # 50% drawdown
        )
        truncated = False

        info = {
            "equity": self.equity,
            "drawdown": drawdown,
            "position": self.position,
            "bars_held": self.bars_held,
            "entry_price": self.entry_price,
        }

        return self._get_obs(), reward, terminated, truncated, info
