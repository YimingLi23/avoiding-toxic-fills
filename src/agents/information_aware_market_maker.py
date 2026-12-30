import logging
import collections
from typing import Optional, Dict

import numpy as np
import joblib

from abides_core import Message, NanosecondTime
from abides_markets.agents.trading_agent import TradingAgent
from abides_markets.messages.query import (
    QuerySpreadResponseMsg,
    QueryTransactedVolResponseMsg,
)
from abides_markets.orders import Side

logger = logging.getLogger(__name__)


class InformationAwareMarketMaker(TradingAgent):
    """
    Information + inventory aware market maker.

    Quoting rule:
        center = mid + alpha * forecast - gamma * inventory
        bid    = center - half_spread
        ask    = center + half_spread

    forecast = ridge regression prediction of one-second-ahead midpoint change
    Features: ofi, signed_vol, mid_return, realized_vol

    Compared to InventoryAwareMarketMaker, this adds the forecast term.
    alpha=0 recovers the inventory-aware agent exactly.
    """

    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
        half_spread: int = 10,
        order_size: int = 100,
        alpha: float = 1.0,
        gamma: float = 0.1,
        wake_up_freq: NanosecondTime = 1_000_000_000,
        poisson_arrival: bool = True,
        inventory_limit: int = 1000,
        cancel_limit_delay: int = 50,
        model_path: str = "models/ridge_model.joblib",
        log_orders: bool = False,
    ) -> None:
        super().__init__(id, name, type, random_state, starting_cash, log_orders)

        self.symbol = symbol
        self.half_spread = half_spread
        self.order_size = order_size
        self.alpha = alpha              # weight on forecast
        self.gamma = gamma              # inventory penalty
        self.wake_up_freq = wake_up_freq
        self.poisson_arrival = poisson_arrival
        self.inventory_limit = inventory_limit
        self.cancel_limit_delay = cancel_limit_delay

        if self.poisson_arrival:
            self.arrival_rate = self.wake_up_freq

        # Load frozen model bundle (scaler + ridge + feature names)
        bundle = joblib.load(model_path)
        self.scaler = bundle["scaler"]
        self.model = bundle["model"]
        self.feature_names = bundle["features"]

        # State machine: need both replies before placing orders
        self.state: Dict[str, bool] = {
            "AWAITING_SPREAD": True,
            "AWAITING_TRANSACTED_VOLUME": True,
        }

        # Rolling history for feature computation
        self.last_mid: Optional[int] = None
        self.mid_return_history: collections.deque = collections.deque(maxlen=10)

        # Buffer for current wakeup's observations
        self.current_obs: Dict = {}

    # ------------------------------------------------------------------
    # Core lifecycle methods
    # ------------------------------------------------------------------

    def wakeup(self, current_time: NanosecondTime) -> None:
        can_trade = super().wakeup(current_time)
        if can_trade:
            self.cancel_all_orders()
            self.delay(self.cancel_limit_delay)

            # Reset state and buffer
            self.state = {
                "AWAITING_SPREAD": True,
                "AWAITING_TRANSACTED_VOLUME": True,
            }
            self.current_obs = {}

            # Request both spread and volume simultaneously
            self.get_current_spread(self.symbol)
            self.get_transacted_volume(
                self.symbol,
                lookback_period=self.wake_up_freq
            )

    def receive_message(
        self, current_time: NanosecondTime, sender_id: int, message: Message
    ) -> None:
        super().receive_message(current_time, sender_id, message)

        # --- Handle spread reply ---
        if (
            isinstance(message, QuerySpreadResponseMsg)
            and self.state["AWAITING_SPREAD"]
        ):
            bid, bid_size, ask, ask_size = self.get_known_bid_ask(self.symbol)
            if bid and ask:
                mid = int((bid + ask) / 2)
                self.current_obs["bid_size"] = bid_size
                self.current_obs["ask_size"] = ask_size
                self.current_obs["mid"] = mid

                # Compute mid_return using last known mid
                if self.last_mid is not None and self.last_mid > 0:
                    mid_return = (mid - self.last_mid) / self.last_mid
                else:
                    mid_return = 0.0

                self.current_obs["mid_return"] = mid_return

                # Update rolling history for realized volatility
                self.mid_return_history.append(mid_return)

                # Update last_mid for next wakeup
                self.last_mid = mid

            self.state["AWAITING_SPREAD"] = False

        # --- Handle transacted volume reply ---
        if (
            isinstance(message, QueryTransactedVolResponseMsg)
            and self.state["AWAITING_TRANSACTED_VOLUME"]
        ):
            buy_vol = self.transacted_volume[self.symbol][0]
            sell_vol = self.transacted_volume[self.symbol][1]
            self.current_obs["buy_vol"] = buy_vol
            self.current_obs["sell_vol"] = sell_vol
            self.state["AWAITING_TRANSACTED_VOLUME"] = False

        # --- Both replies received: compute features, predict, place orders ---
        if (
            not self.state["AWAITING_SPREAD"]
            and not self.state["AWAITING_TRANSACTED_VOLUME"]
        ):
            if "mid" in self.current_obs:
                forecast = self.compute_forecast()
                self.place_orders(self.current_obs["mid"], forecast)

            self.set_wakeup(current_time + self.get_wake_frequency())

            # Reset state immediately so subsequent messages don't
            # re-trigger this block before the next wakeup
            self.state = {
                "AWAITING_SPREAD": True,
                "AWAITING_TRANSACTED_VOLUME": True,
            }

    # ------------------------------------------------------------------
    # Feature computation and forecasting
    # ------------------------------------------------------------------

    def compute_forecast(self) -> float:
        """
        Compute features from current observations and predict
        one-second-ahead midpoint change using the frozen model.
        """
        obs = self.current_obs

        # Feature 1: OFI
        total_size = obs.get("bid_size", 0) + obs.get("ask_size", 0)
        ofi = (
            (obs.get("bid_size", 0) - obs.get("ask_size", 0)) / total_size
            if total_size > 0 else 0.0
        )

        # Feature 2: Signed volume
        signed_vol = obs.get("buy_vol", 0) - obs.get("sell_vol", 0)

        # Feature 3: Mid return
        mid_return = obs.get("mid_return", 0.0)

        # Feature 4: Realized volatility
        # std of recent mid_returns (0 if not enough history)
        history = list(self.mid_return_history)
        realized_vol = float(np.std(history)) if len(history) >= 2 else 0.0

        # Assemble feature vector in the same order the model was trained on
        features = np.array([[ofi, signed_vol, mid_return, realized_vol]])

        # Standardize using the frozen scaler
        features_scaled = self.scaler.transform(features)

        # Predict midpoint change in cents
        forecast = float(self.model.predict(features_scaled)[0])

        logger.debug(
            f"{self.name}: ofi={ofi:.3f}, signed_vol={signed_vol}, "
            f"mid_return={mid_return:.6f}, realized_vol={realized_vol:.6f}, "
            f"forecast={forecast:.4f}"
        )

        return forecast

    # ------------------------------------------------------------------
    # Quoting logic
    # ------------------------------------------------------------------

    def compute_quote_prices(self, mid: int, forecast: float):
        """
        Compute bid and ask prices with both forecast and inventory adjustment.

        Information + inventory rule:
            center = mid + alpha * forecast - gamma * inventory
            bid    = center - half_spread
            ask    = center + half_spread
        """
        inventory = self.get_holdings(self.symbol)
        center = int(mid + self.alpha * forecast - self.gamma * inventory)
        bid_price = center - self.half_spread
        ask_price = center + self.half_spread
        return bid_price, ask_price

    def place_orders(self, mid: int, forecast: float) -> None:
        """Place one bid and one ask. Skip a side if inventory limit is hit."""
        bid_price, ask_price = self.compute_quote_prices(mid, forecast)
        inventory = self.get_holdings(self.symbol)

        orders = []

        if inventory < self.inventory_limit:
            orders.append(
                self.create_limit_order(
                    self.symbol, self.order_size, Side.BID, bid_price
                )
            )

        if inventory > -self.inventory_limit:
            orders.append(
                self.create_limit_order(
                    self.symbol, self.order_size, Side.ASK, ask_price
                )
            )

        if orders:
            self.place_multiple_orders(orders)

        logger.debug(
            f"{self.name}: mid={mid}, forecast={forecast:.3f}, "
            f"bid={bid_price}, ask={ask_price}, inventory={inventory}"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_wake_frequency(self) -> NanosecondTime:
        if not self.poisson_arrival:
            return self.wake_up_freq
        else:
            return int(round(
                self.random_state.exponential(scale=self.arrival_rate)
            ))