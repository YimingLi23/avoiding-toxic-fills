import logging
from typing import Optional

import numpy as np

from abides_core import Message, NanosecondTime
from abides_markets.agents.trading_agent import TradingAgent
from abides_markets.messages.query import QuerySpreadResponseMsg
from abides_markets.orders import Side

logger = logging.getLogger(__name__)


class BaselineMarketMaker(TradingAgent):
    """
    Baseline market maker: quotes symmetrically around the observed midpoint.

    Quoting rule:
        center = mid
        bid    = center - half_spread
        ask    = center + half_spread

    Alpha (forecast weight) and gamma (inventory penalty) are both zero.
    This agent is the benchmark all other strategies are compared against.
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
        wake_up_freq: NanosecondTime = 1_000_000_000,  # 1 second
        poisson_arrival: bool = True,
        inventory_limit: int = 1000,
        cancel_limit_delay: int = 50,
        log_orders: bool = False,
    ) -> None:
        super().__init__(id, name, type, random_state, starting_cash, log_orders)

        self.symbol = symbol
        self.half_spread = half_spread        # h: fixed half-spread in ticks
        self.order_size = order_size          # fixed order size on each side
        self.wake_up_freq = wake_up_freq
        self.poisson_arrival = poisson_arrival
        self.inventory_limit = inventory_limit
        self.cancel_limit_delay = cancel_limit_delay

        if self.poisson_arrival:
            self.arrival_rate = self.wake_up_freq

        # State machine: tracks whether we are waiting for exchange reply
        self.state = "AWAITING_SPREAD"
        self.last_mid: Optional[int] = None

    # ------------------------------------------------------------------
    # Core lifecycle methods
    # ------------------------------------------------------------------

    def wakeup(self, current_time: NanosecondTime) -> None:
        can_trade = super().wakeup(current_time)
        if can_trade:
            # Cancel existing quotes, wait briefly for cancellations to
            # be processed, then request the current spread.
            self.cancel_all_orders()
            self.delay(self.cancel_limit_delay)
            self.get_current_spread(self.symbol)
            self.state = "AWAITING_SPREAD"

    def receive_message(
        self, current_time: NanosecondTime, sender_id: int, message: Message
    ) -> None:
        super().receive_message(current_time, sender_id, message)

        if (
            isinstance(message, QuerySpreadResponseMsg)
            and self.state == "AWAITING_SPREAD"
        ):
            bid, _, ask, _ = self.get_known_bid_ask(self.symbol)
            if bid and ask:
                self.last_mid = int((bid + ask) / 2)

            if self.last_mid is not None:
                self.place_orders(self.last_mid)

            self.state = "IDLE"
            self.set_wakeup(current_time + self.get_wake_frequency())

    # ------------------------------------------------------------------
    # Quoting logic
    # ------------------------------------------------------------------

    def compute_quote_prices(self, mid: int):
        """
        Compute bid and ask prices around the midpoint.

        Baseline: symmetric quotes, no inventory or forecast adjustment.
            center = mid
            bid    = center - half_spread
            ask    = center + half_spread
        """
        center = mid
        bid_price = center - self.half_spread
        ask_price = center + self.half_spread
        return bid_price, ask_price

    def place_orders(self, mid: int) -> None:
        """Place one bid and one ask. Skip a side if inventory limit is hit."""
        bid_price, ask_price = self.compute_quote_prices(mid)
        inventory = self.get_holdings(self.symbol)

        orders = []

        # Only buy more if we are not already at the long limit
        if inventory < self.inventory_limit:
            orders.append(
                self.create_limit_order(
                    self.symbol, self.order_size, Side.BID, bid_price
                )
            )

        # Only sell more if we are not already at the short limit
        if inventory > -self.inventory_limit:
            orders.append(
                self.create_limit_order(
                    self.symbol, self.order_size, Side.ASK, ask_price
                )
            )

        if orders:
            self.place_multiple_orders(orders)

        logger.debug(
            f"{self.name}: mid={mid}, bid={bid_price}, ask={ask_price}, "
            f"inventory={inventory}"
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