import logging
from typing import Optional, List, Dict
import pandas as pd
import numpy as np

from abides_core import Message, NanosecondTime
from abides_markets.agents.trading_agent import TradingAgent
from abides_markets.messages.query import (
    QuerySpreadResponseMsg,
    QueryTransactedVolResponseMsg,
)

logger = logging.getLogger(__name__)


class DataCollectionAgent(TradingAgent):
    """
    A passive agent that observes the market and logs data for model training.
    Does not trade. Only watches and records.

    At each wakeup it:
    1. Requests current spread (best bid/ask prices and sizes)
    2. Requests transacted volume (buy/sell volumes in last window)
    3. When both replies arrive, logs one row to internal records

    After simulation ends, call save() to write records to CSV.
    """

    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
        wake_up_freq: NanosecondTime = 1_000_000_000,
        poisson_arrival: bool = False,
        log_orders: bool = False,
        output_path: str = "data/raw/observations.csv",
    ) -> None:
        super().__init__(id, name, type, random_state, starting_cash, log_orders)

        self.symbol = symbol
        self.wake_up_freq = wake_up_freq
        self.poisson_arrival = poisson_arrival
        self.output_path = output_path

        if self.poisson_arrival:
            self.arrival_rate = self.wake_up_freq

        self.state: Dict[str, bool] = {
            "AWAITING_SPREAD": True,
            "AWAITING_TRANSACTED_VOLUME": True,
        }
        self.current_obs: Dict = {}
        self.records: List[Dict] = []

    def wakeup(self, current_time: NanosecondTime) -> None:
        can_trade = super().wakeup(current_time)
        if can_trade:
            self.state = {
                "AWAITING_SPREAD": True,
                "AWAITING_TRANSACTED_VOLUME": True,
            }
            self.current_obs = {"timestamp": current_time}
            self.get_current_spread(self.symbol)
            self.get_transacted_volume(
                self.symbol,
                lookback_period=self.wake_up_freq
            )

    def receive_message(
        self, current_time: NanosecondTime, sender_id: int, message: Message
    ) -> None:
        super().receive_message(current_time, sender_id, message)

        # Handle spread reply
        if (
            isinstance(message, QuerySpreadResponseMsg)
            and self.state["AWAITING_SPREAD"]
        ):
            bid, bid_size, ask, ask_size = self.get_known_bid_ask(self.symbol)
            if bid and ask:
                self.current_obs["bid"] = bid
                self.current_obs["ask"] = ask
                self.current_obs["bid_size"] = bid_size
                self.current_obs["ask_size"] = ask_size
                self.current_obs["mid"] = int((bid + ask) / 2)
            self.state["AWAITING_SPREAD"] = False

        # Handle transacted volume reply
        if (
            isinstance(message, QueryTransactedVolResponseMsg)
            and self.state["AWAITING_TRANSACTED_VOLUME"]
        ):
            buy_vol = self.transacted_volume[self.symbol][0]
            sell_vol = self.transacted_volume[self.symbol][1]
            self.current_obs["buy_vol"] = buy_vol
            self.current_obs["sell_vol"] = sell_vol
            self.state["AWAITING_TRANSACTED_VOLUME"] = False

        # Both replies received
        if (
            not self.state["AWAITING_SPREAD"]
            and not self.state["AWAITING_TRANSACTED_VOLUME"]
        ):
            # Log only if we have a valid mid price
            if "mid" in self.current_obs:
                self.records.append(self.current_obs.copy())

            # Always schedule next wakeup — even if logging failed
            self.set_wakeup(current_time + self.get_wake_frequency())

    def save(self) -> None:
        """Write all logged records to a CSV file."""
        import os
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        df = pd.DataFrame(self.records)
        df.to_csv(self.output_path, index=False)
        logger.info(f"Saved {len(df)} observations to {self.output_path}")
        print(f"Saved {len(df)} observations to {self.output_path}")

    def get_wake_frequency(self) -> NanosecondTime:
        if not self.poisson_arrival:
            return self.wake_up_freq
        else:
            return int(round(
                self.random_state.exponential(scale=self.arrival_rate)
            ))