"""A scripted BacktestBroker whose orders fill in parts (BrokerSim never partially fills)."""

from collections.abc import Mapping, Sequence
from datetime import datetime

from bt.core.events import CancelReason
from bt.core.types import Fill, Instrument, Order, OrderAck, OrderStatus, Step
from bt.execution.fees import FillFees


class PartialBroker:
    """Fills `fills[ts]` = [(order_id, qty, price)] at the step with that ts, if the order is
    open; an order stays open until its quantity is used up, `drop[ts]` names it (an expiry or a
    cancel), or the run ends (`cancel_all`). Fees come from the charge model, as BrokerSim's do."""

    def __init__(
        self,
        instruments: Sequence[Instrument],
        charges: FillFees,
        fills: Mapping[datetime, Sequence[tuple[str, float, float]]],
        drop: Mapping[datetime, Sequence[str]] = {},
    ) -> None:
        self._inst = {i.symbol: i for i in instruments}
        self._charges = charges
        self._fills = {ts: list(v) for ts, v in fills.items()}
        self._drop = {ts: list(v) for ts, v in drop.items()}
        self._open: dict[str, tuple[Order, float]] = {}  # id -> (order, remaining qty)
        self.cancelled: list[tuple[str, str]] = []

    def submit(self, orders: Sequence[Order]) -> list[OrderAck]:
        for o in orders:
            self._open[o.id] = (o, o.qty)
        return [OrderAck(o.id, OrderStatus.NEW) for o in orders]

    def process(self, step: Step) -> list[Fill]:
        out: list[Fill] = []
        for oid, qty, price in self._fills.get(step.ts, ()):
            order, left = self._open[oid]
            assert qty <= left + 1e-9, (oid, qty, left)
            inst = self._inst[order.symbol]
            fee = self._charges.fill_fee(inst, oid, order.side, qty, price, step.ts)
            out.append(Fill(oid, order.symbol, step.ts, order.side, qty, price, fee, 0.0, False))
            if left - qty <= 1e-9:
                del self._open[oid]
            else:
                self._open[oid] = (order, left - qty)
        for oid in self._drop.get(step.ts, ()):
            self._open.pop(oid, None)
            self.cancelled.append((oid, "dropped"))
        return out

    def cancel(self, order_id: str) -> OrderAck:
        del self._open[order_id]
        return OrderAck(order_id, OrderStatus.CANCELED, "user")

    def open_orders(self) -> list[Order]:
        return [o for o, _ in self._open.values()]

    def cancel_all(self, reason: CancelReason) -> list[OrderAck]:
        ids = list(self._open)
        self._open.clear()
        self.cancelled += [(i, reason) for i in ids]
        return [OrderAck(i, OrderStatus.CANCELED, reason) for i in ids]

    def settle_at_close(self, ts: datetime, orders: Sequence[Order]) -> list[Fill]:
        assert not orders, "PartialBroker does not close positions"
        return []

    def cancel_symbol(self, symbol: str, ts: datetime, reason: CancelReason) -> list[OrderAck]:
        gone = [i for i, (o, _) in self._open.items() if o.symbol == symbol]
        for i in gone:
            del self._open[i]
        return [OrderAck(i, OrderStatus.CANCELED, reason) for i in gone]
