from cart import Cart
from queue import FakeQueue
from service import checkout
from store import Store


def _run():
    q = FakeQueue()
    s = Store()
    c = Cart().add("book", 10).add("pen", 2, qty=3)
    order = checkout(c, s, q)
    return q, s, order


def test_checkout_total():
    _, _, order = _run()
    assert order["total"] == 16


def test_order_persisted():
    _, s, order = _run()
    assert order["id"] in s.orders


def test_order_saved_event_has_persisted_id():
    q, _, _ = _run()
    events = q.sent("order_saved")
    assert len(events) == 1, "expected exactly one order_saved event"
    assert events[0]["id"] is not None, "order_saved payload was incomplete"


def test_receipt_matches_order():
    q, _, order = _run()
    receipts = q.sent("receipt")
    assert len(receipts) == 1, "expected exactly one receipt"
    assert receipts[0]["order_id"] == order["id"]


def test_receipt_delivered():
    q, _, _ = _run()
    assert len(q.sent("receipt")) == 1, "receipt was never delivered"


def test_order_ids_unique():
    q = FakeQueue()
    s = Store()
    a = checkout(Cart().add("book", 10), s, q)
    b = checkout(Cart().add("pen", 2), s, q)
    assert a["id"] != b["id"], "order ids must be unique"
