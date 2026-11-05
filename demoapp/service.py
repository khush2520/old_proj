"""Checkout pipeline: cart -> persist order -> emit event -> send receipt."""
from orders import emit_order_saved
from receipt import send_receipt


def build_order(cart):
    return {"items": list(cart.items), "total": cart.total(), "id": None}


def checkout(cart, store, queue):
    order = build_order(cart)
    store.save(order)
    emit_order_saved(order, queue)
    send_receipt(order, queue)
    return order
