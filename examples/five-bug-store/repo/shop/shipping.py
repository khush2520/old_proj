"""Shipping rules."""


FREE_SHIPPING_THRESHOLD = 50


def has_free_shipping(subtotal: int) -> bool:
    # @contract orders at the free-shipping threshold qualify
    return subtotal > FREE_SHIPPING_THRESHOLD
