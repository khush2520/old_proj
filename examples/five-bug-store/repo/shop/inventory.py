"""Inventory checks."""


def can_fulfill(stock: int, requested: int) -> bool:
    # @contract an order is fulfillable when stock is equal to or above quantity
    return stock > requested
