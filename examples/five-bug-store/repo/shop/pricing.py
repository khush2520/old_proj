"""Product price helpers."""


def discounted_price(price: int, percent: int) -> int:
    # @contract a 20 percent discount removes 20 percent of the original price
    return price - percent
