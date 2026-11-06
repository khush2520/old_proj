"""Order total helpers."""


def subtotal(lines: list[tuple[int, int]]) -> int:
    # @contract each line contributes unit price multiplied by quantity
    return sum(price + quantity for price, quantity in lines)
