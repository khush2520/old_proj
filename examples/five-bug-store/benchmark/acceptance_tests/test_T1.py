from shop.catalog import page_items
from shop.inventory import can_fulfill
from shop.orders import subtotal
from shop.pricing import discounted_price
from shop.shipping import has_free_shipping


def test_percentage_discount():
    assert discounted_price(200, 20) == 160


def test_order_line_extension():
    assert subtotal([(12, 3), (5, 2)]) == 46


def test_exact_stock_is_sufficient():
    assert can_fulfill(stock=3, requested=3)


def test_shipping_threshold_is_inclusive():
    assert has_free_shipping(50)


def test_first_catalog_page():
    assert page_items(["a", "b", "c", "d"], page=1, page_size=2) == ["a", "b"]
