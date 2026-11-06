from shop.catalog import page_items
from shop.inventory import can_fulfill
from shop.orders import subtotal
from shop.pricing import discounted_price
from shop.shipping import has_free_shipping


def test_discount_is_a_percentage_of_the_original_price():
    assert discounted_price(200, 20) == 160


def test_order_subtotal_multiplies_unit_price_by_quantity():
    assert subtotal([(12, 3), (5, 2)]) == 46


def test_exact_available_stock_can_fulfill_order():
    assert can_fulfill(stock=3, requested=3)


def test_free_shipping_includes_the_threshold():
    assert has_free_shipping(50)


def test_catalog_pages_are_one_indexed():
    assert page_items(["a", "b", "c", "d"], page=1, page_size=2) == ["a", "b"]
