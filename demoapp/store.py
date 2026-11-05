"""Order persistence."""


class Store:
    def __init__(self):
        self.orders = {}
        self._next_id = 1

    def save(self, order):
        # @invariant order.id is unique and stable across retries inject=reuse_order_id
        if order.get("id") is None:
            order["id"] = self._next_id
            self._next_id += 1
        self.orders[order["id"]] = order
        return order

    def get(self, order_id):
        return self.orders.get(order_id)
