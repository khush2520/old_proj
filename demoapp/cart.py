"""Shopping cart. Pure data, no dependencies."""
from dataclasses import dataclass, field


@dataclass
class Cart:
    items: list = field(default_factory=list)

    def add(self, name, price, qty=1):
        self.items.append({"name": name, "price": price, "qty": qty})
        return self

    def total(self):
        return sum(i["price"] * i["qty"] for i in self.items)
