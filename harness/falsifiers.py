"""Falsifiers: named one-line violations, attached to claims in source.

A claim carries `inject=<name>`. The probe applies that violation to a CLEAN
copy of the repo and asks one question: does this violation, on its own,
reproduce the failure we are looking at?

That is a counterfactual test, not a heuristic. It is the whole point of the
harness: attribution by execution.
"""

# name -> list of (relative_path, old, new)
FALSIFIERS = {
    "emit_before_save": [
        ("service.py",
         '    store.save(order)\n    emit_order_saved(order, queue)',
         '    emit_order_saved(order, queue)\n    store.save(order)'),
    ],
    "reuse_order_id": [
        ("store.py",
         '            order["id"] = self._next_id\n            self._next_id += 1',
         '            order["id"] = self._next_id'),
    ],
    "drop_message": [
        ("queue.py",
         '        self.messages.append((topic, payload))',
         '        if topic != "receipt":\n            self.messages.append((topic, payload))'),
    ],
    "null_order_id": [
        ("receipt.py",
         '{"order_id": order["id"], "total": order["total"]}',
         '{"order_id": 0, "total": order["total"]}'),
    ],
}


def known(name):
    return name in FALSIFIERS


def describe(name):
    patches = FALSIFIERS.get(name, [])
    return "; ".join(f"{rel}: {old!r} -> {new!r}" for rel, old, new in patches)
