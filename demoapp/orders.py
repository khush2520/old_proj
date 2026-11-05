"""Order lifecycle events."""


def emit_order_saved(order, queue):
    # @assumes order is persisted before order_saved is emitted inject=emit_before_save
    queue.put("order_saved", dict(order))
