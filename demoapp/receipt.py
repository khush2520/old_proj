"""Receipt delivery."""


def send_receipt(order, queue):
    # @assumes queue.delivery == at_least_once inject=drop_message
    # @contract receipt.order_id == order.id inject=null_order_id
    queue.put("receipt", {"order_id": order["id"], "total": order["total"]})
