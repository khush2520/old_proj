"""In-memory message queue used by the checkout pipeline.

Delivery is best-effort by design: this is a local stub, not a broker.
"""


class FakeQueue:
    def __init__(self):
        self.messages = []

    def put(self, topic, payload):
        self.messages.append((topic, payload))

    def take(self, topic):
        for i, (t, p) in enumerate(self.messages):
            if t == topic:
                return self.messages.pop(i)[1]
        return None

    def sent(self, topic):
        return [p for t, p in self.messages if t == topic]
