from harness.graph import build
from harness.graph_view import render


def test_graph_visualization_includes_symbols_edges_and_claims():
    graph = build("demoapp")

    page = render(graph, "demoapp")

    assert 'aria-label="Repository symbol graph"' in page
    assert 'data-id="service.py::checkout"' in page
    assert 'class="edge calls"' in page
    assert "order is persisted before order_saved is emitted" in page
    assert 'id="search"' in page
    assert 'id="show-calls"' in page
