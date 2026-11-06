# Tiny shop example

This dependency-free Python package is a small repair benchmark. It has five
independent contract violations in its pricing, order, inventory, shipping,
and catalog behavior. The tests specify the expected behavior.

Run the suite with:

```sh
python -m pytest -q
```

The paired comparison task and report are kept outside this repository under
`../benchmark/` and `../results/`.
