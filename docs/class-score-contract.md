# Class-score contract

The current public sample uses three classification outputs per item:

```text
item embeddings [N, 1024] -> class scores [N, 3]
```

`SCORE_CLASSES = 3` is a fixed serving-contract value. It is represented in
both the generic binary-RPC implementation and the shared four-file runtime
because the minimal Triton model and SGLang shim are designed
to run without importing this repository as a Python package.

When changing the class count, update all of these as one change:

1. `num_labels` in both `model.json` files;
2. `SCORES` dimensions in the generic, RPC, shared, and diagnostic Triton
   configurations;
3. `SCORE_CLASSES` and response-size validation in
   `rpc_transport/protocol.py`, `deploy/common/sglang/shim.py`, and
   `deploy/common/triton_model/1/model.py`;
4. the adapter's result-shape validation;
5. clients, fake downstream servers, benchmarks, probes, and test fixtures;
6. documentation and accuracy/golden data for the intended checkpoint.

The response body contains contiguous little-endian FP32 values with
`N * SCORE_CLASSES` elements. Therefore changing the class count changes the
wire response byte length as well as the Triton output shape. A server and
client built from different contract revisions must not be mixed.

The benchmark reports dated 2026-07-12 were collected before this sample was
changed from two classes to three. They remain immutable historical records;
their two-class numbers are not current-contract accuracy or performance
claims. New benchmark reports must state the class count explicitly.

After changing the count, run:

```bash
make check
make compose-config
make test-triton-cpu
```

Then run GPU accuracy and performance validation against the intended
checkpoint. A shape-only CPU pass cannot establish that the new classifier
head is numerically correct.
