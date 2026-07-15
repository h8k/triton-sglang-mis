from __future__ import annotations

import argparse
import json

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException


SCORE_CLASSES = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="127.0.0.1:8000")
    parser.add_argument("--model", default="sglang_mis_rpc")
    parser.add_argument("--items", type=int, default=3)
    parser.add_argument("--expect-error")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    query = np.arange(10, dtype=np.int64)
    embeddings = np.full((args.items, 1024), 0x3F80, dtype=np.uint16)
    apply_softmax = np.asarray([True], dtype=np.bool_)
    arrays = (
        ("QUERY_IDS", query, "INT64"),
        ("ITEM_EMBEDS_BF16_BITS", embeddings, "UINT16"),
        ("APPLY_SOFTMAX", apply_softmax, "BOOL"),
    )
    inputs = []
    for name, array, datatype in arrays:
        value = httpclient.InferInput(name, array.shape, datatype)
        value.set_data_from_numpy(array, binary_data=True)
        inputs.append(value)

    client = httpclient.InferenceServerClient(url=args.url, concurrency=1)
    try:
        result = client.infer(
            model_name=args.model,
            inputs=inputs,
            outputs=[
                httpclient.InferRequestedOutput("SCORES", binary_data=True),
                httpclient.InferRequestedOutput("PROMPT_TOKENS", binary_data=True),
            ],
        )
    except InferenceServerException as error:
        if args.expect_error is None:
            raise
        if args.expect_error not in str(error):
            raise AssertionError(
                f"expected error containing {args.expect_error!r}, got {str(error)!r}"
            ) from error
        print(json.dumps({"expected_error": str(error)}))
        return

    if args.expect_error is not None:
        raise AssertionError(
            f"expected inference error containing {args.expect_error!r}"
        )
    scores = result.as_numpy("SCORES")
    prompt_tokens = result.as_numpy("PROMPT_TOKENS")
    if scores.shape != (args.items, SCORE_CLASSES):
        raise AssertionError(f"unexpected score shape {scores.shape}")
    np.testing.assert_allclose(scores[:, 0], 0.25)
    np.testing.assert_allclose(scores[:, 1], 0.75)
    np.testing.assert_allclose(scores[:, 2], 0.0)
    np.testing.assert_array_equal(prompt_tokens, [10])
    print(
        json.dumps(
            {
                "items": args.items,
                "scores_shape": list(scores.shape),
                "prompt_tokens": int(prompt_tokens[0]),
            }
        )
    )


if __name__ == "__main__":
    main()
