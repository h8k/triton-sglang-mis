from __future__ import annotations

import argparse
import time

import tritonclient.http as httpclient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--url", default="localhost:18000")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()

    with httpclient.InferenceServerClient(url=args.url) as client:
        for model in args.models:
            for iteration in range(args.iterations):
                client.load_model(model)
                deadline = time.monotonic() + args.timeout
                while not client.is_model_ready(model):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{model} did not become ready")
                    time.sleep(0.1)

                client.unload_model(model)
                deadline = time.monotonic() + args.timeout
                while client.is_model_ready(model):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{model} did not unload")
                    time.sleep(0.1)

                print(f"{model}: cycle {iteration + 1} passed", flush=True)


if __name__ == "__main__":
    main()
