from __future__ import annotations

import argparse
import time

import numpy as np
import tritonclient.http as httpclient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("module")
    parser.add_argument("--url", default="localhost:18000")
    args = parser.parse_args()

    with httpclient.InferenceServerClient(url=args.url) as client:
        client.load_model("import_probe")
        while not client.is_model_ready("import_probe"):
            time.sleep(0.1)

        module = np.asarray([args.module], dtype=object)
        input_tensor = httpclient.InferInput("MODULE", module.shape, "BYTES")
        input_tensor.set_data_from_numpy(module, binary_data=True)
        result = client.infer("import_probe", [input_tensor])
        imported = result.as_numpy("IMPORTED").reshape(-1)[0].decode("utf-8")
        print(f"imported: {imported}", flush=True)

        client.unload_model("import_probe")
        while client.is_model_ready("import_probe"):
            time.sleep(0.1)
        print("unloaded", flush=True)


if __name__ == "__main__":
    main()
