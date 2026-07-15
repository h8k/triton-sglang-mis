FROM nvcr.io/nvidia/tritonserver:26.05-py3

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install --yes \
        curl \
        python3.12-venv \
        tini \
    && rm -rf /var/lib/apt/lists/*

RUN /usr/bin/python3 -m venv /opt/sglang-runtime \
    && /opt/sglang-runtime/bin/python -m pip install --no-cache-dir \
        apache-tvm-ffi==0.1.9 \
        flashinfer-cubin==0.6.12 \
        flashinfer-python==0.6.12 \
        numpy==2.1.2 \
        ninja==1.13.0 \
        pyzmq==27.1.0 \
        sglang-kernel==0.4.4 \
        sglang==0.5.14 \
        torch==2.11.0 \
        triton==3.6.0 \
        uvloop==0.22.1 \
    && /opt/sglang-runtime/bin/python -m pip check \
    && /opt/sglang-runtime/bin/python -c \
        "import importlib.metadata as m; assert m.version('sglang') == '0.5.14'; assert m.version('torch') == '2.11.0'"

COPY deploy/common/sglang/ /opt/mis/sglang/
COPY deploy/common/triton_model/ /models/sglang_mis_rpc/
COPY deploy/single_container/entrypoint.py /opt/mis/entrypoint.py

ENV HF_HOME=/cache/huggingface \
    SGLANG_RPC_HOST=127.0.0.1 \
    SGLANG_RPC_PORT=19000 \
    SGLANG_RPC_TIMEOUT=120 \
    SGLANG_SHIM_HOST=127.0.0.1 \
    SGLANG_SHIM_PORT=19000 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

EXPOSE 8000 8001 8002

HEALTHCHECK --interval=10s --timeout=3s --start-period=300s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:19000/health >/dev/null \
        && curl --fail --silent http://127.0.0.1:8000/v2/models/sglang_mis_rpc/ready >/dev/null

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/bin/python3", "/opt/mis/entrypoint.py"]
