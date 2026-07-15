FROM nvcr.io/nvidia/tritonserver:26.05-py3

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install --yes \
        curl \
        python3.12-venv \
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
COPY deploy/python_model_managed/sglang_runtime/ /models/sglang_runtime/

ENV HF_HOME=/cache/huggingface \
    SGLANG_RPC_HOST=127.0.0.1 \
    SGLANG_RPC_PORT=19000 \
    SGLANG_RPC_TIMEOUT=120 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

EXPOSE 8000 8001 8002

HEALTHCHECK --interval=10s --timeout=3s --start-period=300s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:19000/health >/dev/null \
        && curl --fail --silent http://127.0.0.1:8000/v2/models/sglang_runtime/ready >/dev/null \
        && curl --fail --silent http://127.0.0.1:8000/v2/models/sglang_mis_rpc/ready >/dev/null

ENTRYPOINT ["/opt/tritonserver/bin/tritonserver"]
CMD ["--model-repository=/models", "--model-control-mode=explicit", "--load-model=sglang_runtime", "--load-model=sglang_mis_rpc", "--strict-readiness=true", "--exit-timeout-secs=45", "--allow-gpu-metrics=false"]
