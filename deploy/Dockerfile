ARG BASE_IMAGE=nvcr.io/nvidia/tritonserver:26.05-py3
FROM ${BASE_IMAGE}

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install --yes python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

COPY sglang_backend/ /tmp/sglang_backend/
RUN TRITON_SERVER_VERSION=2.69.0 bash /tmp/sglang_backend/deploy/install.sh \
    && rm -rf /tmp/sglang_backend
COPY triton_sglang_mis/deploy/start_server.sh /opt/tritonserver/bin/start-sglang-mis

RUN chmod 0755 /opt/tritonserver/bin/start-sglang-mis

ENTRYPOINT ["/opt/tritonserver/bin/start-sglang-mis"]
