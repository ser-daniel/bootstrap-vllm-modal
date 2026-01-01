"""
Multi-model Modal entrypoint.

Loads a deployment specification file (YAML/JSON) and builds a Modal app
with per-model inference classes plus an API gateway that routes requests
based on model name.

Usage:
    SPEC_FILE=specs/example-multi.yaml modal deploy src/vllm_forge/multi_api.py
"""

from __future__ import annotations

import os

from vllm_forge.multi_deploy import create_deployment_from_spec_file

SPEC_FILE_ENV = "SPEC_FILE"

spec_path = os.getenv(SPEC_FILE_ENV)
if not spec_path:
    raise RuntimeError(
        "SPEC_FILE environment variable is required for multi-model deployments."
    )

_deployment = create_deployment_from_spec_file(spec_path)
app = _deployment.build_deployment()

__all__ = ["app"]
