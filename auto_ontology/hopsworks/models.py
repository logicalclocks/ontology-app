# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model endpoints for this process, from ``ontology.yaml``.

Auto Ontology reads its models from ``<ROLE>_ENDPOINT``/``_API_KEY``/``_MODEL``
environment triplets (:mod:`auto_ontology.utils.model_config`), at import time.
:func:`configure` sets them before anything imports the model clients, for two
LLM roles and the embedding model. ``llm`` is the strong role (``REASONING``),
``llm_fast`` the cheap one (``NON_REASONING``), which is ``llm`` when
``ontology.yaml`` has no ``llm_fast``. In each mode:

* gateway: the project's LLM gateway, one OpenAI-compatible endpoint, where
  the model is a ``<provider>/<model>`` name the project may call, such as
  ``openai/gpt-5.4`` (a provider a cluster administrator granted or the
  project registered), one of the project's deployments, or ``default``, the
  project's default model; authenticated as for local, so the provider's key
  stays in the gateway;
* local: the project's vLLM deployment the role names, addressed by
  deployment name, authenticated with the process's Hopsworks serving token as
  both the bearer key and an ``ApiKey`` header, over TLS signed by the cluster
  CA;
* deployment, for the embedding model only: a Python predictor deployment of
  the project on CPU, which answers KServe ``:predict`` rather than the
  OpenAI API, so ``EMBED_DEPLOYMENT`` names it and
  :func:`auto_ontology.utils.embedding.embed_texts` calls its ``predict``
  through the Hopsworks SDK, which authenticates;
* cpu, for the embedding model only: a sentence-transformers model of the
  project's Model Registry, which the app and the jobs load themselves
  (:mod:`auto_ontology.hopsworks.embedding_cpu`), so ``EMBED_CPU`` is set,
  ``EMBED_ENDPOINT`` is where the model version's files are and
  ``EMBED_MODEL`` is ``<registry name>/<version>``.

The serving token is the execution's own API key (``SERVING_API_KEY``), which
Hopsworks mints without an expiry and deletes when the execution ends, so a
copy taken at start stays valid for the life of the app or job and of the
chat workers it spawns.

Thinking stays on for the strong role and is switched off for a local cheap
role.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from auto_ontology.hopsworks.config import (
    EmbeddingConfig,
    ModelConfig,
    OntologyConfig,
)

#: An endpoint, its key, the model name and the extra request headers.
Resolved = tuple[str, str, str, dict[str, str]]

#: The LLM gateway's base URL and the serving token; None when no role uses it.
Gateway = tuple[str, str] | None


#: The model name the LLM gateway routes to the project's default model.
DEFAULT_MODEL = "default"


class ModelConfigError(RuntimeError):
    """A model endpoint ``ontology.yaml`` asks for is not available."""


def _deployment_endpoint(name: str) -> tuple[str, str]:
    from auto_ontology.hopsworks.client import login

    deployment = login().get_model_serving().get_deployment(name)
    if deployment is None:
        raise ModelConfigError(f"deployment {name!r} does not exist in this project")
    client = deployment.get_openai_client()
    return str(client.base_url), client.api_key


def _gateway(models: dict[str, str]) -> tuple[str, str]:
    """The project's LLM gateway, once it serves every model of ``models``
    (role name to model name) to this project.

    Raises :class:`ModelConfigError` naming what a cluster administrator or a
    Data owner has to change.
    """
    from auto_ontology.hopsworks.client import login

    project = login()
    serving = project.get_model_serving()
    # ModelServing.get_llm_gateway() leaves out externalModels and
    # reservedDeployment.
    state = serving._serving_api._get_llm_gateway()
    if not state.get("available"):
        raise ModelConfigError(
            "the LLM gateway is not available on this cluster: ask a cluster "
            "administrator to turn it on, or set the models to local"
        )
    if not state.get("enabled"):
        raise ModelConfigError(
            "the LLM gateway is switched off for this project: a Data owner "
            "switches it on in the project's settings, under LLM gateway"
        )
    if state.get("reservedDeployment"):
        raise ModelConfigError(
            f"the deployment {state['reservedDeployment']!r} has the LLM "
            "gateway's name, which stops the gateway for this project: rename "
            "or delete it"
        )
    if DEFAULT_MODEL in models.values() and not state.get("defaultRoutable"):
        raise ModelConfigError(
            "the project has no default LLM the gateway can reach now: a Data "
            "owner sets one in the project's settings, under LLM gateway, or "
            "name a model the gateway serves to the project"
        )
    granted = sorted(model["name"] for model in state.get("externalModels") or ())
    missing = [
        f"{role} model {model!r}"
        for role, model in models.items()
        if model != DEFAULT_MODEL
        and model not in granted
        # A deployment's name has no slash; the gateway's own names do.
        and ("/" in model or serving.get_deployment(model) is None)
    ]
    if missing:
        raise ModelConfigError(
            f"{', '.join(missing)}: neither granted to this project on the LLM "
            "gateway nor a deployment of the project. Ask a cluster "
            "administrator to grant the model to this project under Cluster "
            "settings, LLM Providers, or a Data owner to register its provider "
            "for the project in the project's settings, under LLM gateway; "
            f"granted now: {', '.join(granted) or 'none'}"
        )
    client = serving.get_openai_client()
    return str(client.base_url), client.api_key


def _on_gateway(gateway: Gateway, model: str) -> Resolved:
    endpoint, token = gateway
    return endpoint, token, model, {"Authorization": f"ApiKey {token}"}


def _ca_bundle() -> str | None:
    """A CA bundle of the public roots plus the cluster CA, for in-cluster TLS.

    ``SSL_CERT_FILE`` replaces the default trust store, so the cluster CA alone
    would break every external call the process makes.
    """
    from hopsworks_common import client

    verify = getattr(client._get_instance(), "_verify", True)
    if not isinstance(verify, str) or not Path(verify).is_file():
        return None
    import certifi

    bundle = Path(os.environ.get("TMPDIR", "/tmp")) / "ontology-ca-bundle.pem"
    bundle.write_text(
        Path(certifi.where()).read_text() + "\n" + Path(verify).read_text()
    )
    return str(bundle)


def _set(
    role: str, *, endpoint: str, api_key: str, model: str, headers: dict[str, str]
) -> None:
    os.environ[f"{role}_ENDPOINT"] = endpoint
    os.environ[f"{role}_API_KEY"] = api_key
    os.environ[f"{role}_MODEL"] = model
    os.environ[f"{role}_HEADERS"] = json.dumps(headers)


def _set_thinking(role: str, mode: str, model: str | None) -> None:
    """Turn ``role``'s thinking off where the model's API takes a field for it;
    any other refuses the field with a 400 on every call. DeepSeek's thinks in
    every role unless told not to, for minutes on a page of a document, and
    counts it in the answer's length."""
    if mode == "local" and role == "NON_REASONING":
        value = "false"
    elif mode == "gateway" and "deepseek" in (model or "").lower():
        value = "disabled"
    else:
        os.environ.pop(f"{role}_THINKING", None)
        return
    os.environ[f"{role}_THINKING"] = value


def _local(config: ModelConfig, name: str) -> Resolved:
    if not config.deployment:
        raise ModelConfigError(f"{name} mode is local but no deployment is named")
    endpoint, token = _deployment_endpoint(config.deployment)
    return endpoint, token, config.deployment, {"Authorization": f"ApiKey {token}"}


def _embedding_deployment(config: ModelConfig) -> Resolved:
    """The project's Python deployment ``config`` names: its inference URL,
    which is only logged, no key, and the model that ``ontology.yaml`` says it
    serves, which names the vectors store's space."""
    from auto_ontology.hopsworks.client import login

    deployment = login().get_model_serving().get_deployment(config.deployment)
    if deployment is None:
        raise ModelConfigError(
            f"embedding deployment {config.deployment!r} does not exist in this project"
        )
    if deployment.model_server != "PYTHON":
        raise ModelConfigError(
            f"embedding deployment {config.deployment!r} is served by "
            f"{deployment.model_server}, not a Python predictor; set "
            "embedding.mode to local for a vLLM deployment"
        )
    endpoint = deployment.get_inference_url() or config.deployment
    return endpoint, "", config.model or config.deployment, {}


def _embedding_cpu(config: EmbeddingConfig) -> Resolved:
    """Where the files of the Model Registry model ``config`` names are,
    which is only logged, no key, and the model's name and version, which
    name the vectors store's space."""
    from auto_ontology.hopsworks import embedding_cpu

    files = embedding_cpu.check(config)
    return files, "", f"{config.model}/{config.model_version}", {}


def _resolve(config: ModelConfig, name: str, gateway: Gateway) -> Resolved:
    if isinstance(config, EmbeddingConfig) and config.mode == "cpu":
        return _embedding_cpu(config)
    if config.mode == "local":
        return _local(config, name)
    if config.mode == "deployment":
        return _embedding_deployment(config)
    return _on_gateway(gateway, config.model)


def _vision(config: OntologyConfig) -> Resolved:
    model = config.vision_model
    if config.llm.mode == "local":
        return _local(
            ModelConfig(mode="local", deployment=model or config.llm.deployment),
            "llm.vision_model",
        )
    model = model or config.llm.model
    return _on_gateway(_gateway({"llm.vision_model": model}), model)


def vision_model(config: OntologyConfig) -> str:
    """The model that would read a rendered page, as :func:`configure_vision`
    resolves it, without setting anything. Raises what it raises."""
    return _vision(config)[2]


def configure_vision(config: OntologyConfig) -> str:
    """Set the ``VISION`` environment triplet to the model that reads a
    rendered page: ``llm.vision_model``, or ``llm``'s model, on the strong
    role's endpoint (the gateway, or a deployment of the project in local
    mode). Returns the model's name.

    Raises :class:`ModelConfigError` when the gateway does not serve that
    model to the project or its deployment does not exist. Whether the model reads images only its answer
    tells (:class:`~auto_ontology.documents.scan.VisionReader`).
    """
    endpoint, api_key, model, headers = _vision(config)
    _set("VISION", endpoint=endpoint, api_key=api_key, model=model, headers=headers)
    _set_thinking("VISION", config.llm.mode, model)
    return model


def configure(config: OntologyConfig) -> dict[str, Any]:
    """Set the model environment for this process; returns the mode, endpoint and
    model of ``llm``, ``llm_fast`` and ``embedding``, never a key.

    Raises :class:`ModelConfigError` when a configured deployment is missing,
    an embedding deployment is not a Python predictor, the project's LLM
    gateway does not serve a model set to gateway, or the cpu mode's model or
    the packages it needs are missing.
    """
    fast = config.llm_fast or config.llm
    on_gateway = {
        name: block.model
        for name, block in (
            ("llm", config.llm),
            ("llm_fast", fast),
            ("embedding", config.embedding),
        )
        if block.mode == "gateway"
    }
    gateway = _gateway(on_gateway) if on_gateway else None
    chosen: dict[str, Any] = {}
    for name, role, mode, (endpoint, api_key, model, headers) in (
        (
            "llm",
            "REASONING",
            config.llm.mode,
            _resolve(config.llm, "llm", gateway),
        ),
        ("llm_fast", "NON_REASONING", fast.mode, _resolve(fast, "llm_fast", gateway)),
        (
            "embedding",
            "EMBED",
            config.embedding.mode,
            _resolve(config.embedding, "embedding", gateway),
        ),
    ):
        _set(role, endpoint=endpoint, api_key=api_key, model=model, headers=headers)
        chosen[name] = {"mode": mode, "endpoint": endpoint, "model": model}
    _set_thinking("REASONING", config.llm.mode, config.llm.model)
    _set_thinking("NON_REASONING", fast.mode, fast.model)
    on_deployment = config.embedding.mode == "deployment"
    if on_deployment:
        os.environ["EMBED_DEPLOYMENT"] = config.embedding.deployment
    else:
        os.environ.pop("EMBED_DEPLOYMENT", None)
    on_cpu = config.embedding.mode == "cpu"
    if on_cpu:
        os.environ["EMBED_CPU"] = "true"
    else:
        os.environ.pop("EMBED_CPU", None)
    # The deployment's predictor and the cpu mode write the prefix from the
    # input type themselves.
    os.environ["EMBED_TEXT_PREFIX"] = (
        "true"
        if config.embedding.request == "v1-prefix" and not (on_deployment or on_cpu)
        else "false"
    )
    # Every request asks for the size the vectors store holds (plan D17).
    os.environ["EMBED_DIMENSIONS"] = str(config.embedding.dimension)

    if {"local", "gateway"} & {config.llm.mode, fast.mode, config.embedding.mode}:
        bundle = _ca_bundle()
        if bundle:
            os.environ["SSL_CERT_FILE"] = bundle
            os.environ["REQUESTS_CA_BUNDLE"] = bundle
    return chosen
