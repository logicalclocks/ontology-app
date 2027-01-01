# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model environment :func:`auto_ontology.hopsworks.models.configure` sets."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from auto_ontology.hopsworks import client as hopsworks_client
from auto_ontology.hopsworks import embedding_cpu, models
from auto_ontology.hopsworks.config import EmbeddingConfig, ModelConfig, OntologyConfig

OPENAI = "https://api.openai.example/v1"
GATEWAY = "http://istio.example:80/v1/sales/v1/"
GRANTED = {
    "enabled": True,
    "available": True,
    "externalModels": [
        {"name": "openai/gpt-5.4", "provider": "openai", "chat": True},
        {"name": "openai/gpt-5.4-mini", "provider": "openai", "chat": True},
        {"name": "openai/text-embedding-3-small", "provider": "openai"},
    ],
}


def _config(
    mode: str,
    dimension: int,
    llm_mode: str = "gateway",
    llm_fast: ModelConfig | None = None,
    llm_model: str | None = "openai/gpt-5.4",
    embedding_model: str | None = None,
) -> OntologyConfig:
    if mode == "gateway" and embedding_model is None:
        embedding_model = "openai/text-embedding-3-small"
    return OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(
            mode=mode,
            deployment="nemotronembed",
            model=embedding_model,
            dimension=dimension,
        ),
        llm=ModelConfig(mode=llm_mode, deployment="nemotronllm", model=llm_model),
        llm_fast=llm_fast,
    )


class _ServingApi:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state

    def _get_llm_gateway(self) -> dict[str, Any]:
        return self.state


class _OpenAIClient:
    base_url = GATEWAY
    api_key = "serving-key"


class _ModelServing:
    """``hsml.model_serving.ModelServing`` as the gateway mode calls it."""

    def __init__(self, state: dict[str, Any], deployments: tuple[str, ...]) -> None:
        self._serving_api = _ServingApi(state)
        self.deployments = deployments
        self.looked_up: list[str] = []

    def get_deployment(self, name: str) -> object | None:
        self.looked_up.append(name)
        return object() if name in self.deployments else None

    def get_openai_client(self) -> _OpenAIClient:
        return _OpenAIClient()


class _Project:
    def __init__(self, serving: _ModelServing) -> None:
        self.serving = serving

    def get_model_serving(self) -> _ModelServing:
        return self.serving


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, Any] = GRANTED,
    deployments: tuple[str, ...] = (),
) -> _ModelServing:
    serving = _ModelServing(state, deployments)
    monkeypatch.setattr(hopsworks_client, "login", lambda: _Project(serving))
    return serving


def _role(role: str) -> tuple[str, str, str, str]:
    env = models.os.environ
    return (
        env[f"{role}_ENDPOINT"],
        env[f"{role}_API_KEY"],
        env[f"{role}_MODEL"],
        env[f"{role}_HEADERS"],
    )


@pytest.fixture(autouse=True)
def _endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    # A process environment of its own: configure() sets the model variables
    # of every role, which the embedding tests would otherwise see.
    monkeypatch.setattr(models.os, "environ", {})
    monkeypatch.setattr(
        models,
        "_deployment_endpoint",
        lambda name: (f"https://serving.example/{name}/v1", "token"),
    )
    monkeypatch.setattr(models, "_ca_bundle", lambda: None)
    _serve(monkeypatch)


def _on_gateway(model: str) -> tuple[str, str, str, str]:
    return (
        GATEWAY,
        "serving-key",
        model,
        json.dumps({"Authorization": "ApiKey serving-key"}),
    )


@pytest.mark.parametrize("mode", ["gateway", "local"])
def test_every_embedding_model_is_asked_for_the_vectors_stores_size(mode: str) -> None:
    models.configure(_config(mode, 1024))
    assert models.os.environ["EMBED_DIMENSIONS"] == "1024"


def test_thinking_is_switched_off_only_for_the_local_deployment() -> None:
    models.configure(_config("local", 2048, llm_mode="local"))
    assert models.os.environ["NON_REASONING_THINKING"] == "false"

    models.configure(_config("gateway", 1024))
    assert "NON_REASONING_THINKING" not in models.os.environ


def test_deepseek_is_told_not_to_think_in_any_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "deepseek/deepseek-v4-pro"
    config = _config("gateway", 1024)
    monkeypatch.setattr(models, "_gateway", lambda asked: (GATEWAY, "serving-key"))
    roles = ("REASONING", "NON_REASONING", "VISION")

    on_deepseek = replace(config, llm=ModelConfig(mode="gateway", model=model))
    models.configure(on_deepseek)
    models.configure_vision(on_deepseek)
    assert [models.os.environ[f"{r}_THINKING"] for r in roles] == ["disabled"] * 3

    models.configure(config)
    models.configure_vision(config)
    assert not [r for r in roles if f"{r}_THINKING" in models.os.environ]


def test_both_roles_local_name_their_own_deployments() -> None:
    chosen = models.configure(
        _config(
            "local",
            2048,
            llm_mode="local",
            llm_fast=ModelConfig(mode="local", deployment="nemotronfast"),
        )
    )

    headers = '{"Authorization": "ApiKey token"}'
    assert _role("REASONING") == (
        "https://serving.example/nemotronllm/v1",
        "token",
        "nemotronllm",
        headers,
    )
    assert _role("NON_REASONING") == (
        "https://serving.example/nemotronfast/v1",
        "token",
        "nemotronfast",
        headers,
    )
    assert models.os.environ["NON_REASONING_THINKING"] == "false"
    assert (chosen["llm"]["mode"], chosen["llm_fast"]["mode"]) == ("local", "local")


def test_a_local_cheap_role_beside_a_gateway_strong_one_thinks_less() -> None:
    models.configure(
        _config(
            "gateway",
            1024,
            llm_fast=ModelConfig(mode="local", deployment="nemotronllm"),
        )
    )

    assert _role("REASONING") == _on_gateway("openai/gpt-5.4")
    assert _role("NON_REASONING")[2] == "nemotronllm"
    assert models.os.environ["NON_REASONING_THINKING"] == "false"


def test_a_gateway_cheap_role_beside_a_local_strong_one_never_sends_thinking() -> None:
    models.configure(
        _config(
            "local",
            2048,
            llm_mode="local",
            llm_fast=ModelConfig(mode="gateway", model="openai/gpt-5.4-mini"),
        )
    )

    assert _role("REASONING")[2] == "nemotronllm"
    assert _role("NON_REASONING") == _on_gateway("openai/gpt-5.4-mini")
    assert "NON_REASONING_THINKING" not in models.os.environ


def test_without_llm_fast_the_cheap_role_is_the_strong_one() -> None:
    chosen = models.configure(_config("gateway", 1024))
    assert _role("NON_REASONING") == _role("REASONING")
    assert chosen["llm_fast"] == chosen["llm"]

    models.configure(_config("local", 2048, llm_mode="local"))
    assert _role("NON_REASONING") == _role("REASONING")
    assert models.os.environ["NON_REASONING_THINKING"] == "false"


def test_account_variables_are_never_read() -> None:
    models.os.environ.update(
        LLM_URL=OPENAI,
        LLM_MODEL="gpt-5.4",
        LLM_API_KEY="account-key",
        LLM_FAST_URL=OPENAI,
        LLM_FAST_MODEL="gpt-5.4-mini",
        LLM_FAST_API_KEY="account-fast-key",
        EMBEDDING_URL=OPENAI,
        EMBEDDING_API_KEY="account-embed-key",
    )

    chosen = models.configure(_config("gateway", 1024))

    for role in ("REASONING", "NON_REASONING", "EMBED"):
        assert OPENAI not in _role(role) and "account" not in _role(role)[1]
    assert OPENAI not in repr(chosen) and "account" not in repr(chosen)


def test_both_llm_roles_on_the_gateway_read_no_account_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    monkeypatch.setattr(models, "_ca_bundle", lambda: "/tmp/ontology-ca-bundle.pem")
    models.os.environ.update(LLM_FAST_URL=OPENAI, LLM_FAST_MODEL="gpt-5.4-nano")

    chosen = models.configure(
        _config(
            "gateway",
            1024,
            llm_fast=ModelConfig(mode="gateway", model="openai/gpt-5.4-mini"),
        )
    )

    assert _role("REASONING") == _on_gateway("openai/gpt-5.4")
    assert _role("NON_REASONING") == _on_gateway("openai/gpt-5.4-mini")
    assert "NON_REASONING_THINKING" not in models.os.environ
    assert models.os.environ["SSL_CERT_FILE"] == "/tmp/ontology-ca-bundle.pem"
    assert chosen["llm"] == {
        "mode": "gateway",
        "endpoint": GATEWAY,
        "model": "openai/gpt-5.4",
    }
    assert chosen["llm_fast"]["model"] == "openai/gpt-5.4-mini"
    assert "serving-key" not in repr(chosen)


def test_without_llm_fast_the_cheap_role_takes_the_gateway_model_of_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)

    models.configure(_config("gateway", 1024))

    assert _role("NON_REASONING") == _role("REASONING")


def test_embeddings_on_the_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch)

    chosen = models.configure(
        _config("gateway", 1024, embedding_model="openai/text-embedding-3-small")
    )

    assert _role("EMBED") == _on_gateway("openai/text-embedding-3-small")
    assert models.os.environ["EMBED_DIMENSIONS"] == "1024"
    assert _role("REASONING") == _on_gateway("openai/gpt-5.4")
    assert chosen["embedding"]["mode"] == "gateway"


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ({**GRANTED, "available": False}, "not available on this cluster"),
        ({**GRANTED, "enabled": False}, "switched off for this project"),
        ({**GRANTED, "reservedDeployment": "v1"}, "'v1' has the LLM gateway's name"),
    ],
)
def test_a_gateway_that_does_not_serve_the_project_is_refused(
    monkeypatch: pytest.MonkeyPatch, state: dict[str, Any], message: str
) -> None:
    _serve(monkeypatch, state)

    with pytest.raises(models.ModelConfigError, match=message):
        models.configure(_config("gateway", 1024))

    assert "REASONING_ENDPOINT" not in models.os.environ


def test_a_model_the_project_is_not_granted_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serving = _serve(monkeypatch)

    with pytest.raises(models.ModelConfigError) as refused:
        models.configure(
            _config(
                "gateway",
                1024,
                llm_mode="gateway",
                llm_model="openai/gpt-5.5",
                embedding_model="nemotronembed",
            )
        )

    message = str(refused.value)
    assert "llm model 'openai/gpt-5.5'" in message
    assert "llm_fast model 'openai/gpt-5.5'" in message
    assert "embedding model 'nemotronembed'" in message
    assert "Cluster settings, LLM Providers" in message
    assert "granted now: openai/gpt-5.4, openai/gpt-5.4-mini" in message
    assert serving.looked_up == ["nemotronembed"]


class _Deployment:
    def __init__(self, model_server: str) -> None:
        self.model_server = model_server

    def get_inference_url(self) -> str:
        return (
            "https://istio.example/v1/sales/e5baseembed/v1/models/e5baseembed:predict"
        )


def _embedding_deployment(
    monkeypatch: pytest.MonkeyPatch, deployment: _Deployment | None
) -> None:
    serving = SimpleNamespace(
        get_deployment=lambda name: deployment if name == "e5baseembed" else None
    )
    project = SimpleNamespace(get_model_serving=lambda: serving)
    monkeypatch.setattr(hopsworks_client, "login", lambda: project)


def _on_cpu() -> OntologyConfig:
    return OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(
            mode="deployment",
            deployment="e5baseembed",
            model="intfloat/multilingual-e5-base",
            dimension=768,
        ),
        llm=ModelConfig(mode="local", deployment="nemotronllm"),
    )


def test_embeddings_from_a_cpu_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    _embedding_deployment(monkeypatch, _Deployment("PYTHON"))

    chosen = models.configure(_on_cpu())

    env = models.os.environ
    assert env["EMBED_DEPLOYMENT"] == "e5baseembed"
    # The model names the vectors store's space; the predictor writes the
    # e5 prefix, so the text goes without one.
    assert env["EMBED_MODEL"] == "intfloat/multilingual-e5-base"
    assert env["EMBED_TEXT_PREFIX"] == "false"
    assert env["EMBED_DIMENSIONS"] == "768"
    assert env["EMBED_API_KEY"] == ""
    assert chosen["embedding"] == {
        "mode": "deployment",
        "endpoint": "https://istio.example/v1/sales/e5baseembed/v1/models/e5baseembed:predict",
        "model": "intfloat/multilingual-e5-base",
    }


def test_another_embedding_mode_names_no_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _embedding_deployment(monkeypatch, _Deployment("PYTHON"))
    models.configure(_on_cpu())

    _serve(monkeypatch)
    models.configure(_config("gateway", 1024))

    assert "EMBED_DEPLOYMENT" not in models.os.environ
    assert models.os.environ["EMBED_TEXT_PREFIX"] == "true"


def _in_process() -> OntologyConfig:
    return OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(
            mode="cpu",
            model="multilingual_e5_base",
            model_version=2,
            dimension=768,
        ),
        llm=ModelConfig(mode="local", deployment="nemotronllm"),
    )


def test_embeddings_from_a_registry_model_in_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = "/hopsfs/Models/multilingual_e5_base/2/Files"
    monkeypatch.setattr(embedding_cpu, "check", lambda config: files)

    chosen = models.configure(_in_process())

    env = models.os.environ
    assert env["EMBED_CPU"] == "true"
    assert "EMBED_DEPLOYMENT" not in env
    # The model and its version name the vectors store's space; the model
    # writes the prefixes, so the text goes without one.
    assert env["EMBED_MODEL"] == "multilingual_e5_base/2"
    assert env["EMBED_TEXT_PREFIX"] == "false"
    assert env["EMBED_DIMENSIONS"] == "768"
    assert chosen["embedding"] == {
        "mode": "cpu",
        "endpoint": files,
        "model": "multilingual_e5_base/2",
    }

    models.configure(_config("gateway", 1024))
    assert "EMBED_CPU" not in env


def test_a_registry_model_the_process_cannot_load_is_refused_at_configure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(config: EmbeddingConfig) -> str:
        raise models.ModelConfigError("version 2 of multilingual_e5_base is not in")

    monkeypatch.setattr(embedding_cpu, "check", missing)
    with pytest.raises(models.ModelConfigError, match="version 2 of"):
        models.configure(_in_process())


@pytest.mark.parametrize(
    ("deployment", "message"),
    [
        (None, "'e5baseembed' does not exist in this project"),
        (_Deployment("VLLM"), "served by VLLM, not a Python predictor"),
    ],
)
def test_an_embedding_deployment_that_cannot_predict_is_refused(
    monkeypatch: pytest.MonkeyPatch, deployment: _Deployment | None, message: str
) -> None:
    _embedding_deployment(monkeypatch, deployment)

    with pytest.raises(models.ModelConfigError, match=message):
        models.configure(_on_cpu())


def test_a_deployment_of_the_project_is_served_by_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, {**GRANTED, "externalModels": []}, ("nemotronllm",))

    models.configure(_config("local", 1024, llm_model="nemotronllm"))

    assert _role("REASONING") == _on_gateway("nemotronllm")


def test_the_vision_model_is_the_strong_roles_unless_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    _serve(monkeypatch)
    config = _config("gateway", 1024)

    assert models.configure_vision(config) == "openai/gpt-5.4"
    assert _role("VISION") == _on_gateway("openai/gpt-5.4")

    named = replace(config, vision_model="openai/gpt-5.4-mini")
    assert models.configure_vision(named) == "openai/gpt-5.4-mini"
    assert _role("VISION") == _on_gateway("openai/gpt-5.4-mini")

    with pytest.raises(models.ModelConfigError, match="llm.vision_model model 'x/y'"):
        models.configure_vision(replace(config, vision_model="x/y"))


def test_the_vision_model_on_a_local_strong_role() -> None:
    from dataclasses import replace

    local = replace(_config("gateway", 1024, llm_mode="local"), vision_model="qwenvl")
    assert models.configure_vision(local) == "qwenvl"
    assert _role("VISION")[:3] == (
        "https://serving.example/qwenvl/v1",
        "token",
        "qwenvl",
    )


def test_the_project_default_model_on_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serving = _serve(monkeypatch, {**GRANTED, "defaultRoutable": True})

    chosen = models.configure(_config("gateway", 1024, llm_model="default"))

    assert _role("REASONING") == _on_gateway("default")
    assert _role("NON_REASONING") == _on_gateway("default")
    assert chosen["llm"]["model"] == "default"
    # `default` is the gateway's name for the project default, never a deployment.
    assert serving.looked_up == []


@pytest.mark.parametrize("state", [GRANTED, {**GRANTED, "defaultRoutable": False}])
def test_a_project_default_the_gateway_cannot_reach_is_refused(
    monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]
) -> None:
    _serve(monkeypatch, state)

    with pytest.raises(models.ModelConfigError, match="no default LLM the gateway"):
        models.configure(_config("gateway", 1024, llm_model="default"))


def test_a_vision_model_that_is_not_served_refuses_the_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from auto_ontology.documents.scan import VisionReader, VisionRefused

    _serve(monkeypatch)
    config = replace(
        _config("gateway", 1024),
        vision_model="openai/gpt-9",
    )
    with pytest.raises(VisionRefused, match="Set llm.vision_model in ontology.yaml"):
        VisionReader.configured(config)
