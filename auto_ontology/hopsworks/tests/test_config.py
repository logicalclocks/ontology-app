# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ontology.yaml parsing against the contract."""

from __future__ import annotations

import copy

import pytest

from auto_ontology.hopsworks.config import (
    FEATURE_GROUPS_SCHEMA,
    ConfigError,
    DocumentsEntry,
    DataSourceEntry,
    FeatureGroupRef,
    FeatureGroupsEntry,
    SemanticProjectConfig,
    kinds_problem,
    parse,
)

DOCUMENT = {
    "schema_version": 2,
    "name": "sales-ontology",
    "app": "sales-ontology",
    "feature_store": None,
    "feature_groups": {
        "data_objects": "sales_ontology_data_objects",
        "semantic": "sales_ontology_semantic",
        "version": 1,
    },
    "embedding": {
        "mode": "local",
        "deployment": "nemotronembed",
        "model": "nvidia/Nemotron-3.5-Embed-1B-BF16",
        "dimension": 2048,
        "request": "v1-prefix",
    },
    "llm": {"mode": "local", "deployment": "nemotronllm", "model": None},
    "sources": [
        {"data_source": "sales_mysql", "tables": ["sales_orders", "sales_order_lines"]},
        {"feature_groups": [{"name": "web_events", "version": 2}]},
    ],
    "semantic_project": {"name": "sales_ontology", "mode": "FOLLOW"},
    "jobs": {"ingest": "sales-ontology-ingest", "compile": "sales-ontology-compile"},
    "pii_detection": False,
}


def test_the_contract_example_parses() -> None:
    config = parse(copy.deepcopy(DOCUMENT))
    assert config.feature_group_stem == "sales_ontology"
    assert config.embedding.dimension == 2048
    assert config.sources == (
        DataSourceEntry("sales_mysql", ("sales_orders", "sales_order_lines")),
        FeatureGroupsEntry((FeatureGroupRef("web_events", 2),)),
    )
    assert [entry.schema for entry in config.sources] == [
        "sales_mysql",
        FEATURE_GROUPS_SCHEMA,
    ]
    assert config.semantic_project == SemanticProjectConfig("sales_ontology", "FOLLOW")
    assert config.jobs["compile"] == "sales-ontology-compile"
    assert config.distinct_value_probing is True
    assert config.describe_tables is True
    assert config.entity_resolution_pii is False


@pytest.mark.parametrize(("written", "described"), [(True, True), (False, False)])
def test_describe_tables_is_on_unless_ontology_yaml_turns_it_off(
    written: bool, described: bool
) -> None:
    config = parse({**copy.deepcopy(DOCUMENT), "describe_tables": written})
    assert config.describe_tables is described


def test_the_cheap_llm_role_is_optional() -> None:
    assert parse(copy.deepcopy(DOCUMENT)).llm_fast is None

    config = parse(
        {
            **copy.deepcopy(DOCUMENT),
            "llm": {"mode": "gateway", "deployment": None, "model": "default"},
            "llm_fast": {"mode": "local", "deployment": "nemotronllm", "model": None},
        }
    )
    assert (config.llm.mode, config.llm.model) == ("gateway", "default")
    assert (config.llm_fast.mode, config.llm_fast.deployment) == (
        "local",
        "nemotronllm",
    )


def test_every_model_can_be_on_the_llm_gateway() -> None:
    config = parse(
        {
            **copy.deepcopy(DOCUMENT),
            "embedding": {
                "mode": "gateway",
                "model": "openai/text-embedding-3-small",
                "dimension": 1024,
            },
            "llm": {"mode": "gateway", "model": "openai/gpt-5.4"},
            "llm_fast": {"mode": "gateway", "model": "openai/gpt-5.4-mini"},
        }
    )

    assert (config.llm.mode, config.llm.model) == ("gateway", "openai/gpt-5.4")
    assert config.llm_fast.model == "openai/gpt-5.4-mini"
    assert (config.embedding.mode, config.embedding.dimension) == ("gateway", 1024)


def test_embeddings_can_come_from_a_cpu_deployment() -> None:
    config = parse(
        {
            **copy.deepcopy(DOCUMENT),
            "embedding": {
                "mode": "deployment",
                "deployment": "e5baseembed",
                "model": "intfloat/multilingual-e5-base",
                "dimension": 768,
            },
        }
    )

    assert (config.embedding.mode, config.embedding.deployment) == (
        "deployment",
        "e5baseembed",
    )
    assert config.embedding.dimension == 768


def test_embeddings_can_come_from_a_registry_model_in_the_process() -> None:
    config = parse(
        {
            **copy.deepcopy(DOCUMENT),
            "embedding": {
                "mode": "cpu",
                "model": "multilingual_e5_base",
                "model_version": 2,
                "dimension": 768,
            },
        }
    )

    assert (config.embedding.mode, config.embedding.model) == (
        "cpu",
        "multilingual_e5_base",
    )
    assert (config.embedding.model_version, config.embedding.dimension) == (2, 768)
    assert (config.embedding.query_prefix, config.embedding.passage_prefix) == (
        "query: ",
        "passage: ",
    )


@pytest.mark.parametrize(
    ("prefixes", "expected"),
    [
        ({"query_prefix": "", "passage_prefix": None}, ("", "")),
        (
            {"query_prefix": "Represent this question: ", "passage_prefix": "doc: "},
            ("Represent this question: ", "doc: "),
        ),
    ],
)
def test_a_cpu_models_prefixes_are_its_own_or_none(
    prefixes: dict[str, str | None], expected: tuple[str, str]
) -> None:
    embedding = {
        "mode": "cpu",
        "model": "all_MiniLM_L6_v2",
        "model_version": 1,
        "dimension": 384,
        **prefixes,
    }
    config = parse({**copy.deepcopy(DOCUMENT), "embedding": embedding})
    assert (config.embedding.query_prefix, config.embedding.passage_prefix) == (
        expected
    )


def test_without_feature_groups_the_stem_is_the_slug() -> None:
    document = copy.deepcopy(DOCUMENT)
    del document["feature_groups"]
    assert parse(document).feature_group_stem == "sales_ontology"


def test_entity_resolution_of_personal_data_is_switched_on_by_the_build() -> None:
    config = parse({**copy.deepcopy(DOCUMENT), "entity_resolution_pii": True})
    assert config.entity_resolution_pii is True


def test_every_table_and_the_picked_feature_groups_of_several_items() -> None:
    document = copy.deepcopy(DOCUMENT)
    document["sources"] = [
        {"data_source": "crm_pg", "tables": "all", "database": "crm"},
        {"feature_groups": [{"name": "a", "version": 1}]},
        {"feature_groups": [{"name": "b"}]},
    ]
    del document["semantic_project"]
    config = parse(document)
    assert config.sources == (
        DataSourceEntry("crm_pg", None, "crm"),
        FeatureGroupsEntry((FeatureGroupRef("a", 1), FeatureGroupRef("b", 1))),
    )
    assert config.semantic_project == SemanticProjectConfig("sales_ontology", "FOLLOW")


def test_all_takes_an_exclude_list_of_names_and_patterns() -> None:
    document = copy.deepcopy(DOCUMENT)
    document["sources"] = [
        {"data_source": "sales_mysql", "tables": "all", "exclude": ["staging_*"]},
        {"feature_groups": "all", "exclude": ["tmp_*", " web_events "]},
    ]
    config = parse(document)
    assert config.sources == (
        DataSourceEntry("sales_mysql", None, exclude=("staging_*",)),
        FeatureGroupsEntry(None, ("tmp_*", "web_events")),
    )
    assert config.sources[1].schema == FEATURE_GROUPS_SCHEMA


def test_a_version_1_file_is_refused_with_a_rebuild() -> None:
    with pytest.raises(ConfigError, match="Rebuild the system"):
        parse({**copy.deepcopy(DOCUMENT), "schema_version": 1})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(schema_version=3), "schema_version"),
        (lambda d: d["llm"].update(mode="platform"), "llm.mode"),
        (lambda d: d.update(llm_fast={"mode": "platform"}), "llm_fast.mode"),
        (lambda d: d.update(llm_fast="gpt-5.4-mini"), "llm_fast must be a mapping"),
        (lambda d: d["llm"].update(mode="gateway"), "llm.model must name the model"),
        (
            lambda d: d["embedding"].update(mode="gateway", model=None),
            "embedding.model must name the model",
        ),
        (
            lambda d: d["llm"].update(mode="deployment"),
            "llm.mode must be gateway or local, not 'deployment'",
        ),
        (
            lambda d: d["embedding"].update(mode="deployment", deployment=None),
            "embedding.deployment must name the deployment",
        ),
        (
            lambda d: d["embedding"].update(mode="deployment", dimension=None),
            "embedding.dimension must be the size",
        ),
        (
            lambda d: d["embedding"].update(mode="vllm"),
            "embedding.mode must be gateway, local, deployment or cpu",
        ),
        (
            lambda d: d["llm"].update(mode="external"),
            "llm.mode external is no longer supported: a model comes from the "
            "project's LLM gateway",
        ),
        (
            lambda d: d["embedding"].update(mode="external"),
            "embedding.mode external is no longer supported",
        ),
        (
            lambda d: d["embedding"].update(mode="cpu", model=None, model_version=1),
            "embedding.model must name the Model Registry model",
        ),
        (
            lambda d: d["embedding"].update(mode="cpu"),
            "embedding.model_version must be the model's version",
        ),
        (
            lambda d: d["embedding"].update(mode="cpu", model_version="latest"),
            "embedding.model_version must be the model's version",
        ),
        (
            lambda d: d["embedding"].update(mode="cpu", model_version=1, dimension=0),
            "embedding.dimension must be the size of the model's vectors",
        ),
        (
            lambda d: d["embedding"].update(
                mode="cpu", model_version=1, query_prefix=["query: "]
            ),
            "embedding.query_prefix must be text",
        ),
        (lambda d: d["embedding"].update(request="v3"), "embedding.request"),
        (lambda d: d.pop("embedding"), "embedding"),
        (lambda d: d.update(mount_tables=True), "mount_tables"),
        (lambda d: d["sources"][0].update(schemas=["sales"]), "schemas"),
        (lambda d: d["sources"][0].update(table_regex="^x"), "table_regex"),
        (lambda d: d["sources"][0].pop("tables"), "tables must be"),
        (
            lambda d: d["sources"].append(
                {"data_source": "sales_mysql", "tables": "all"}
            ),
            "twice",
        ),
        (
            lambda d: d["sources"].append(
                {"data_source": "feature_groups", "tables": "all"}
            ),
            "may not be called",
        ),
        (lambda d: d["sources"].append({"name": "x"}), "either a data_source"),
        (
            lambda d: d["sources"][0].update(exclude=["x"]),
            "exclude goes with tables: all",
        ),
        (
            lambda d: d["sources"][0].update(tables="all", exclude="staging_*"),
            "exclude must be a list",
        ),
        (
            lambda d: d["sources"].append({"feature_groups": "all"}),
            "pick none beside it",
        ),
        (
            lambda d: d["sources"][1].update(exclude=["x"]),
            "exclude goes with feature_groups: all",
        ),
        (
            lambda d: d["sources"].extend(
                [{"feature_groups": "all"}, {"feature_groups": "all"}]
            ),
            "listed twice",
        ),
        (
            lambda d: d["sources"][1].update(feature_groups="every"),
            "a list or 'all'",
        ),
        (
            lambda d: d["semantic_project"].update(mode="LATEST"),
            "semantic_project.mode",
        ),
    ],
)
def test_a_mismatch_is_a_config_error(change, message: str) -> None:
    document = copy.deepcopy(DOCUMENT)
    change(document)
    with pytest.raises(ConfigError, match=message):
        parse(document)


def test_the_app_and_a_job_find_the_same_graph(tmp_path, monkeypatch) -> None:
    from auto_ontology.hopsworks import config

    mount = tmp_path / "hopsfs"
    system = mount / "Resources" / "sales-ontology"
    system.mkdir(parents=True)
    (system / "ontology.yaml").write_text("schema_version: 1\n")
    monkeypatch.setattr(config, "_HOPSFS_MOUNT", mount)

    monkeypatch.chdir(system)
    monkeypatch.delenv("ONTOLOGY_CONFIG", raising=False)
    from_app = config.graph_path(), config.store_root()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ONTOLOGY_CONFIG", "Resources/sales-ontology/ontology.yaml")
    from_job = config.graph_path(), config.store_root()

    system = system.resolve()
    assert from_app == from_job == (system / "relate.db", system / "relate" / "graph")


def _with_documents(entries: list, **llm: object) -> dict:
    document = copy.deepcopy(DOCUMENT)
    document["documents"] = entries
    document["llm"].update(llm)
    return document


def test_documents_entries_say_what_their_files_are() -> None:
    config = parse(
        _with_documents(
            [
                {
                    "path": "/Resources/handbooks/",
                    "kinds": ["guide", "glossary"],
                    "include": ["*.pdf"],
                    "exclude": ["drafts/*"],
                    "language": "sv",
                    "scan": True,
                    "role_addresses": ["Planering", "order-lgr"],
                    "removed": ["wwi_old.pdf"],
                    "added_by": " curator ",
                },
                {"path": "Resources/codes.xlsx", "kinds": ["glossary"]},
            ],
            vision_model="openai/gpt-5.4",
        )
    )
    assert config.documents == (
        DocumentsEntry(
            "Resources/handbooks",
            ("glossary", "guide"),
            ("*.pdf",),
            ("drafts/*",),
            "sv",
            True,
            ("planering", "order-lgr"),
            removed=("wwi_old.pdf",),
            added_by="curator",
        ),
        DocumentsEntry("Resources/codes.xlsx", ("glossary",)),
    )
    assert config.vision_model == "openai/gpt-5.4"
    assert parse(copy.deepcopy(DOCUMENT)).documents == ()
    assert parse(copy.deepcopy(DOCUMENT)).vision_model is None


@pytest.mark.parametrize(
    "entry",
    [
        {"path": "Resources/docs"},
        {"path": "Resources/docs", "kinds": []},
        {"path": "Resources/docs", "kinds": ["manual"]},
        {"path": "Resources/docs", "kinds": "glossary"},
    ],
)
def test_a_documents_entry_without_its_kinds_names_both(entry: dict) -> None:
    with pytest.raises(ConfigError, match="glossary, guide, both, policy or other"):
        parse(_with_documents([entry]))


def test_other_stands_alone_and_an_entry_may_leave_its_subdirectories() -> None:
    config = parse(
        _with_documents(
            [
                {"path": "Resources/wwi/notices", "kinds": ["other"]},
                {
                    "path": "Resources/wwi/handbooks",
                    "kinds": ["guide"],
                    "recursive": False,
                },
            ]
        )
    )
    notices, handbooks = config.documents
    assert (notices.kinds, notices.recursive) == (("other",), True)
    assert (handbooks.kinds, handbooks.recursive) == (("guide",), False)
    with pytest.raises(ConfigError, match="other stands alone"):
        parse(_with_documents([{"path": "Resources/x", "kinds": ["other", "guide"]}]))
    with pytest.raises(ConfigError, match="recursive must be true or false"):
        parse(
            _with_documents(
                [{"path": "Resources/x", "kinds": ["guide"], "recursive": "no"}]
            )
        )


def test_auto_stands_alone_in_an_entry_and_only_there() -> None:
    (entry,) = parse(
        _with_documents([{"path": "Resources/wwi/onboarding", "kinds": ["auto"]}])
    ).documents
    assert entry.kinds == ("auto",)
    with pytest.raises(ConfigError, match="auto stands alone"):
        parse(_with_documents([{"path": "Resources/x", "kinds": ["auto", "guide"]}]))
    assert kinds_problem(["auto"], auto=True) is None
    assert "glossary, guide, both, policy or other" in (kinds_problem(["auto"]) or "")
    assert kinds_problem(["policy"]) is None
    assert kinds_problem(["glossary", "policy"]) is None
    assert kinds_problem(["policy", "other"]) is not None


def test_an_adopted_semantic_project_names_its_root() -> None:
    document = copy.deepcopy(DOCUMENT)
    document["semantic_project"] = {
        "name": "orders_semantic",
        "root": "/Resources/semantic/orders/",
        "adopted": True,
    }
    project = parse(document).semantic_project
    assert (project.name, project.root, project.adopted) == (
        "orders_semantic",
        "Resources/semantic/orders",
        True,
    )
    own = parse(copy.deepcopy(DOCUMENT)).semantic_project
    assert (own.root, own.adopted) == (None, False)
    document["semantic_project"]["root"] = (
        "hdfs:///Projects/sales/Resources/semantic/orders/"
    )
    assert parse(document).semantic_project.root == "Resources/semantic/orders"


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"name": "s", "root": "Resources/s"}, "root and adopted: true go together"),
        ({"name": "s", "adopted": True}, "root and adopted: true go together"),
        ({"root": "Resources/s", "adopted": True}, "must name the adopted project"),
        ({"name": "s", "root": "Users/meb10000/s", "adopted": True}, "member's home"),
        (
            {"name": "s", "root": "/Projects/p/Users/u/s", "adopted": True},
            "member's home",
        ),
        ({"name": "s", "root": "/Projects/p/", "adopted": True}, "root path"),
        (
            {"name": "s", "root": "Resources/../Users", "adopted": True},
            "in the project",
        ),
        ({"name": "s", "root": "Resources/s", "adopted": "yes"}, "true or false"),
    ],
)
def test_an_adopted_semantic_project_outside_the_shared_project_is_refused(
    block: dict, message: str
) -> None:
    document = copy.deepcopy(DOCUMENT)
    document["semantic_project"] = block
    with pytest.raises(ConfigError, match=message):
        parse(document)


@pytest.mark.parametrize(
    "entries, message",
    [
        ({"path": "Resources/docs"}, "documents must be a list"),
        ([{"kinds": ["guide"]}], "needs a path"),
        ([{"path": "/", "kinds": ["guide"]}], "the path is empty"),
        (
            [{"path": "Resources/docs", "kinds": ["guide"], "scan": "yes"}],
            "scan must be true or false",
        ),
        (
            [{"path": "Resources/docs", "kinds": ["guide"], "include": "*.pdf"}],
            "include must be a list",
        ),
        (
            [{"path": "Resources/docs", "kinds": ["guide"], "kind": "guide"}],
            "unknown key kind",
        ),
        (
            [{"path": "Resources/docs", "kinds": ["guide"], "role_addresses": "x"}],
            "role_addresses must be a list of words",
        ),
        (
            [{"path": "Resources/docs", "kinds": ["guide"], "removed": "a.pdf"}],
            "removed must be a list of patterns",
        ),
        (
            [{"path": "Resources/docs", "kinds": ["guide"], "role_addresses": ["*"]}],
            "role_addresses must be a list of words",
        ),
        (
            [{"path": "Resources/docs", "kinds": ["guide"], "added_by": " "}],
            "added_by must name a member of the project",
        ),
        (
            [{"path": "Resources/docs", "kinds": ["guide"], "added_by": ["curator"]}],
            "added_by must name a member of the project",
        ),
        (
            [
                {
                    "path": "Resources/docs",
                    "kinds": ["guide"],
                    "role_addresses": ["anna berg@x.se"],
                }
            ],
            "role_addresses must be a list of words",
        ),
        (
            [
                {"path": "Resources/docs", "kinds": ["guide"]},
                {"path": "Resources/docs/", "kinds": ["glossary"]},
            ],
            "listed twice",
        ),
    ],
)
def test_a_documents_mismatch_is_a_config_error(entries, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse(_with_documents(entries))


@pytest.mark.parametrize(
    ("key", "pattern", "problem"),
    [
        ("include", "", "A pattern is empty."),
        ("exclude", "   ", "A pattern is empty."),
        ("include", "x" * 201, "A pattern is longer than 200 characters."),
        ("exclude", "📦" * 201, "A pattern is longer than 200 characters."),
        ("exclude", "drafts/\x00*", "holds a control character"),
        ("include", "notes\u0085*", "holds a control character"),
        ("include", "/Resources/*.pdf", "is absolute"),
        ("exclude", "../*", "leaves the directory with .."),
        ("include", "orders/../*.pdf", "leaves the directory with .."),
        ("include", "orders/..", "leaves the directory with .."),
        ("include", " \u00a0\t", "A pattern is empty."),
        ("exclude", "drafts/\t*", "holds a control character"),
    ],
)
def test_a_pattern_the_factory_refuses_names_its_entry(
    key: str, pattern: str, problem: str
) -> None:
    entry = {"path": "Resources/wwi_documents", "kinds": ["guide"], key: [pattern]}
    with pytest.raises(ConfigError) as refused:
        parse(_with_documents([entry]))
    assert "documents entry 'Resources/wwi_documents'" in str(refused.value)
    assert f"{key}: " in str(refused.value)
    assert problem in str(refused.value)


def test_saved_patterns_are_read_without_whitespace_at_their_ends() -> None:
    """No client saves a pattern with whitespace at an end now, and the
    loader stripped one before it checked patterns as written, so an older
    ontology.yaml's " *.md " keeps selecting the wwi Markdown files; one
    inside a pattern is part of it. An empty list restricts nothing."""
    from auto_ontology.documents.sources import selects

    longest = "*" + "x" * 199
    (entry,) = parse(
        _with_documents(
            [
                {
                    "path": "Resources/wwi_documents",
                    "kinds": ["guide"],
                    "include": [
                        f" {longest}",
                        " orders/..notes* ",
                        "\u00a0*.md\t",
                        "wwi order?guide*",
                    ],
                    "exclude": ["drafts/*\n", "📦" * 200],
                }
            ]
        )
    ).documents
    assert entry.include == (longest, "orders/..notes*", "*.md", "wwi order?guide*")
    assert entry.exclude == ("drafts/*", "📦" * 200)
    assert selects(entry, "Resources/wwi_documents/wwi_handbook.md")
    assert not selects(entry, "Resources/wwi_documents/drafts/wwi_handbook.md")

    (every,) = parse(
        _with_documents(
            [
                {
                    "path": "Resources/wwi_documents",
                    "kinds": ["guide"],
                    "include": [],
                    "exclude": [],
                }
            ]
        )
    ).documents
    assert (every.include, every.exclude) == ((), ())


def test_a_vision_model_is_a_name() -> None:
    with pytest.raises(ConfigError, match="llm.vision_model must name a model"):
        parse(_with_documents([], vision_model=""))


def test_the_systems_language_is_a_code() -> None:
    assert parse(copy.deepcopy(DOCUMENT)).language is None
    assert parse({**copy.deepcopy(DOCUMENT), "language": " SV "}).language == "sv"
    with pytest.raises(ConfigError, match="ISO 639-1"):
        parse({**copy.deepcopy(DOCUMENT), "language": "Swedish"})


def test_the_apps_text_is_english_unless_ui_names_another_language() -> None:
    assert parse(copy.deepcopy(DOCUMENT)).ui_language == "en"
    for language in ("en", "fr", "es", "de", "it"):
        document = {**copy.deepcopy(DOCUMENT), "ui": {"language": language}}
        assert parse(document).ui_language == language


@pytest.mark.parametrize(
    ("ui", "message"),
    [
        ({"language": "sv"}, "ui.language must be en, fr, es, de or it, not 'sv'"),
        ({"language": "French"}, "ui.language must be"),
        ("fr", "ui must be a mapping"),
        ({"language": "fr", "theme": "dark"}, "ui must be a mapping"),
    ],
)
def test_a_ui_language_the_app_has_no_catalog_for_is_refused(
    ui: object, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        parse({**copy.deepcopy(DOCUMENT), "ui": ui})
