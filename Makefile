# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Hopsworks installs this package from git into the python-agent-pipeline
# environment or a clone of it; these targets cover local development only.

NDB := docker compose -f dev_tools/ndb/docker-compose.yml
TEST_ENV := MYSQL_HOST=127.0.0.1 MYSQL_PORT=33306 MYSQL_USER=root MYSQL_PASSWORD=ndbtest MYSQL_DB=ontology AUTO_ONTOLOGY_VDB=memory

# The relate CLI at the version of the relate-db package in uv.lock, which
# docker-images ships; the suite does not need it, vectors_timing.py compares
# its clone with a copy.
RELATE_VERSION := 1.7.0
RELATE_SHA256 := 9568b11f59f7755b77d0d4cb631d221cddedec65c47a3e3d287fa5d2dd5ca1e1
RELATE_BIN := dev_tools/bin/relate

.DEFAULT_GOAL := help

help:
	@echo "make ndb-up     Start the local NDB cluster the DAL tests run on"
	@echo "make ndb-down   Stop it and delete its data"
	@echo "make lint       Ruff check and format check"
	@echo "make relate-cli Download the relate CLI into dev_tools/bin"
	@echo "make test       The whole Python suite against the local NDB cluster"
	@echo "make openapi    Regenerate docs/openapi/backend.json"

ndb-up:
	$(NDB) up -d --wait

ndb-down:
	$(NDB) down -v

lint:
	uv run ruff check auto_ontology dev_tools
	uv run ruff format --check auto_ontology dev_tools

relate-cli: $(RELATE_BIN)

$(RELATE_BIN):
	mkdir -p $(dir $@)
	curl -fsSL -o $@.download https://github.com/relatedb/relate/releases/download/v$(RELATE_VERSION)/relate-linux-amd64
	echo "$(RELATE_SHA256)  $@.download" | sha256sum -c -
	chmod +x $@.download && mv $@.download $@

test:
	$(TEST_ENV) uv run pytest auto_ontology dev_tools -q

openapi:
	uv run python -m dev_tools.generate_backend_openapi

.PHONY: help ndb-up ndb-down lint relate-cli test openapi
