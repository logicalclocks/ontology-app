// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { requests } from './requests';
import type { AgentChange } from '@/types/agentChanges';

const path = (id: string) => `agent/changes/${encodeURIComponent(id)}`;

/** The changes the chat agent proposed, which only the member they are for decides. */
export const agentChangesApi = {
	read: (id: string) => requests.get<{ data: AgentChange }>(path(id)),
	confirm: (id: string) => requests.post<{ data: AgentChange }>(`${path(id)}/confirm`, {}),
	discard: (id: string) => requests.delete<{ data: AgentChange }>(path(id)),
};
