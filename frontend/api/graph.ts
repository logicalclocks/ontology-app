// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { requests } from './requests';
import type { CypherAnswer, CypherRequest, CypherStores } from '@/types/graph';

export const graphApi = {
	stores: () => requests.get<CypherStores>('graph/stores'),
	/** One read-only Cypher statement; relate's message comes back as the error. */
	query: (body: CypherRequest) => requests.post<CypherAnswer>('graph/query', body),
};
