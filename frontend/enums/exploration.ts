// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The views of the Exploration page: the two graph layers, and the Taxonomy
 * and Processes views of what documents state, offered when there is
 * something to show in them and always to a member who may edit the catalog.
 */
export enum ExplorationLayer {
	Semantic = 'semantic',
	Data = 'data',
	Taxonomy = 'taxonomy',
	Processes = 'processes',
}
