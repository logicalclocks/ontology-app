// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { AgentChat } from './AgentChat';

const FRAME = 'Chat with the ontology agent';

afterEach(() => {
	cleanup();
});

describe("the agent's chat", () => {
	it('frames the chat page', () => {
		render(<AgentChat page="agent-chat/" />);

		expect(screen.getByTitle(FRAME).getAttribute('src')).toBe('agent-chat/');
	});

	it('hands it a question to ask as it opens', () => {
		render(<AgentChat page="agent-chat/" ask="How many orders?" />);

		expect(screen.getByTitle(FRAME).getAttribute('src')).toBe(
			'agent-chat/?ask=How%20many%20orders%3F',
		);
	});
});
