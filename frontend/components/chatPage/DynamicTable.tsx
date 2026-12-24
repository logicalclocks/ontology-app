// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useMemo } from 'react';
import { Link } from 'react-router';
import type { ParsedTable, TableRow } from '@/lib/parseSqlResponse';
import { EmptyState } from '@/common/EmptyState';
import { Table, TABLE_THEAD_CLASSNAME } from '@/common/Table';
import { EmptyStateVariant } from '@/enums/emptyState';
import { usePagination } from '@/hooks/usePagination';
import { labelOf, useColumnLabels } from '@/lib/columnLabels';
import { t } from '@/lib/i18n';
import type { TableColumn } from '@/types/table';

type DynamicTableProps = {
	table: ParsedTable;
	/** Columns left out of the table. */
	hidden?: readonly string[];
	/** Where a row's `name` cell links to; null for no link. */
	linkOf?: (row: TableRow) => string | null;
};

const LINK_CLASS =
	'font-medium text-primary-strong underline-offset-2 outline-none hover:underline focus-visible:underline';

/** A result's rows, each column headed as the {@link ColumnLabels} around it call it. */
export const DynamicTable = ({ table, hidden, linkOf }: DynamicTableProps) => {
	const { rows } = table;
	const labels = useColumnLabels();
	const columns = useMemo(
		() => table.columns.filter((col) => !hidden?.includes(col)),
		[table.columns, hidden],
	);
	const { skip, pageSize, pagination } = usePagination({ totalItems: rows.length });
	// A fresh array every render would re-render `Table` on every parent render,
	// which chat result sets are large enough to feel.
	const pageRows = useMemo(() => rows.slice(skip, skip + pageSize), [rows, skip, pageSize]);

	const tableColumns = useMemo<TableColumn<TableRow>[]>(
		() =>
			columns.map((col) => ({
				key: col,
				header: labelOf(labels, col),
				truncate: true,
				maxWidthClass: 'max-w-[240px]',
				className: 'text-foreground',
				cell: (row) => {
					const href = col === 'name' && linkOf ? linkOf(row) : null;
					return href ? (
						<Link to={href} className={LINK_CLASS}>
							{row[col]}
						</Link>
					) : (
						row[col]
					);
				},
				title: (row) => row[col],
			})),
		[columns, linkOf, labels],
	);

	if (columns.length === 0 || rows.length === 0) {
		return <EmptyState variant={EmptyStateVariant.Inline} title={t('chat.table.noData')} />;
	}

	return (
		<Table
			columns={tableColumns}
			rows={pageRows}
			rowKey={(_, index) => String(index)}
			layout="auto"
			textClassName="text-xs"
			cellClassName="px-3 py-2"
			containerClassName="overflow-hidden rounded-md border border-border bg-card"
			theadClassName={`sticky top-0 ${TABLE_THEAD_CLASSNAME}`}
			bodyClassName="text-foreground"
			rowClassName="border-b border-border last:border-b-0 transition-colors hover:bg-accent"
			scrollClassName="max-h-[478px] overflow-auto"
			pagination={pagination}
		/>
	);
};
