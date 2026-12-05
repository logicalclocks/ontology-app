// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router';
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { Placeholders } from '@/assets/images/placeholders';
import type { BreadcrumbItem } from '@/common/Breadcrumbs';
import { Button } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { Size, ButtonTheme } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { PageHeader } from '@/common/PageHeader';
import { InfiniteScroll } from '@/common/InfiniteScroll';
import { SkeletonCard } from '@/common/Skeleton';
import { SearchInput } from '@/common/SearchInput';
import { Tab, TabList } from '@/common/Tabs';
import { Text } from '@/common/Text';
import { TabsVariant } from '@/enums/tabs';
import { TermsView as View } from '@/enums/terms';
import { TextVariant } from '@/enums/text';
import { termsApi } from '@/api/terms';
import { useDebouncedValue } from '@/hooks/useDebouncedValue';
import { DEFAULT_PAGE_SIZE, useInfiniteList } from '@/hooks/useInfiniteList';
import { type ComposerEditValue } from '@/common/SinglePageComposer';
import { entitySidePanel } from '@/common/SidePanel';
import { Label } from '@/common/Label';
import { CertificationBadge } from '@/common/CertificationBadge';
import { ComposerColumnType, ComposerSectionKind } from '@/enums/datasources';
import { CertificationStatus } from '@/enums/certification';
import { useBreadcrumbTrail } from '@/contexts/BreadcrumbContext';
import { TagItemType } from '@/enums/tags';
import { ToastVariant } from '@/enums/toast';
import { attributeStatus } from '@/lib/certification';
import {
	TAGS_SECTION_ID,
	entityTagsSection,
	fetchTagOptions,
	stagedTagIds,
	syncTags,
} from '@/lib/tags';
import { sampleValuesEditable, sampleValuesReadOnlyHint } from '@/lib/column-types';
import { changedOwnerId, entityOwnerSection, findOwner } from '@/lib/owners';
import { fetchOwnerDirectory, ownerQueries } from '@/lib/queries/owners';
import { OwnerPermission } from '@/types/owners';
import { Permission } from '@/enums/auth';
import { useMe } from '@/hooks/useMe';
import { SinglePageView, type SinglePageFormat } from '@/common/SinglePageView';
import { Toast } from '@/common/Toast';
import { Toggle } from '@/common/Toggle';
import { OwnerLabel } from '@/common/OwnerLabel';
import type { Owner } from '@/types/owners';
import type { ColumnAttribute, Term, TermCount, TermDetail } from '@/types/terms';
import { CompactTermList } from './CompactTermList';
import { TermDocumentsSection } from './TermDocumentsSection';
import { TermEntitiesSection } from './TermEntitiesSection';
import { TermMetricsSection } from './TermMetricsSection';

const termFocusTrail = ({
	focusId,
	colAttrId,
	termName,
	colAttrName,
}: {
	focusId: string | null;
	colAttrId: string | null;
	termName?: string;
	colAttrName?: string;
}): BreadcrumbItem[] => {
	if (focusId == null) return [];

	const term: BreadcrumbItem = {
		label: termName ?? focusId,
		href: `/terms?focus=${encodeURIComponent(focusId)}`,
	};
	if (colAttrId != null) return [term, { label: colAttrName ?? colAttrId }];
	return [term];
};

type TermCardProps = {
	term: Term;
	owners: Owner[];
	columnAttributeCount: number;
	metricCount: number;
	relatedCount: number;
	certificationStatus: CertificationStatus;
	onClick: (term: Term) => void;
};

/** How many tag chips a card shows before the rest collapse to a count. */
const CARD_TAG_LIMIT = 2;

const LOADING_SKELETON_CLASSNAMES = [
	'',
	'',
	'hidden [@media(min-height:760px)]:block',
	'hidden [@media(min-height:960px)]:block',
] as const;

export const TermsLoadingSkeleton = () => (
	<div
		className="flex min-h-[calc(100dvh-11rem)] flex-col gap-4"
		role="status"
		aria-label="Loading terms"
	>
		{LOADING_SKELETON_CLASSNAMES.map((className, index) => (
			<SkeletonCard key={index} className={className} rows={4} />
		))}
	</div>
);

const TermCard = ({
	term,
	owners,
	columnAttributeCount,
	metricCount,
	relatedCount,
	certificationStatus,
	onClick,
}: TermCardProps) => {
	const tags = term.tags ?? [];
	const shownTags = tags.slice(0, CARD_TAG_LIMIT);
	const hiddenTagCount = tags.length - shownTags.length;
	return (
		<li
			role="button"
			tabIndex={0}
			onClick={() => onClick(term)}
			onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && onClick(term)}
			className="cursor-pointer rounded-lg border border-border bg-card p-5 transition-colors outline-none hover:border-ring focus-visible:ring-3 focus-visible:ring-ring/50"
		>
			{/* Card header */}
			<div className="flex items-start justify-between gap-3">
				<div className="min-w-0 space-y-0.5">
					<div className="flex min-w-0 items-center gap-2">
						<Icon name={IconName.Terms} className="h-4 w-4 shrink-0 text-foreground" />
						<Text as="h2" text={term.name} variant={TextVariant.CardTitle} fill />
					</div>
					{term.synonyms && term.synonyms.length > 0 && (
						<Text
							as="p"
							text={term.synonyms.join(', ')}
							variant={TextVariant.Caption}
						/>
					)}
				</div>
				<div className="flex shrink-0 flex-wrap items-center justify-end gap-2">
					<span className="inline-flex items-center gap-1 text-sm font-semibold text-foreground">
						<Icon name={IconName.Tag} className="h-4 w-4" />
						Tags
					</span>
					{shownTags.length === 0 ? (
						<span className="text-sm text-muted-foreground">None</span>
					) : (
						shownTags.map((tag) => <Label key={tag.id} label={tag.name} />)
					)}
					{hiddenTagCount > 0 ? (
						<span className="text-xs text-muted-foreground">+{hiddenTagCount}</span>
					) : null}
					<OwnerLabel owner={findOwner(owners, term.owner_id)} />
					<CertificationBadge status={certificationStatus} />
				</div>
			</div>

			<div className="mt-2">
				{term.description != null && term.description.trim() !== '' ? (
					<Text as="p" text={term.description} lines={3} variant={TextVariant.Body} />
				) : (
					<p className="text-sm italic text-muted-foreground">No Description Available</p>
				)}
			</div>

			{/* Four-column section */}
			<div className="mt-4 grid grid-cols-4 gap-0 overflow-hidden rounded-lg border border-border">
				{/* Column Attributes */}
				<div className="border-r border-border">
					<div className="border-b border-border px-4 py-2.5">
						<span className="text-xs font-semibold text-muted-foreground">
							Column Attributes
						</span>
					</div>
					<div className="flex items-center">
						<span className="flex w-full items-center justify-between px-4 py-3 text-sm text-foreground">
							<span>Column Attributes</span>
							<span className="ml-1.5 font-medium text-foreground">
								{columnAttributeCount}
							</span>
						</span>
					</div>
				</div>

				{/* Metrics */}
				<div className="border-r border-border">
					<div className="border-b border-border px-4 py-2.5">
						<span className="text-xs font-semibold text-muted-foreground">Metrics</span>
					</div>
					<div className="flex items-center">
						<span className="flex w-full items-center justify-between px-4 py-3 text-sm text-foreground">
							<span>Metrics</span>
							<span className="ml-1.5 font-medium text-foreground">
								{metricCount}
							</span>
						</span>
					</div>
				</div>

				{/* Related Terms */}
				<div className="border-r border-border">
					<div className="border-b border-border px-4 py-2.5">
						<span className="text-xs font-semibold text-muted-foreground">
							Related Terms
						</span>
					</div>
					<div className="flex items-center justify-between px-4 py-3 text-sm text-foreground">
						<span>Related Terms</span>
						<span className="font-medium text-foreground">{relatedCount}</span>
					</div>
				</div>
			</div>
		</li>
	);
};

/**
 * Per-card badge numbers, keyed by term id. The list endpoint sends them
 * alongside each page and only for that page's terms, so they accumulate as
 * pages load rather than replacing one another.
 */
type TermBadgeCounts = {
	columnAttributes: Map<string, number>;
	metrics: Map<string, number>;
	related: Map<string, number>;
};

const EMPTY_BADGE_COUNTS: TermBadgeCounts = {
	columnAttributes: new Map(),
	metrics: new Map(),
	related: new Map(),
};

const withCounts = (held: Map<string, number>, rows: TermCount[] | undefined) => {
	const merged = new Map(held);
	for (const { term_id: termId, count } of rows ?? []) merged.set(termId, count);
	return merged;
};

export const TermsView = () => {
	const navigate = useNavigate();
	// The tag picker's options come from the shared cache rather than a read of
	// this page's own, so opening a term after a column attribute doesn't ask
	// for the vocabulary twice.
	const queryClient = useQueryClient();
	const { can } = useMe();
	const { data: owners = [] } = useQuery(ownerQueries.all());
	const [searchParams] = useSearchParams();
	const focusId = searchParams.get('focus');
	const colAttrId = searchParams.get('colAttr');
	// The glossary unless the URL asks for the Terms that only stand for a table.
	const view = searchParams.get('view') === View.Data ? View.Data : View.Glossary;
	const [viewTotals, setViewTotals] = useState<Partial<Record<View, number>>>({});

	const [columnAttrs, setColumnAttrs] = useState<ColumnAttribute[]>([]);
	const [badgeCounts, setBadgeCounts] = useState<TermBadgeCounts>(EMPTY_BADGE_COUNTS);
	const [hasLoadedTerms, setHasLoadedTerms] = useState(false);
	const [searchQuery, setSearchQuery] = useState('');
	const debouncedSearchQuery = useDebouncedValue(searchQuery.trim(), 1000);
	const [compact, setCompact] = useState(false);
	const [notCertified, setNotCertified] = useState(false);
	// The search, view and filter of the list on screen, which a response in
	// `fetchTermsPage` compares with its own.
	const listKey = JSON.stringify([debouncedSearchQuery, view, notCertified]);
	const listKeyRef = useRef(listKey);
	useEffect(() => {
		listKeyRef.current = listKey;
	}, [listKey]);
	/**
	 * The focused term as the single-term endpoint returned it. A term opened by
	 * link isn't necessarily on the pages the list has loaded, so the detail
	 * fetch below is what the header and the edit form fall back to.
	 */
	const [focusedTermDetail, setFocusedTermDetail] = useState<TermDetail | null>(null);
	const [termEpoch, setTermEpoch] = useState(0);
	const [columnAttrsEpoch, setColumnAttrsEpoch] = useState(0);
	const [termEditing, setTermEditing] = useState(false);
	const [columnAttrEditing, setColumnAttrEditing] = useState(false);
	const [columnAttrEditError, setColumnAttrEditError] = useState<string | null>(null);
	// Every write that saves on its own rather than through the Save toolbar --
	// the certification dropdowns -- reports its failure here.
	const [writeError, setWriteError] = useState<string | null>(null);

	const [prevFocusId, setPrevFocusId] = useState(focusId);
	const [prevColAttrId, setPrevColAttrId] = useState(colAttrId);
	if (focusId !== prevFocusId || colAttrId !== prevColAttrId) {
		setPrevFocusId(focusId);
		setPrevColAttrId(colAttrId);
		setTermEditing(false);
		setColumnAttrEditing(false);
		setColumnAttrEditError(null);
		setWriteError(null);
		// Leaving the term drops the detail copy; moving between terms keeps the
		// old one on screen until the new term's fetch lands.
		if (focusId == null) setFocusedTermDetail(null);
	}
	// An attribute deep-link (`?focus=&colAttr=`) skips the term single-page
	// fetch, so the header would otherwise fall back to the term id. Load the
	// term whenever an attribute page is open.
	useEffect(() => {
		if (focusId == null) return;
		if (colAttrId == null) return;

		const termId = focusId;
		let cancelled = false;
		void termsApi.get(termId).then((res) => {
			if (cancelled || res.error || res.data == null) return;
			setFocusedTermDetail(res.data);
		});
		return () => {
			cancelled = true;
		};
	}, [focusId, colAttrId]);

	const fetchTermsPage = useCallback(
		async (skip: number, limit: number) => {
			const query = debouncedSearchQuery;
			const key = listKey;
			const res = await termsApi.list({
				...(query ? { query } : {}),
				view,
				...(notCertified ? { certified: false } : {}),
				skip,
				limit,
			});
			if (res.error) return { error: res.message ?? 'Failed to load terms' };

			// A newer search, view or filter may have started while this request
			// was in flight. `useInfiniteList` already drops a late `items`/`total`
			// response by request id; the totals and badge counts have no such
			// guard of their own, so a stale response merged in here would show
			// counts for a list that is no longer on screen.
			if (listKeyRef.current === key) {
				if (res.view_totals) setViewTotals(res.view_totals);
				setBadgeCounts((held) => {
					const base = skip === 0 ? EMPTY_BADGE_COUNTS : held;
					return {
						columnAttributes: withCounts(
							base.columnAttributes,
							res.column_attribute_counts,
						),
						metrics: withCounts(base.metrics, res.metric_counts),
						related: withCounts(base.related, res.related_counts),
					};
				});
			}
			setHasLoadedTerms(true);
			return { items: res.terms ?? [], total: res.total ?? 0 };
		},
		[debouncedSearchQuery, view, notCertified, listKey],
	);

	const {
		items: terms,
		setItems: setTerms,
		isLoading: loading,
		isLoadingMore: loadingMoreTerms,
		error,
		hasMore: hasMoreTerms,
		loadMore: loadMoreTerms,
		reload: reloadTerms,
	} = useInfiniteList(fetchTermsPage, {
		pageSize: DEFAULT_PAGE_SIZE,
		itemKey: (term) => term.id,
	});

	/**
	 * Applies a saved change to both copies of a term: the card in the list
	 * behind this page, and the detail copy the header falls back to when the
	 * term isn't on a page the list has loaded.
	 */
	const patchTerm = useCallback(
		(termId: string, patch: Partial<Term>) => {
			setTerms((prev) =>
				prev.map((term) => (term.id === termId ? { ...term, ...patch } : term)),
			);
			setFocusedTermDetail((prev) => (prev?.id === termId ? { ...prev, ...patch } : prev));
		},
		[setTerms],
	);

	const handleCardClick = useCallback(
		(term: Term) => {
			navigate(`/terms?focus=${encodeURIComponent(term.id)}`);
		},
		[navigate],
	);

	const handleColumnAttrEditSave = async (payload: Record<string, ComposerEditValue>) => {
		if (focusedColAttr == null || focusId == null) {
			return { error: true, message: 'Column attribute not found' };
		}
		setColumnAttrEditError(null);
		const description =
			typeof payload.description === 'string'
				? payload.description
				: (focusedColAttr.description ?? '');
		const name =
			typeof payload.name === 'string' ? payload.name.trim() : focusedColAttr.name.trim();
		if (!name) {
			return { error: true, message: 'Column attribute name cannot be blank' };
		}
		const sampleValues = Array.isArray(payload.sample_values)
			? payload.sample_values.map((value) => String(value))
			: (focusedColAttr.sample_values ?? []);
		const previousSampleValues = focusedColAttr.sample_values ?? [];

		const patch: {
			name?: string;
			description?: string;
			sample_values?: string[];
		} = {};
		if (name !== focusedColAttr.name.trim()) {
			patch.name = name;
		}
		if (description !== (focusedColAttr.description ?? '')) {
			patch.description = description;
		}
		const sampleValuesChanged =
			sampleValues.length !== previousSampleValues.length ||
			sampleValues.some((value, index) => value !== previousSampleValues[index]);
		if (sampleValuesChanged) {
			patch.sample_values = sampleValues;
		}
		const nextTagIds = stagedTagIds(payload[TAGS_SECTION_ID]);
		if (Object.keys(patch).length === 0 && nextTagIds == null) {
			return { error: false };
		}

		if (Object.keys(patch).length > 0) {
			const res = await termsApi.updateColumnAttribute(focusId, focusedColAttr.id, patch);
			if (res.error) {
				return { error: true, message: res.message ?? 'Failed to update column attribute' };
			}
			setColumnAttrs((prev) =>
				prev.map((attr) =>
					attr.id === focusedColAttr.id
						? {
								...attr,
								name: res.data.name,
								description: res.data.description,
								sample_values: res.data.sample_values ?? sampleValues,
							}
						: attr,
				),
			);
		}

		if (nextTagIds != null) {
			const { error: tagError, tags } = await syncTags({
				type: TagItemType.ColumnAttribute,
				itemId: focusedColAttr.id,
				current: focusedColAttr.tags ?? [],
				nextIds: nextTagIds,
			});
			// What the attribute carries now, which is what the *next* save has
			// to diff against. Applied here rather than left to the refetch
			// below, which lands a round trip later: re-opening Edit before it
			// does would otherwise measure the change against the tags this
			// save already replaced. On a partial failure this is whatever
			// landed, so it holds either way.
			setColumnAttrs((prev) =>
				prev.map((attr) => (attr.id === focusedColAttr.id ? { ...attr, tags } : attr)),
			);
			if (tagError != null) {
				setColumnAttrsEpoch((prev) => prev + 1);
				return { error: true, message: tagError };
			}
		}

		setColumnAttrsEpoch((prev) => prev + 1);
		return { error: false };
	};

	const handleTermEditSave = async (payload: Record<string, ComposerEditValue>) => {
		if (focusedTerm == null || focusId == null) {
			return { error: true, message: 'Term not found' };
		}

		const name =
			typeof payload.name === 'string' ? payload.name.trim() : focusedTerm.name.trim();
		if (!name) {
			return { error: true, message: 'Term name cannot be blank' };
		}

		const description =
			typeof payload.description === 'string'
				? payload.description
				: (focusedTerm.description ?? '');

		const patch: { name?: string; description?: string; owner_id?: string | null } = {};
		if (name !== focusedTerm.name.trim()) {
			patch.name = name;
		}
		if (description !== (focusedTerm.description ?? '')) {
			patch.description = description;
		}
		const nextOwner = changedOwnerId(payload.owner_id, focusedTerm.owner_id);
		if (nextOwner !== undefined) patch.owner_id = nextOwner;
		const nextTagIds = stagedTagIds(payload[TAGS_SECTION_ID]);
		if (Object.keys(patch).length === 0 && nextTagIds == null) {
			return { error: false };
		}

		if (Object.keys(patch).length > 0) {
			const res = await termsApi.update(focusId, patch);
			if (res.error) {
				return { error: true, message: res.message ?? 'Failed to update term' };
			}
			patchTerm(focusId, {
				name: res.data.name,
				description: res.data.description,
				owner_id: res.data.owner_id,
			});
		}

		if (nextTagIds != null) {
			const { error: tagError, tags } = await syncTags({
				type: TagItemType.Term,
				itemId: focusId,
				current: (focusedTermDetail?.id === focusId ? focusedTermDetail.tags : null) ?? [],
				nextIds: nextTagIds,
			});
			// The baseline the next save diffs against, and what the list card
			// draws. `patchTerm` writes both copies, so going back to the list
			// shows the chips this save just landed.
			patchTerm(focusId, { tags });
			if (tagError != null) {
				// Some of the writes may have landed, and the text edit — if
				// there was one — is already saved, so the refetch has to
				// happen even on this failure.
				setTermEpoch((prev) => prev + 1);
				return { error: true, message: tagError };
			}
		}

		setTermEpoch((prev) => prev + 1);
		return { error: false };
	};

	const applyTermCertification = (termId: string, certification: CertificationStatus | null) => {
		if (certification == null) return;
		patchTerm(termId, { certification });
	};

	// Certification changes save immediately (independent of the text Save
	// toolbar). `id` is `'name'` or `'description'`; both map to the matching
	// `*_certified` flag on the backend PATCH endpoints.
	const handleTermCertificationChange = async (id: string, certified: boolean) => {
		if (focusId == null) return;
		const payload =
			id === 'name' ? { name_certified: certified } : { description_certified: certified };
		const res = await termsApi.update(focusId, payload);
		if (res.error) {
			setWriteError(res.message ?? 'Failed to update certification');
			return;
		}
		setWriteError(null);
		patchTerm(focusId, {
			name_certified: res.data.name_certified,
			description_certified: res.data.description_certified,
			certification: res.data.certification,
		});
		setTermEpoch((prev) => prev + 1);
	};

	// Attributes carry a single top-level certification flag, so the `id`
	// argument (name/description) from the composer control is ignored.
	const handleColumnAttrCertificationChange = async (_id: string, certified: boolean) => {
		if (focusId == null || focusedColAttr == null) return;
		const res = await termsApi.updateColumnAttribute(focusId, focusedColAttr.id, {
			certified,
		});
		if (res.error) {
			setWriteError(res.message ?? 'Failed to update certification');
			return;
		}
		setWriteError(null);
		setColumnAttrs((prev) =>
			prev.map((attr) =>
				attr.id === focusedColAttr.id
					? {
							...attr,
							certified: res.data.certified,
						}
					: attr,
			),
		);
		applyTermCertification(focusId, res.term_certification);
		setColumnAttrsEpoch((prev) => prev + 1);
	};

	// Certification dropdowns in the attribute table save immediately. Each
	// one is offered only when the caller may edit that attribute, and the
	// epoch bump refetches the term page (`treeDataEpoch={termEpoch}`).
	const handleTermTableCertificationChange = async (
		sectionId: string,
		rowId: string,
		certified: boolean,
	) => {
		if (sectionId === 'column_attributes') {
			if (focusId == null) return;
			const res = await termsApi.updateColumnAttribute(focusId, rowId, { certified });
			if (res.error) {
				setWriteError(res.message ?? 'Failed to update certification');
				return;
			}
			setWriteError(null);
			setColumnAttrs((prev) =>
				prev.map((attr) =>
					attr.id === rowId ? { ...attr, certified: res.data.certified } : attr,
				),
			);
			applyTermCertification(focusId, res.term_certification);
			setTermEpoch((prev) => prev + 1);
		}
	};

	const handleDataTableRowClick = useCallback(
		(sectionId: string, rowId: string) => {
			if (focusId == null) return;
			if (sectionId === 'column_attributes') {
				navigate(
					`/terms?focus=${encodeURIComponent(focusId)}&colAttr=${encodeURIComponent(rowId)}`,
				);
			}
		},
		[focusId, navigate],
	);

	const getColumnAttributeSinglePage = useCallback(
		async (attrId: string): Promise<SinglePageFormat> => {
			if (focusId == null) {
				return {
					sections: [],
					header: { header: { title: 'Column Attribute Not Found' } },
				};
			}
			const [res, tagOptions, ownerDirectory, termRes] = await Promise.all([
				termsApi.getColumnAttributes(focusId),
				fetchTagOptions(queryClient),
				fetchOwnerDirectory(queryClient),
				termsApi.get(focusId),
			]);
			const attrs = res.error ? [] : (res.data ?? []);
			const attr = attrs.find((a) => a.id === attrId);
			if (attr == null) {
				return {
					sections: [],
					header: { header: { title: 'Column Attribute Not Found' } },
				};
			}
			setColumnAttrs(attrs);

			const primaryColumn = attr.primary_column ?? null;
			const referencedColumns = attr.referenced_columns ?? [];
			// Sample values live on the owning Column, so its declared SQL type is
			// what decides whether they can be edited here.
			const samplesEditable = sampleValuesEditable(attr.datatype);

			return {
				header: {
					header: {
						title: attr.name,
						icon: IconName.Key,
						titleEditable: true,
						certification: { certified: attr.certified, showLabel: true },
					},
				},
				sections: [
					{
						type: ComposerSectionKind.TEXT_CARD,
						id: 'description',
						title: 'Description',
						body: attr.description ?? '',
						editable: true,
					},
					{
						type: ComposerSectionKind.TAG_LIST,
						id: 'sample_values',
						title: 'Sample Values',
						values: Array.isArray(attr.sample_values) ? attr.sample_values : [],
						editable: samplesEditable,
						hint: samplesEditable ? undefined : sampleValuesReadOnlyHint(attr.datatype),
					},
					{
						type: ComposerSectionKind.ENTITY_CHIPS,
						id: 'primary_column',
						title: 'Primary Column',
						entities: primaryColumn
							? [
									{
										id: primaryColumn.id,
										name: `${primaryColumn.table_name}.${primaryColumn.column_name}`,
										focusId: [
											primaryColumn.db_id,
											primaryColumn.schema_id,
											primaryColumn.table_id,
											primaryColumn.id,
										].join('|'),
									},
								]
							: [],
					},
					{
						type: ComposerSectionKind.ENTITY_CHIPS,
						id: 'referenced_columns',
						title: 'Referenced Columns',
						entities: referencedColumns.map((col) => ({
							id: col.id,
							name: `${col.table_name}.${col.column_name}`,
							focusId: [col.db_id, col.schema_id, col.table_id, col.id].join('|'),
						})),
					},
				],
				leftPanel: entitySidePanel({
					owner: entityOwnerSection(
						termRes.error ? null : termRes.data.owner_id,
						ownerDirectory,
						OwnerPermission.catalog,
						false,
						'Term Owner',
					),
					tags: entityTagsSection(attr.tags, tagOptions),
					activity: attr,
				}),
			};
		},
		[focusId, queryClient],
	);

	const getSinglePage = useCallback(
		async (termId: string): Promise<SinglePageFormat> => {
			const [res, attrsRes, tagOptions, ownerDirectory] = await Promise.all([
				termsApi.get(termId),
				termsApi.getColumnAttributes(termId),
				fetchTagOptions(queryClient),
				fetchOwnerDirectory(queryClient),
			]);
			if (res.error || !res.data) {
				return {
					sections: [],
					header: { header: { title: 'Term Not Found' } },
				};
			}
			const term = res.data;
			const termAttrs = attrsRes?.data ?? [];
			// The header reads this when the term isn't on a page the list loaded,
			// which is the normal case for a link straight into a term.
			setFocusedTermDetail(term);
			const relatedTerms = term.related_terms ?? [];
			// Populate the columnAttrs cache from this term's own attributes
			// (fetched per-term above) rather than a global list: the Terms
			// list endpoint only returns counts, not the attribute nodes
			// themselves, to avoid pulling every attribute in the graph on
			// every page load. This keeps breadcrumb titles working once the
			// user has opened this term's detail page.
			setColumnAttrs(termAttrs);

			return {
				header: {
					header: {
						title: term.name,
						icon: IconName.Terms,
						titleEditable: true,
						certification: { certified: term.name_certified },
						// Same server-rolled-up value the list card shows, so the two
						// can't disagree.
						status: term.certification,
					},
				},
				sections: [
					{
						type: ComposerSectionKind.TEXT_CARD,
						id: 'description',
						title: 'Description',
						body: term.description ?? '',
						editable: true,
						certification: { certified: term.description_certified },
					},
					{
						type: ComposerSectionKind.TAG_LIST,
						id: 'synonyms',
						title: 'Synonyms',
						values: term.synonyms ?? [],
					},
					{
						type: ComposerSectionKind.ENTITY_CHIPS,
						id: 'entities',
						title: 'Entities',
						entities: (term.tables ?? []).map((table) => ({
							id: table.id,
							name: table.name,
							focusId: [table.db_id, table.schema_id, table.id].join('|'),
						})),
					},
					{
						type: ComposerSectionKind.RELATED_TERMS_CHIPS,
						id: 'related_terms',
						title: 'Related Terms',
						terms: relatedTerms.map((t) => ({
							id: t.id,
							name: t.name,
						})),
					},
					{
						type: ComposerSectionKind.DATA_TABLE,
						id: 'column_attributes',
						title: 'Column Attributes',
						rowIdKey: 'id',
						layout: 'fixed',
						columns: [
							{ key: 'name', label: 'Attribute Name', width: 'w-1/3' },
							{ key: 'description', label: 'Description', truncate: true },
							{
								key: 'certification',
								label: 'Certification',
								type: ComposerColumnType.CERTIFICATION,
								align: 'center',
								width: 'w-44',
							},
						],
						rows: termAttrs.map((attr) => ({
							id: attr.id,
							name: attr.name,
							description: attr.description ?? '',
							certification: attributeStatus(attr),
						})),
					},
				],
				leftPanel: entitySidePanel({
					owner: entityOwnerSection(
						term.owner_id,
						ownerDirectory,
						OwnerPermission.catalog,
						true,
						'Term Owner',
					),
					tags: entityTagsSection(term.tags, tagOptions),
					activity: term,
				}),
			};
		},
		[queryClient],
	);

	const listedTerm = focusId != null ? (terms.find((t) => t.id === focusId) ?? null) : null;
	const focusedTerm =
		(focusId != null && focusedTermDetail?.id === focusId ? focusedTermDetail : null) ??
		listedTerm;
	const focusedColAttr =
		colAttrId != null ? (columnAttrs.find((attr) => attr.id === colAttrId) ?? null) : null;

	useBreadcrumbTrail(
		termFocusTrail({
			focusId,
			colAttrId,
			termName: focusedTerm?.name ?? focusedColAttr?.term_name,
			colAttrName: focusedColAttr?.name,
		}),
	);

	const canEditCatalog = can(Permission.CatalogEdit);
	const canEditFocusedTerm = canEditCatalog;
	const canEditFocusedColAttr = canEditCatalog;
	const canCertifyAttributeRow = (): boolean => canEditCatalog;

	if (focusId != null && colAttrId != null) {
		const colAttrTitle = focusedColAttr?.name ?? colAttrId;
		return (
			<div className="flex h-full w-full flex-col bg-background">
				<main className="flex min-h-0 flex-1 flex-col overflow-y-auto">
					<SinglePageView
						key={colAttrId}
						dataId={colAttrId}
						getSinglePage={getColumnAttributeSinglePage}
						treeDataEpoch={columnAttrsEpoch}
						headerActions={
							<>
								{columnAttrEditing || !canEditFocusedColAttr ? null : (
									<Button
										theme={ButtonTheme.Primary}
										size={Size.REGULAR}
										type="button"
										onClick={() => {
											setColumnAttrEditError(null);
											setColumnAttrEditing(true);
										}}
										aria-label={`Edit ${colAttrTitle}`}
										title="Edit"
									>
										<Icon name={IconName.Pencil} className="h-3.5 w-3.5" />
										Edit
									</Button>
								)}
							</>
						}
						isEditing={columnAttrEditing}
						onPatchEdits={handleColumnAttrEditSave}
						onSave={() => {
							setColumnAttrEditing(false);
							setColumnAttrEditError(null);
						}}
						onCancel={() => {
							setColumnAttrEditing(false);
							setColumnAttrEditError(null);
						}}
						onCertificationChange={handleColumnAttrCertificationChange}
					/>
				</main>
				<Toast
					open={columnAttrEditError != null || writeError != null}
					message={columnAttrEditError ?? writeError ?? ''}
					variant={ToastVariant.Error}
					onClose={() => {
						setColumnAttrEditError(null);
						setWriteError(null);
					}}
				/>
			</div>
		);
	}

	if (focusId != null) {
		return (
			<div className="flex h-full w-full flex-col bg-background">
				<main className="flex min-h-0 flex-1 flex-col overflow-y-auto">
					<SinglePageView
						key={focusId}
						dataId={focusId}
						getSinglePage={getSinglePage}
						treeDataEpoch={termEpoch}
						headerActions={
							<>
								{termEditing || !canEditFocusedTerm ? null : (
									<Button
										theme={ButtonTheme.Primary}
										size={Size.REGULAR}
										type="button"
										onClick={() => {
											setTermEditing(true);
										}}
									>
										<Icon name={IconName.Pencil} className="h-3.5 w-3.5" />
										Edit
									</Button>
								)}
							</>
						}
						isEditing={termEditing}
						onPatchEdits={handleTermEditSave}
						onSave={() => {
							setTermEditing(false);
						}}
						onCancel={() => {
							setTermEditing(false);
						}}
						onDataTableRowClick={handleDataTableRowClick}
						onCertificationChange={handleTermCertificationChange}
						onDataTableCertificationChange={handleTermTableCertificationChange}
						canCertifyDataTableRow={canCertifyAttributeRow}
					/>
					<TermDocumentsSection
						key={`documents-${focusId}`}
						termId={focusId}
						canDecide={canEditCatalog}
						onOpenTerm={(termId) =>
							navigate(`/terms?focus=${encodeURIComponent(termId)}`)
						}
					/>
					<TermMetricsSection key={focusId} termId={focusId} />
					<TermEntitiesSection
						key={focusId}
						termId={focusId}
						canEdit={canEditFocusedTerm}
					/>
				</main>
				<Toast
					open={writeError != null}
					message={writeError ?? ''}
					variant={ToastVariant.Error}
					onClose={() => setWriteError(null)}
				/>
			</div>
		);
	}

	return (
		<div className="flex h-full w-full flex-col bg-background">
			<PageHeader
				title="Terms"
				icon={IconName.Terms}
				description="The business vocabulary: what each term means, which columns and metrics carry it, and what documents state about it."
			/>

			<InfiniteScroll
				className="flex-1 px-6 py-6"
				onLoadMore={loadMoreTerms}
				isLoading={loadingMoreTerms}
				hasMore={hasMoreTerms}
				// Only a failed *first* page is shown below — a failed later page
				// keeps the cards already loaded and gets its own retry control
				// instead (see `error` on `InfiniteScroll`).
				error={terms.length > 0 ? error : null}
			>
				<div className="mb-4">
					<TabList label="Terms views" variant={TabsVariant.Segmented}>
						{[
							{ id: View.Glossary, label: 'Glossary' },
							{ id: View.Data, label: 'Terms from data' },
						].map((tab) => (
							<Tab
								key={tab.id}
								selected={view === tab.id}
								variant={TabsVariant.Segmented}
								onClick={() =>
									navigate(tab.id === View.Data ? '/terms?view=data' : '/terms')
								}
							>
								{tab.label}
								{viewTotals[tab.id] != null && (
									<span className="text-muted-foreground">
										{viewTotals[tab.id]}
									</span>
								)}
							</Tab>
						))}
					</TabList>
					<p className="mt-2 text-xs text-muted-foreground">
						{view === View.Glossary
							? 'The organisation’s own vocabulary: the Terms its documents define beside the tables’ own, and any Term a person edited or certified.'
							: 'Terms that stand for a table, made by compile. A definition a document gives one shows on its page; it joins the glossary when a person edits or certifies it. The semantic layer needs them.'}
					</p>
				</div>

				{hasLoadedTerms && (
					<div className="mb-6 flex flex-wrap items-center gap-x-5 gap-y-2">
						<SearchInput
							value={searchQuery}
							onChange={setSearchQuery}
							placeholder="Search Terms…"
							aria-label="Search terms"
							className="min-w-64 flex-1"
						/>
						<div className="flex items-center gap-2 text-sm text-foreground">
							<Toggle
								checked={notCertified}
								onChange={setNotCertified}
								aria-label="Not certified"
							/>
							Not certified
						</div>
						<div className="flex items-center gap-2 text-sm text-foreground">
							<Toggle checked={compact} onChange={setCompact} aria-label="Compact" />
							Compact
						</div>
					</div>
				)}

				{loading && <TermsLoadingSkeleton />}

				{!loading && error != null && terms.length === 0 && (
					<div className="mx-auto max-w-lg rounded-lg border border-destructive/30 bg-card px-8 py-10 text-center shadow-xl dark:shadow-none">
						<h2 className="text-lg font-semibold tracking-tight text-destructive-foreground">
							Couldn&apos;t load terms
						</h2>
						<pre className="mt-4 max-w-full overflow-x-auto rounded-lg border border-destructive/20 bg-destructive/10 p-3 text-left text-xs text-destructive-foreground/80">
							{error}
						</pre>
						{/* `reload`, not `loadMore`: a failed first page leaves
						    nothing fetched, so `loadMore` sees the list as ended
						    and returns without asking for anything. */}
						<div className="mt-4 flex justify-center">
							<Button
								theme={ButtonTheme.Secondary}
								size={Size.SMALL}
								type="button"
								onClick={reloadTerms}
							>
								Retry
							</Button>
						</div>
					</div>
				)}

				{!loading && error == null && terms.length === 0 && (
					<EmptyState
						illustration={<Placeholders.NoTerms />}
						title={
							debouncedSearchQuery
								? 'No Terms Match Your Search'
								: notCertified
									? 'Every Term Is Certified'
									: view === View.Glossary
										? 'No Glossary Yet'
										: 'No Terms Created Yet'
						}
						description={
							!debouncedSearchQuery && !notCertified && view === View.Glossary
								? 'No document defines a Term of its own and nobody has edited or certified one. The Terms that stand for tables are under Terms from data.'
								: undefined
						}
						action={
							!debouncedSearchQuery && !notCertified && view === View.Glossary
								? {
										label: 'Terms from data',
										onClick: () => navigate('/terms?view=data'),
									}
								: undefined
						}
					/>
				)}

				{!loading && terms.length > 0 && compact && (
					<CompactTermList
						key={`${view}|${debouncedSearchQuery}|${notCertified}`}
						terms={terms}
						canEdit={canEditCatalog}
						onOpen={handleCardClick}
						onChanged={reloadTerms}
					/>
				)}

				{!loading && terms.length > 0 && !compact && (
					<ul className="flex flex-col gap-4">
						{terms.map((term) => (
							<TermCard
								key={term.id}
								term={term}
								owners={owners}
								columnAttributeCount={
									badgeCounts.columnAttributes.get(term.id) ?? 0
								}
								metricCount={badgeCounts.metrics.get(term.id) ?? 0}
								relatedCount={badgeCounts.related.get(term.id) ?? 0}
								certificationStatus={term.certification}
								onClick={handleCardClick}
							/>
						))}
					</ul>
				)}
			</InfiniteScroll>
		</div>
	);
};
