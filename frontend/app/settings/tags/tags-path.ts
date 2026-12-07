// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The URL of the Tags settings screen, and of one tag within it.
 *
 * Its own module so the list and the detail view can each import it without
 * importing each other — the list renders the detail, so a constant living in
 * either file would make the pair a cycle.
 */

export const TAGS_PATH = '/settings/tags';

/** Query param naming the open tag. Same name the Terms and catalog pages use. */
export const FOCUS_PARAM = 'focus';

/** A selected tag, as `/settings/tags?focus=<id>`. */
export const tagPath = (tagId: string): string =>
	`${TAGS_PATH}?${FOCUS_PARAM}=${encodeURIComponent(tagId)}`;

/** What separates the panel's content from its edges, wherever it is applied. */
export const TAGS_PANEL_PADDING = 'p-10';

const TAGS_PANEL_FRAME = 'min-h-0 min-w-0 flex-1 bg-surface-system ';

/**
 * The settings panel, which does **not** scroll itself.
 *
 * Both views inside it are read a page at a time, and the element that scrolls
 * is what an `IntersectionObserver` is rooted on — so it has to be the one
 * `InfiniteScroll` renders. A scrolling panel around a scrolling list would
 * leave the sentinel permanently inside its root's box, which reads as "the end
 * is in view" and would pull every page at once.
 *
 * The padding is therefore applied inside, by whatever scrolls: put on the
 * panel it would sit outside the scroll container and clip the rows sliding
 * past it.
 */
export const TAGS_PANEL_CLASSNAME = `${TAGS_PANEL_FRAME} flex flex-col`;

// The page holds as many rows as fit, so a tag list never scrolls. Heights in px:
// a body row is the Table's h-9 plus its 1px divider; the rest is what surrounds
// the rows — the panel's padding, the title, the toolbar, the pagination bar, the
// gaps between them, the card's borders and its header — plus a little slack.
// Nothing is counted under the pagination bar: it sits at the bottom of the
// column, and the panel's own 40px padding (counted in the 80 below) is the
// space under it.
export const TAG_ROW_HEIGHT = 37;
export const TAG_PAGE_CHROME = 80 + 28 + 36 + 40 + 3 * 20 + 2 + 33 + 8;
export const MIN_TAG_PAGE_SIZE = 5;
export const MAX_TAG_PAGE_SIZE = 50;
