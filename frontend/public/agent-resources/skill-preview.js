// SPDX-License-Identifier: Apache-2.0
const panels = document.querySelectorAll('article[data-file]');
const files = document.querySelectorAll('nav button[data-open]');
const directories = document.querySelectorAll('nav details[data-directory]');
const filename = document.querySelector('#filename');
const content = document.querySelector('main section');
const tree = document.querySelector('nav');
const account = window.frameElement?.dataset.accountId;
const storageKey = account && 'ao:skill-files:v1:' + JSON.stringify([account, location.pathname]);

function showFile(path, reveal) {
	if (!Array.from(files).some((file) => file.dataset.open === path)) return;
	for (const panel of panels) panel.hidden = panel.dataset.file !== path;
	for (const file of files) {
		if (file.dataset.open === path) {
			file.setAttribute('aria-current', 'true');
			if (reveal) {
				for (let parent = file.parentElement; parent; parent = parent.parentElement) {
					if (parent.tagName === 'DETAILS') parent.open = true;
				}
			}
		} else file.removeAttribute('aria-current');
	}
	filename.textContent = path;
	content.scrollTop = 0;
}

function save() {
	if (!storageKey) return;
	try {
		localStorage.setItem(
			storageKey,
			JSON.stringify({
				file: filename.textContent,
				closed: Array.from(directories)
					.filter((dir) => !dir.open)
					.map((dir) => dir.dataset.directory),
				contentTop: content.scrollTop,
				treeTop: tree.scrollTop,
			}),
		);
	} catch {
		// The preview remains usable when browser storage is unavailable.
	}
}

if (storageKey) {
	try {
		const saved = JSON.parse(localStorage.getItem(storageKey));
		if (saved) {
			showFile(saved.file, false);
			if (Array.isArray(saved.closed)) {
				for (const dir of directories)
					dir.open = !saved.closed.includes(dir.dataset.directory);
			}
			if (filename.textContent === saved.file && Number.isFinite(saved.contentTop))
				content.scrollTop = saved.contentTop;
			if (Number.isFinite(saved.treeTop)) tree.scrollTop = saved.treeTop;
		}
	} catch {
		// Use the bundled file and directory defaults for unreadable records.
	}
}

document.addEventListener('click', (event) => {
	const control = event.target.closest('[data-open]');
	if (!control) return;
	event.preventDefault();
	showFile(control.dataset.open, true);
	save();
});
for (const dir of directories) dir.addEventListener('toggle', save);
content.addEventListener('scroll', save, { passive: true });
tree.addEventListener('scroll', save, { passive: true });
