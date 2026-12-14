// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Unicode 15.0 / 15.1 full case folding (CaseFolding.txt Status C + F),
 * matching Python 3.12/3.13's `str.casefold()` across all Unicode code points
 * (`U+0000..U+10FFFF`). Status C + F did not change between Unicode 15.0 and
 * 15.1, so this matches every Python runtime supported by the backend
 * (`>=3.12,<3.14`) without depending on browser `toLowerCase()` locale or ICU
 * version differences.
 *
 * Generated from Python 3.12's `chr(cp).casefold()` over `range(0x110000)`.
 */
const CASEFOLD_RANGES: readonly (readonly [
	start: number,
	end: number,
	step: number,
	delta: number,
])[] = [
	[0x0041, 0x005a, 1, 32],
	[0x00c0, 0x00d6, 1, 32],
	[0x00d8, 0x00de, 1, 32],
	[0x0100, 0x012e, 2, 1],
	[0x0132, 0x0136, 2, 1],
	[0x0139, 0x0147, 2, 1],
	[0x014a, 0x0176, 2, 1],
	[0x0179, 0x017d, 2, 1],
	[0x0182, 0x0184, 2, 1],
	[0x0189, 0x018a, 1, 205],
	[0x01a0, 0x01a4, 2, 1],
	[0x01b1, 0x01b2, 1, 217],
	[0x01b3, 0x01b5, 2, 1],
	[0x01cb, 0x01db, 2, 1],
	[0x01de, 0x01ee, 2, 1],
	[0x01f2, 0x01f4, 2, 1],
	[0x01f8, 0x021e, 2, 1],
	[0x0222, 0x0232, 2, 1],
	[0x0246, 0x024e, 2, 1],
	[0x0370, 0x0372, 2, 1],
	[0x0388, 0x038a, 1, 37],
	[0x038e, 0x038f, 1, 63],
	[0x0391, 0x03a1, 1, 32],
	[0x03a3, 0x03ab, 1, 32],
	[0x03d8, 0x03ee, 2, 1],
	[0x03fd, 0x03ff, 1, -130],
	[0x0400, 0x040f, 1, 80],
	[0x0410, 0x042f, 1, 32],
	[0x0460, 0x0480, 2, 1],
	[0x048a, 0x04be, 2, 1],
	[0x04c1, 0x04cd, 2, 1],
	[0x04d0, 0x052e, 2, 1],
	[0x0531, 0x0556, 1, 48],
	[0x10a0, 0x10c5, 1, 7264],
	[0x13f8, 0x13fd, 1, -8],
	[0x1c83, 0x1c84, 1, -6210],
	[0x1c90, 0x1cba, 1, -3008],
	[0x1cbd, 0x1cbf, 1, -3008],
	[0x1e00, 0x1e94, 2, 1],
	[0x1ea0, 0x1efe, 2, 1],
	[0x1f08, 0x1f0f, 1, -8],
	[0x1f18, 0x1f1d, 1, -8],
	[0x1f28, 0x1f2f, 1, -8],
	[0x1f38, 0x1f3f, 1, -8],
	[0x1f48, 0x1f4d, 1, -8],
	[0x1f59, 0x1f5f, 2, -8],
	[0x1f68, 0x1f6f, 1, -8],
	[0x1fb8, 0x1fb9, 1, -8],
	[0x1fba, 0x1fbb, 1, -74],
	[0x1fc8, 0x1fcb, 1, -86],
	[0x1fd8, 0x1fd9, 1, -8],
	[0x1fda, 0x1fdb, 1, -100],
	[0x1fe8, 0x1fe9, 1, -8],
	[0x1fea, 0x1feb, 1, -112],
	[0x1ff8, 0x1ff9, 1, -128],
	[0x1ffa, 0x1ffb, 1, -126],
	[0x2160, 0x216f, 1, 16],
	[0x24b6, 0x24cf, 1, 26],
	[0x2c00, 0x2c2f, 1, 48],
	[0x2c67, 0x2c6b, 2, 1],
	[0x2c7e, 0x2c7f, 1, -10815],
	[0x2c80, 0x2ce2, 2, 1],
	[0x2ceb, 0x2ced, 2, 1],
	[0xa640, 0xa66c, 2, 1],
	[0xa680, 0xa69a, 2, 1],
	[0xa722, 0xa72e, 2, 1],
	[0xa732, 0xa76e, 2, 1],
	[0xa779, 0xa77b, 2, 1],
	[0xa77e, 0xa786, 2, 1],
	[0xa790, 0xa792, 2, 1],
	[0xa796, 0xa7a8, 2, 1],
	[0xa7b4, 0xa7c2, 2, 1],
	[0xa7c7, 0xa7c9, 2, 1],
	[0xa7d6, 0xa7d8, 2, 1],
	[0xab70, 0xabbf, 1, -38864],
	[0xff21, 0xff3a, 1, 32],
	[0x10400, 0x10427, 1, 40],
	[0x104b0, 0x104d3, 1, 40],
	[0x10570, 0x1057a, 1, 39],
	[0x1057c, 0x1058a, 1, 39],
	[0x1058c, 0x10592, 1, 39],
	[0x10594, 0x10595, 1, 39],
	[0x10c80, 0x10cb2, 1, 64],
	[0x118a0, 0x118bf, 1, 32],
	[0x16e40, 0x16e5f, 1, 32],
	[0x1e900, 0x1e921, 1, 34],
];

const CASEFOLD_SINGLE: readonly (readonly [from: number, to: number])[] = [
	[0x00b5, 0x03bc],
	[0x0178, 0x00ff],
	[0x017f, 0x0073],
	[0x0181, 0x0253],
	[0x0186, 0x0254],
	[0x0187, 0x0188],
	[0x018b, 0x018c],
	[0x018e, 0x01dd],
	[0x018f, 0x0259],
	[0x0190, 0x025b],
	[0x0191, 0x0192],
	[0x0193, 0x0260],
	[0x0194, 0x0263],
	[0x0196, 0x0269],
	[0x0197, 0x0268],
	[0x0198, 0x0199],
	[0x019c, 0x026f],
	[0x019d, 0x0272],
	[0x019f, 0x0275],
	[0x01a6, 0x0280],
	[0x01a7, 0x01a8],
	[0x01a9, 0x0283],
	[0x01ac, 0x01ad],
	[0x01ae, 0x0288],
	[0x01af, 0x01b0],
	[0x01b7, 0x0292],
	[0x01b8, 0x01b9],
	[0x01bc, 0x01bd],
	[0x01c4, 0x01c6],
	[0x01c5, 0x01c6],
	[0x01c7, 0x01c9],
	[0x01c8, 0x01c9],
	[0x01ca, 0x01cc],
	[0x01f1, 0x01f3],
	[0x01f6, 0x0195],
	[0x01f7, 0x01bf],
	[0x0220, 0x019e],
	[0x023a, 0x2c65],
	[0x023b, 0x023c],
	[0x023d, 0x019a],
	[0x023e, 0x2c66],
	[0x0241, 0x0242],
	[0x0243, 0x0180],
	[0x0244, 0x0289],
	[0x0245, 0x028c],
	[0x0345, 0x03b9],
	[0x0376, 0x0377],
	[0x037f, 0x03f3],
	[0x0386, 0x03ac],
	[0x038c, 0x03cc],
	[0x03c2, 0x03c3],
	[0x03cf, 0x03d7],
	[0x03d0, 0x03b2],
	[0x03d1, 0x03b8],
	[0x03d5, 0x03c6],
	[0x03d6, 0x03c0],
	[0x03f0, 0x03ba],
	[0x03f1, 0x03c1],
	[0x03f4, 0x03b8],
	[0x03f5, 0x03b5],
	[0x03f7, 0x03f8],
	[0x03f9, 0x03f2],
	[0x03fa, 0x03fb],
	[0x04c0, 0x04cf],
	[0x10c7, 0x2d27],
	[0x10cd, 0x2d2d],
	[0x1c80, 0x0432],
	[0x1c81, 0x0434],
	[0x1c82, 0x043e],
	[0x1c85, 0x0442],
	[0x1c86, 0x044a],
	[0x1c87, 0x0463],
	[0x1c88, 0xa64b],
	[0x1e9b, 0x1e61],
	[0x1fbe, 0x03b9],
	[0x1fec, 0x1fe5],
	[0x2126, 0x03c9],
	[0x212a, 0x006b],
	[0x212b, 0x00e5],
	[0x2132, 0x214e],
	[0x2183, 0x2184],
	[0x2c60, 0x2c61],
	[0x2c62, 0x026b],
	[0x2c63, 0x1d7d],
	[0x2c64, 0x027d],
	[0x2c6d, 0x0251],
	[0x2c6e, 0x0271],
	[0x2c6f, 0x0250],
	[0x2c70, 0x0252],
	[0x2c72, 0x2c73],
	[0x2c75, 0x2c76],
	[0x2cf2, 0x2cf3],
	[0xa77d, 0x1d79],
	[0xa78b, 0xa78c],
	[0xa78d, 0x0265],
	[0xa7aa, 0x0266],
	[0xa7ab, 0x025c],
	[0xa7ac, 0x0261],
	[0xa7ad, 0x026c],
	[0xa7ae, 0x026a],
	[0xa7b0, 0x029e],
	[0xa7b1, 0x0287],
	[0xa7b2, 0x029d],
	[0xa7b3, 0xab53],
	[0xa7c4, 0xa794],
	[0xa7c5, 0x0282],
	[0xa7c6, 0x1d8e],
	[0xa7d0, 0xa7d1],
	[0xa7f5, 0xa7f6],
];

const CASEFOLD_MULTI: readonly (readonly [from: number, folded: string])[] = [
	[0x00df, 'ss'],
	[0x0130, 'i\u0307'],
	[0x0149, '\u02bcn'],
	[0x01f0, 'j\u030c'],
	[0x0390, '\u03b9\u0308\u0301'],
	[0x03b0, '\u03c5\u0308\u0301'],
	[0x0587, '\u0565\u0582'],
	[0x1e96, 'h\u0331'],
	[0x1e97, 't\u0308'],
	[0x1e98, 'w\u030a'],
	[0x1e99, 'y\u030a'],
	[0x1e9a, 'a\u02be'],
	[0x1e9e, 'ss'],
	[0x1f50, '\u03c5\u0313'],
	[0x1f52, '\u03c5\u0313\u0300'],
	[0x1f54, '\u03c5\u0313\u0301'],
	[0x1f56, '\u03c5\u0313\u0342'],
	[0x1f80, '\u1f00\u03b9'],
	[0x1f81, '\u1f01\u03b9'],
	[0x1f82, '\u1f02\u03b9'],
	[0x1f83, '\u1f03\u03b9'],
	[0x1f84, '\u1f04\u03b9'],
	[0x1f85, '\u1f05\u03b9'],
	[0x1f86, '\u1f06\u03b9'],
	[0x1f87, '\u1f07\u03b9'],
	[0x1f88, '\u1f00\u03b9'],
	[0x1f89, '\u1f01\u03b9'],
	[0x1f8a, '\u1f02\u03b9'],
	[0x1f8b, '\u1f03\u03b9'],
	[0x1f8c, '\u1f04\u03b9'],
	[0x1f8d, '\u1f05\u03b9'],
	[0x1f8e, '\u1f06\u03b9'],
	[0x1f8f, '\u1f07\u03b9'],
	[0x1f90, '\u1f20\u03b9'],
	[0x1f91, '\u1f21\u03b9'],
	[0x1f92, '\u1f22\u03b9'],
	[0x1f93, '\u1f23\u03b9'],
	[0x1f94, '\u1f24\u03b9'],
	[0x1f95, '\u1f25\u03b9'],
	[0x1f96, '\u1f26\u03b9'],
	[0x1f97, '\u1f27\u03b9'],
	[0x1f98, '\u1f20\u03b9'],
	[0x1f99, '\u1f21\u03b9'],
	[0x1f9a, '\u1f22\u03b9'],
	[0x1f9b, '\u1f23\u03b9'],
	[0x1f9c, '\u1f24\u03b9'],
	[0x1f9d, '\u1f25\u03b9'],
	[0x1f9e, '\u1f26\u03b9'],
	[0x1f9f, '\u1f27\u03b9'],
	[0x1fa0, '\u1f60\u03b9'],
	[0x1fa1, '\u1f61\u03b9'],
	[0x1fa2, '\u1f62\u03b9'],
	[0x1fa3, '\u1f63\u03b9'],
	[0x1fa4, '\u1f64\u03b9'],
	[0x1fa5, '\u1f65\u03b9'],
	[0x1fa6, '\u1f66\u03b9'],
	[0x1fa7, '\u1f67\u03b9'],
	[0x1fa8, '\u1f60\u03b9'],
	[0x1fa9, '\u1f61\u03b9'],
	[0x1faa, '\u1f62\u03b9'],
	[0x1fab, '\u1f63\u03b9'],
	[0x1fac, '\u1f64\u03b9'],
	[0x1fad, '\u1f65\u03b9'],
	[0x1fae, '\u1f66\u03b9'],
	[0x1faf, '\u1f67\u03b9'],
	[0x1fb2, '\u1f70\u03b9'],
	[0x1fb3, '\u03b1\u03b9'],
	[0x1fb4, '\u03ac\u03b9'],
	[0x1fb6, '\u03b1\u0342'],
	[0x1fb7, '\u03b1\u0342\u03b9'],
	[0x1fbc, '\u03b1\u03b9'],
	[0x1fc2, '\u1f74\u03b9'],
	[0x1fc3, '\u03b7\u03b9'],
	[0x1fc4, '\u03ae\u03b9'],
	[0x1fc6, '\u03b7\u0342'],
	[0x1fc7, '\u03b7\u0342\u03b9'],
	[0x1fcc, '\u03b7\u03b9'],
	[0x1fd2, '\u03b9\u0308\u0300'],
	[0x1fd3, '\u03b9\u0308\u0301'],
	[0x1fd6, '\u03b9\u0342'],
	[0x1fd7, '\u03b9\u0308\u0342'],
	[0x1fe2, '\u03c5\u0308\u0300'],
	[0x1fe3, '\u03c5\u0308\u0301'],
	[0x1fe4, '\u03c1\u0313'],
	[0x1fe6, '\u03c5\u0342'],
	[0x1fe7, '\u03c5\u0308\u0342'],
	[0x1ff2, '\u1f7c\u03b9'],
	[0x1ff3, '\u03c9\u03b9'],
	[0x1ff4, '\u03ce\u03b9'],
	[0x1ff6, '\u03c9\u0342'],
	[0x1ff7, '\u03c9\u0342\u03b9'],
	[0x1ffc, '\u03c9\u03b9'],
	[0xfb00, 'ff'],
	[0xfb01, 'fi'],
	[0xfb02, 'fl'],
	[0xfb03, 'ffi'],
	[0xfb04, 'ffl'],
	[0xfb05, 'st'],
	[0xfb06, 'st'],
	[0xfb13, '\u0574\u0576'],
	[0xfb14, '\u0574\u0565'],
	[0xfb15, '\u0574\u056b'],
	[0xfb16, '\u057e\u0576'],
	[0xfb17, '\u0574\u056d'],
];

let cachedCasefoldMap: ReadonlyMap<number, string> | null = null;

const getCasefoldMap = (): ReadonlyMap<number, string> => {
	if (cachedCasefoldMap !== null) return cachedCasefoldMap;
	const map = new Map<number, string>();
	for (const [start, end, step, delta] of CASEFOLD_RANGES) {
		for (let cp = start; cp <= end; cp += step) {
			map.set(cp, String.fromCodePoint(cp + delta));
		}
	}
	for (const [from, to] of CASEFOLD_SINGLE) {
		map.set(from, String.fromCodePoint(to));
	}
	for (const [from, folded] of CASEFOLD_MULTI) {
		map.set(from, folded);
	}
	cachedCasefoldMap = map;
	return map;
};

/**
 * Perform exact Unicode full case folding (CaseFolding.txt Status C + F),
 * matching Python's `str.casefold()` (e.g. `I` -> `i`, `ı` -> `ı`, `Σ`/`ς` -> `σ`,
 * `ß`/`SS` -> `ss`, `İ` -> `i\u0307`, `ﬁ` -> `fi`).
 */
export const unicodeCasefold = (value: string): string => {
	const map = getCasefoldMap();
	let result = '';
	for (const ch of value) {
		const cp = ch.codePointAt(0);
		result += (cp !== undefined ? map.get(cp) : undefined) ?? ch;
	}
	return result;
};

const normalizeOracleSchemaName = (raw: string): string => {
	const trimmed = raw.trim();
	if (trimmed.length > 2 && trimmed.startsWith('"') && trimmed.endsWith('"')) {
		return trimmed.slice(1, -1);
	}
	return trimmed;
};

/**
 * Return the first pair of Oracle schema names that differ only in case, or
 * `null` when the selection has no case collision.
 *
 * Mirrors `validate_oracle_schemas` in `auto_ontology/connectors/oracle.py`:
 * the catalog keys schemas case-insensitively, so selecting both `HR` and
 * `"hr"` would collapse onto one key during ingestion.
 */
export const findOracleSchemaCaseConflict = (
	schemas: readonly string[],
): [string, string] | null => {
	const unique = Array.from(
		new Set(schemas.map(normalizeOracleSchemaName).filter((name) => name.length > 0)),
	).sort();

	const byFolded = new Map<string, string>();
	for (const name of unique) {
		const key = unicodeCasefold(name);
		const existing = byFolded.get(key);
		if (existing != null && existing !== name) {
			return [existing, name];
		}
		byFolded.set(key, name);
	}
	return null;
};

export const oracleSchemaConflictMessage = (schemas: readonly string[]): string | null => {
	const conflict = findOracleSchemaCaseConflict(schemas);
	if (conflict == null) return null;
	const [first, second] = conflict;
	return `Oracle schemas "${first}" and "${second}" differ only in case, and the catalog cannot hold both. Select only one of them.`;
};
