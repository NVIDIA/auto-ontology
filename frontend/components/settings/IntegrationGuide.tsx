// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState, useSyncExternalStore, type ReactNode } from 'react';
import Image from 'next/image';
import { z } from 'zod';
import { Icon, IconName } from '@/common/icons';

import { Button, CopyButton } from '@/common/Button';
import { ButtonTheme, Size } from '@/enums/button';
import { useLocale } from './guide-locale';

import {
	clearAccountDebugEntries,
	useClearVersion,
	readClearVersion,
	migrateDebugEntries,
	selectionSchema,
	useDebugEntry,
} from './mcp-debug-storage';
import { OpenApiTester } from './OpenApiTester';
import { agentGuides, resources, openApiSpec, skills, tools } from './integration-guides';

const skillSchema = z.string().refine((name) => !name || skills.some(([skill]) => skill === name));
const subscribeOrigin = () => () => {};
const currentOrigin = () => window.location.origin;
const serverOrigin = () => '';
const card =
	'rounded-xl border border-zinc-200 bg-white p-4 text-left transition hover:border-brand/60 dark:border-zinc-700 dark:bg-zinc-900';
const toolButton =
	'shrink-0 rounded-lg px-3 py-2 text-left text-sm wrap-anywhere text-heading hover:bg-zinc-200/60 aria-pressed:bg-brand/15 aria-pressed:font-semibold aria-pressed:ring-1 aria-pressed:ring-brand/40 dark:hover:bg-zinc-800';
const selected = 'border-brand bg-brand/5 ring-1 ring-brand/40';
const logos: Record<string, string> = {
	Codex: 'codex',
	Claude: 'claude-color',
	Devin: 'devin',
	Cursor: 'cursor',
	WorkBuddy: 'workbuddy-color',
	豆包工作: 'doubao-color',
	千问办公: 'qwen-color',
};
const agentChangeEvent = 'ao:agent-guide:change';
const unsavedAgents = new Map<string, string>();
const defaultAgent = () => 'Codex';
function subscribeAgent(notify: () => void) {
	window.addEventListener('storage', notify);
	window.addEventListener(agentChangeEvent, notify);
	return () => {
		window.removeEventListener('storage', notify);
		window.removeEventListener(agentChangeEvent, notify);
	};
}

function useSelectedAgent(accountId: string) {
	const key = 'ao:agent-guide:v1:' + accountId;
	const agent = useSyncExternalStore(
		subscribeAgent,
		() => {
			try {
				const name = unsavedAgents.get(key) ?? localStorage.getItem(key);
				return name && Object.hasOwn(logos, name) ? name : defaultAgent();
			} catch {
				return unsavedAgents.get(key) ?? defaultAgent();
			}
		},
		defaultAgent,
	);
	const select = (name: string) => {
		try {
			localStorage.setItem(key, name);
			unsavedAgents.delete(key);
		} catch {
			unsavedAgents.set(key, name);
		}
		window.dispatchEvent(new Event(agentChangeEvent));
	};
	return [agent, select] as const;
}

const Snippet = ({ text, download }: { text: string; download?: boolean }) => (
	<div className="group flex items-start gap-2 rounded-lg border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-700 dark:bg-zinc-800">
		<pre className="min-w-0 flex-1 overflow-x-auto whitespace-pre-wrap break-all text-sm text-body">
			<code>
				{download ? (
					<a
						href={text}
						download
						className="underline decoration-zinc-300 underline-offset-4"
					>
						{text}
					</a>
				) : (
					text
				)}
			</code>
		</pre>
		<CopyButton text={text} className="shrink-0 opacity-100!" />
	</div>
);

const Section = ({ title, children }: { title: string; children: ReactNode }) => (
	<section className="space-y-4 rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-700 dark:bg-zinc-900">
		<h2 className="text-lg font-semibold tracking-tight text-heading">{title}</h2>
		{children}
	</section>
);

type GuideProps = { endpoint?: string; accountId: string };
export const IntegrationGuide = (props: GuideProps) => {
	const origin = useSyncExternalStore(subscribeOrigin, currentOrigin, serverOrigin);
	const resetVersion = useClearVersion('ao:mcp-debug:v1:' + props.accountId);
	if (!origin) return null;
	return (
		<GuideContent
			key={props.accountId + (props.endpoint ? resetVersion : '')}
			{...props}
			origin={origin}
		/>
	);
};

const GuideContent = ({ endpoint, accountId, origin }: GuideProps & { origin: string }) => {
	const { locale, t } = useLocale();
	const copy = (en: string, zh: string, ja: string) => ({ en, 'zh-CN': zh, ja })[locale];
	const mode = endpoint === undefined ? 'skill' : 'mcp';

	const jsonUrl = origin + openApiSpec;
	const [agentName, setAgent] = useSelectedAgent(accountId);
	const [skill, setSkill] = useDebugEntry('ao:skill-preview:v1:' + accountId, skillSchema, '');
	const storagePrefix = 'ao:mcp-debug:v1:' + accountId;
	const [migrationFailed, setMigrationFailed] = useState(false);
	useEffect(() => {
		if (mode !== 'mcp') return;
		queueMicrotask(() => {
			try {
				migrateDebugEntries(storagePrefix);
			} catch {
				setMigrationFailed(true);
			}
		});
	}, [mode, storagePrefix]);
	const version = readClearVersion(storagePrefix);
	const [selection, saveSelection, selectionFailed] = useDebugEntry(
		storagePrefix + ':selection',
		selectionSchema,
		{ tool: tools[0][0], operations: {} as Record<string, string> },
		() => version === readClearVersion(storagePrefix),
	);
	const { tool: toolName, operations: lastOperations } = selection;
	const activeTool = tools.find(([name]) => name === toolName);
	const operation = lastOperations[toolName] ?? activeTool?.[4][0] ?? tools[0][4][0];
	const [visited, setVisited] = useState<readonly string[]>([operation]);
	const clearAll = () => {
		if (
			!accountId ||
			!window.confirm(
				t(
					'Clear all local MCP debug records for this account, including the last selection, request parameters and results? This cannot be undone.',
				),
			)
		)
			return;
		try {
			clearAccountDebugEntries(storagePrefix);
			setMigrationFailed(false);
		} catch {
			setMigrationFailed(true);
		}
	};
	const selectOperation = (name: string, id: string) => {
		saveSelection({ tool: name, operations: { ...lastOperations, [name]: id } });
		setVisited((previous) => (previous.includes(id) ? previous : [...previous, id]));
	};
	const guides = agentGuides(endpoint ?? '', skill);
	const guide = guides.find((agent) => agent.name === agentName)![mode];
	return (
		<div className="min-h-0 min-w-0 flex-1 overflow-y-auto">
			<div className="mx-auto w-full min-w-0 max-w-5xl space-y-5 px-4 py-6 text-body sm:px-7">
				<header className="flex items-center gap-4 rounded-2xl border border-brand/20 bg-gradient-to-r from-brand/10 to-transparent p-5">
					<span className="rounded-xl bg-white p-3 text-brand shadow-sm dark:bg-zinc-800">
						<Icon
							name={endpoint ? IconName.Connection : IconName.Terms}
							className="size-6"
						/>
					</span>
					<div>
						<h1 className="text-2xl font-semibold tracking-tight text-heading">
							{t(endpoint ? 'MCP' : 'Skills')}
						</h1>
						<p className="mt-1 text-sm text-secondary">
							{endpoint
								? copy(
										'Connect an agent and test API operations.',
										'连接智能体，查看工具并测试接口。',
										'エージェントを接続して API をテストします。',
									)
								: copy(
										'Preview workflows and download a skill for your agent.',
										'预览技能内容，为智能体下载安装包。',
										'スキルの内容を確認してダウンロードできます。',
									)}
						</p>
					</div>
				</header>
				{endpoint ? (
					<>
						<Section title={copy('Connection details', '接入地址', '接続情報')}>
							<div className="grid gap-4 sm:grid-cols-2">
								<div className="space-y-2">
									<h3 className="text-sm font-semibold">MCP · Streamable HTTP</h3>
									<Snippet text={endpoint} />
								</div>
								<div className="space-y-2">
									<h3 className="text-sm font-semibold">
										OpenAPI JSON · MCP Gateway
									</h3>
									<Snippet text={jsonUrl} download />
								</div>
							</div>
							<p className="text-sm text-secondary">
								{copy(
									'Use an address reachable from the gateway or agent. MCP clients sign in with OAuth and dynamic client registration.',
									'请使用网关或智能体能够访问的地址。MCP 客户端通过 OAuth 动态客户端注册登录。',
									'ゲートウェイから到達可能な URL を使用してください。MCP 認証には OAuth 動的クライアント登録が必要です。',
								)}
							</p>
						</Section>
						<Section
							title={copy(
								'Tools and API testing',
								'工具与接口测试',
								'ツールと API テスト',
							)}
						>
							<div className="flex flex-wrap items-center justify-between gap-2">
								<p className="text-sm">
									{copy(
										'Drafts and responses stay in this browser after sign-out until cleared. Avoid entering secrets.',
										'请求草稿和响应会在退出账号后保留在此浏览器中，直到手动清除。请避免输入密钥。',
										'下書きと応答はサインアウト後も消去するまでこのブラウザーに残ります。秘密情報の入力は避けてください。',
									)}
								</p>
								<Button
									type="button"
									theme={ButtonTheme.DangerSubtle}
									size={Size.SMALL}
									onClick={clearAll}
								>
									{t('Clear all debug records')}
								</Button>
							</div>
							<div className="@container">
								<div className="grid h-[min(72vh,48rem)] min-h-80 grid-cols-[minmax(0,min(30%,13rem))_minmax(0,1fr)] overflow-hidden rounded-xl border border-zinc-200 dark:border-zinc-700">
									<nav
										aria-label={copy('MCP tools', 'MCP 工具', 'MCP ツール')}
										className="flex min-h-0 flex-col gap-1 overflow-auto border-r border-zinc-200 bg-zinc-50 p-1 sm:p-2 dark:border-zinc-700 dark:bg-zinc-950"
									>
										{tools.map(([name, , , , ids]) => (
											<button
												key={name}
												type="button"
												aria-pressed={name === toolName}
												onClick={() =>
													selectOperation(
														name,
														lastOperations[name] ?? ids[0],
													)
												}
												className={toolButton}
											>
												<code>{name}</code>
											</button>
										))}
										<button
											type="button"
											aria-pressed={!activeTool}
											onClick={() =>
												selectOperation('', lastOperations[''] ?? operation)
											}
											className={toolButton}
										>
											{copy(
												'All API operations',
												'全部 API 接口',
												'すべての API 操作',
											)}
										</button>
									</nav>
									<section
										aria-labelledby="operation-preview-title"
										className="min-h-0 min-w-0 overflow-auto"
									>
										{activeTool && (
											<header className="space-y-1 border-b border-zinc-200 px-4 py-3 dark:border-zinc-700">
												<h3 className="font-mono font-semibold wrap-anywhere text-heading">
													{activeTool[0]}
												</h3>
												<p className="text-sm text-secondary">
													{copy(
														activeTool[1],
														activeTool[2],
														activeTool[3],
													)}
												</p>
											</header>
										)}
										{(selectionFailed || migrationFailed) && (
											<p role="alert">
												{t(
													'Browser storage is unavailable or full. Changes may be lost on refresh.',
												)}
											</p>
										)}
										<OpenApiTester
											storagePrefix={storagePrefix}
											operationId={operation}
											allowedOperations={activeTool?.[4]}
											visitedOperations={visited}
											onOperationChange={(id) =>
												selectOperation(toolName, id)
											}
										/>
									</section>
								</div>
							</div>
						</Section>
					</>
				) : (
					<Section title={copy('Skill library', '技能目录', 'スキル一覧')}>
						<div className="grid gap-3 md:grid-cols-3">
							{skills.map(([name, en, zh, ja], i) => (
								<div
									className={
										card +
										' flex flex-col gap-2 ' +
										(skill === name ? selected : '')
									}
									key={name}
								>
									<Icon
										name={
											[
												IconName.Connection,
												IconName.Schema,
												IconName.Discovery,
											][i]
										}
										className="size-5 text-brand"
									/>
									<button
										type="button"
										aria-expanded={skill === name}
										onClick={() => setSkill(skill === name ? '' : name)}
										className="text-left font-mono text-sm font-semibold text-heading hover:underline"
									>
										{name}
									</button>
									<p className="flex-1 text-sm text-secondary">
										{copy(en, zh, ja)}
									</p>
									<div className="mt-2 flex flex-wrap items-center gap-3 text-sm">
										<button
											type="button"
											onClick={() => setSkill(skill === name ? '' : name)}
											aria-expanded={skill === name}
											className="rounded-md bg-brand/10 px-3 py-1.5 font-medium"
										>
											{skill === name
												? copy('Close preview', '收起预览', '閉じる')
												: copy('Preview', '预览', 'プレビュー')}
										</button>
										<a
											href={resources + '/' + name + '.zip'}
											download
											className="inline-flex items-center gap-1 text-secondary hover:underline"
										>
											<Icon name={IconName.Download} className="size-4" />
											ZIP
										</a>
									</div>
								</div>
							))}
						</div>
						{skill && (
							<iframe
								key={skill}
								data-account-id={accountId}
								title={skill}
								src={resources + '/' + skill + '.html'}
								className="h-[52vh] min-h-72 w-full rounded-xl border border-zinc-200 bg-white"
							/>
						)}
					</Section>
				)}
				<Section title={copy('Agent setup', '第三方智能体接入', 'エージェントの設定')}>
					<div className="@container">
						<div className="grid grid-cols-[3.5rem_minmax(0,1fr)] overflow-hidden rounded-xl border border-zinc-200 @md:grid-cols-[minmax(10rem,24%)_minmax(0,1fr)] dark:border-zinc-700">
							<div
								role="group"
								aria-label={copy('Agents', '智能体', 'エージェント')}
								className="flex flex-col gap-1 border-r border-zinc-200 bg-zinc-50 p-1 @md:p-2 dark:border-zinc-700 dark:bg-zinc-950"
							>
								{guides.map((agent) => (
									<button
										type="button"
										aria-pressed={agent.name === agentName}
										title={agent.name}
										aria-controls="agent-setup-detail"
										className={
											toolButton +
											' flex min-h-11 items-center justify-center gap-2 !px-1 @md:justify-start @md:!px-2'
										}
										key={agent.name}
										onClick={() => setAgent(agent.name)}
									>
										<span className="grid size-8 shrink-0 place-items-center rounded-lg bg-white">
											<Image
												unoptimized
												src={
													resources +
													'/logos/' +
													logos[agent.name] +
													'.svg'
												}
												alt=""
												width={24}
												height={24}
											/>
										</span>
										<span className="sr-only @md:not-sr-only">
											{agent.name}
										</span>
									</button>
								))}
							</div>
							<div
								id="agent-setup-detail"
								role="region"
								aria-labelledby="agent-setup-name"
								className="min-w-0 space-y-3 p-3 wrap-anywhere @md:p-5"
							>
								<h3 id="agent-setup-name" className="font-semibold text-heading">
									{agentName}
								</h3>
								<p className="text-sm leading-relaxed">
									{locale === 'zh-CN' ? guide.zh : guide.en}
								</p>
								{mode === 'skill' && (
									<code className="block text-sm wrap-anywhere">
										{skill || 'nvidia-ontology-query'}.zip
									</code>
								)}
								{guide.code && <Snippet text={guide.code} />}
							</div>
						</div>
					</div>
				</Section>
			</div>
		</div>
	);
};
