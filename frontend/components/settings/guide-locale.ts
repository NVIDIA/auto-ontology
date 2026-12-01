// SPDX-License-Identifier: Apache-2.0
import { useSyncExternalStore } from 'react';
import type { Locale } from '@/types/guide-locale';
const messages = {
	'Browser storage is unavailable or full. Changes may be lost on refresh.': {
		'zh-CN': '浏览器存储不可用或已满，刷新后可能丢失本次更改。',
		ja: 'ブラウザストレージが利用できないか容量不足です。再読み込みすると変更が失われる場合があります。',
	},
	MCP: { 'zh-CN': 'MCP', ja: 'MCP' },
	Skills: { 'zh-CN': '技能', ja: 'スキル' },
	Databases: { 'zh-CN': '数据库', ja: 'データベース' },
	Retry: { 'zh-CN': '重试', ja: '再試行' },
	Connections: { 'zh-CN': '连接', ja: '接続' },
	'Loading…': { 'zh-CN': '正在加载…', ja: '読み込み中…' },
	'OpenAPI tester': { 'zh-CN': 'OpenAPI 接口测试', ja: 'OpenAPI テスト' },
	'Semantic compilation status': {
		'zh-CN': '语义编译状态',
		ja: 'セマンティックコンパイルの状態',
	},
	'Download OpenAPI JSON': { 'zh-CN': '下载 OpenAPI JSON', ja: 'OpenAPI JSON をダウンロード' },
	'API operation': { 'zh-CN': '接口', ja: 'API 操作' },
	'Request parameters': { 'zh-CN': '请求参数', ja: 'リクエストパラメーター' },
	'Required parameter': { 'zh-CN': '必填', ja: '必須' },
	'Format JSON': { 'zh-CN': '格式化 JSON', ja: 'JSON を整形' },
	Automatic: { 'zh-CN': '自动', ja: '自動' },
	'Preview language': { 'zh-CN': '预览语言', ja: 'プレビュー言語' },
	'JSON request body': { 'zh-CN': 'JSON 请求体', ja: 'JSON リクエスト本文' },
	'Clear this operation': { 'zh-CN': '清除当前接口记录', ja: 'この操作の記録を消去' },
	'Clear all debug records': { 'zh-CN': '清除全部调试记录', ja: 'すべてのデバッグ記録を消去' },
	'Clear all local MCP debug records for this account, including the last selection, request parameters and results? This cannot be undone.':
		{
			'zh-CN':
				'确定清除当前账号在此浏览器中的全部 MCP 调试记录吗？上次选择的工具和接口、各接口的请求参数和测试结果都将被清除。此操作无法撤销。',
			ja: 'このアカウントのローカル MCP デバッグ記録をすべて消去しますか？前回のツールと操作の選択、各操作のリクエストパラメータと結果が消去されます。この操作は元に戻せません。',
		},
	'Run request': { 'zh-CN': '执行请求', ja: 'リクエストを実行' },
	'Sending request…': { 'zh-CN': '正在发送请求…', ja: 'リクエストを送信中…' },
	'API response': { 'zh-CN': '接口响应', ja: 'API レスポンス' },
	'Response body is empty.': { 'zh-CN': '响应正文为空。', ja: 'レスポンス本文が空です。' },
	'API definition': { 'zh-CN': '接口定义', ja: 'API 定義' },
	'Unable to load the OpenAPI document.': {
		'zh-CN': '无法加载 OpenAPI 文档。',
		ja: 'OpenAPI ドキュメントを読み込めませんでした。',
	},
	'This operation is available as documentation only.': {
		'zh-CN': '此接口仅供查看定义。',
		ja: 'この操作は定義のみ表示できます。',
	},
	'Enter a valid JSON request body.': {
		'zh-CN': '请输入有效的 JSON 请求体。',
		ja: '有効な JSON リクエスト本文を入力してください。',
	},
	'Enter a valid path parameter.': {
		'zh-CN': '请输入有效的路径参数。',
		ja: '有効なパスパラメーターを入力してください。',
	},
	'Unable to send the API request.': {
		'zh-CN': '无法发送 API 请求。',
		ja: 'API リクエストを送信できませんでした。',
	},
	'Enter a value for {name}.': {
		'zh-CN': '请填写 {name}。',
		ja: '{name} を入力してください。',
	},
	'Enter a JSON request body.': {
		'zh-CN': '请填写 JSON 请求体。',
		ja: 'JSON リクエスト本文を入力してください。',
	},
	'Check the request parameters or body.': {
		'zh-CN': '请检查请求参数或请求体。',
		ja: 'リクエストパラメーターまたは本文を確認してください。',
	},
	'Sign in again to run this request.': {
		'zh-CN': '请重新登录后执行此请求。',
		ja: 'このリクエストを実行するには、再度サインインしてください。',
	},
	'You do not have permission to run this request.': {
		'zh-CN': '你没有权限执行此请求。',
		ja: 'このリクエストを実行する権限がありません。',
	},
	'The requested resource was not found.': {
		'zh-CN': '未找到请求的资源。',
		ja: '要求されたリソースが見つかりませんでした。',
	},
	'This HTTP method is unavailable for the endpoint.': {
		'zh-CN': '此接口不支持该 HTTP 方法。',
		ja: 'このエンドポイントでは指定された HTTP メソッドを使用できません。',
	},
	'The request conflicts with the current resource state.': {
		'zh-CN': '请求与资源当前状态冲突。',
		ja: 'リクエストがリソースの現在の状態と競合しています。',
	},
	'Too many requests. Try again later.': {
		'zh-CN': '请求过于频繁，请稍后重试。',
		ja: 'リクエストが多すぎます。しばらくしてから再試行してください。',
	},
	'The API request timed out.': {
		'zh-CN': 'API 请求超时。',
		ja: 'API リクエストがタイムアウトしました。',
	},
	'The API service is temporarily unavailable.': {
		'zh-CN': 'API 服务暂时不可用。',
		ja: 'API サービスは一時的に利用できません。',
	},
	'The API server could not complete the request.': {
		'zh-CN': 'API 服务器未能完成请求。',
		ja: 'API サーバーでリクエストを完了できませんでした。',
	},
	'Request failed': { 'zh-CN': '请求失败', ja: 'リクエストに失敗しました' },
};
export type Message = keyof typeof messages;
const subscribe = (notify: () => void) => {
	window.addEventListener('languagechange', notify);
	return () => window.removeEventListener('languagechange', notify);
};
const browserLocale = (): Locale =>
	navigator.language.startsWith('zh')
		? 'zh-CN'
		: navigator.language.startsWith('ja')
			? 'ja'
			: 'en';
export function useLocale() {
	const locale = useSyncExternalStore(subscribe, browserLocale, (): Locale => 'en');
	const t = (message: Message, values?: { name: string }) => {
		const value = locale === 'en' ? message : messages[message][locale];
		return values ? value.replace('{name}', () => values.name) : value;
	};
	return { locale, t };
}
