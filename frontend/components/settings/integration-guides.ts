// SPDX-License-Identifier: Apache-2.0

export const resources = '/agent-resources';
export const openApiSpec = resources + '/auto-ontology-api.json';

export const tools = [
	[
		'search_terms',
		'Search the business glossary.',
		'搜索业务术语表。',
		'ビジネス用語集を検索します。',
		['get_api_terms'],
	],
	[
		'get_term',
		'Read a term, its synonyms and relationships.',
		'查看术语、同义词及关系。',
		'用語、同義語、関連を確認します。',
		['get_api_terms_term_id_'],
	],
	[
		'get_term_columns',
		'List the columns mapped to a term.',
		'列出术语映射到的列。',
		'用語に紐づく列を一覧表示します。',
		['get_api_terms_term_id_column_attributes'],
	],
	[
		'get_term_sql_attributes',
		'List the SQL attributes of a term.',
		'列出术语的 SQL 属性。',
		'用語の SQL 属性を一覧表示します。',
		['get_api_terms_term_id_sql_attributes'],
	],
	[
		'get_sql_attribute',
		'Read a SQL attribute and its expression.',
		'查看 SQL 属性及其表达式。',
		'SQL 属性とその式を確認します。',
		['get_api_sql_attributes_attr_id_'],
	],
	[
		'describe_table',
		'Find glossary terms and stored queries for a table.',
		'查看表关联的业务术语及已保存查询。',
		'テーブルに関連する用語と保存済みのクエリを確認します。',
		['get_api_exploration_tables_table_id_details'],
	],
	[
		'check_answerable',
		'Check whether the semantic layer covers a question.',
		'检查语义层能否覆盖问题。',
		'質問がセマンティック層でカバーされているか確認します。',
		['post_api_question_entity_coverage'],
	],
	[
		'check_readiness',
		'Check semantic compilation and data connectivity.',
		'检查语义编译和数据连接。',
		'セマンティックコンパイルとデータ接続の状態を確認します。',
		['get_api_semantic_compilation_status', 'get_api_connections', 'get_api_datasources_dbs'],
	],
	[
		'ask_question',
		'Return an answer, generated SQL and result rows.',
		'返回答案、生成的 SQL 和结果行。',
		'回答、生成された SQL、結果の行を取得します。',
		['post_api_chat_completions'],
	],
] as const;

export const toolOperationLabels = {
	get_api_semantic_compilation_status: 'Semantic compilation status',
	get_api_connections: 'Connections',
	get_api_datasources_dbs: 'Databases',
} as const;

export const skills = [
	[
		'nvidia-ontology-setup',
		'Install, connect data sources and verify readiness.',
		'部署实例、连接数据源并验证就绪状态。',
		'インスタンスを設定し、データソースへの接続と準備状態を確認します。',
	],
	[
		'nvidia-ontology-management',
		'Model, verify and publish the semantic layer.',
		'建模、验证并发布语义层。',
		'セマンティック層をモデル化し、検証して公開します。',
	],
	[
		'nvidia-ontology-query',
		'Query via MCP or REST and validate SQL, rows and answers.',
		'通过 MCP 或 REST 查询并验证 SQL、结果行和答案。',
		'MCP または REST で問い合わせ、SQL・結果行・回答を検証します。',
	],
] as const;

type Guide = {
	en: string;
	zh: string;

	code?: string;
};

export const agentGuides = (endpoint: string, selectedSkill: string) => {
	const skill = skills.find(([name]) => name === selectedSkill)?.[0] ?? 'nvidia-ontology-query';
	const url = "'" + endpoint.replaceAll("'", "'\\''") + "'";
	const cursorConfig = JSON.stringify(
		{ mcpServers: { 'auto-ontology': { url: endpoint } } },
		null,
		2,
	);

	return [
		{
			name: 'Codex',
			mcp: {
				en: 'Run these commands and finish sign-in in the browser.',
				zh: '运行以下指令并在浏览器中完成登录。',

				code: `codex mcp add auto-ontology --url ${url}\ncodex mcp login auto-ontology`,
			},
			skill: {
				en: `Run in your project to install for Codex, then mention $${skill} in a session.`,
				zh: `在项目目录运行，安装后在会话中输入 $${skill}。`,

				code: `mkdir -p .agents/skills && unzip ${skill}.zip -d .agents/skills`,
			},
		},
		{
			name: 'Claude',
			mcp: {
				en: 'In Claude Code, run the command and use /mcp to sign in. In Claude Desktop or web, add the URL under Customize → Connectors if custom connectors are available.',
				zh: 'Claude Code 中运行命令，再通过 /mcp 登录。Claude 桌面版或网页版可在「自定义 → 连接器」中添加 URL（需支持自定义连接器）。',

				code: `claude mcp add --transport http auto-ontology ${url}`,
			},
			skill: {
				en: `Install for Claude Code and invoke /${skill}. In Claude desktop or web, upload the complete skill as a ZIP under Customize → Skills if uploads are available.`,
				zh: `为 Claude Code 安装后输入 /${skill}。Claude 桌面版或网页版若开放上传，可在「自定义 → 技能」中导入完整 Skill 的 ZIP。`,

				code: `mkdir -p .claude/skills && unzip ${skill}.zip -d .claude/skills`,
			},
		},
		{
			name: 'Devin',
			mcp: {
				en: 'In Customize → MCPs, add a custom MCP using HTTP and OAuth. Choose Personal access and connect your account.',
				zh: '在「Customize → MCPs」中添加自定义 MCP，选择 HTTP、OAuth 和 Personal 访问范围，再连接个人账号。',
			},
			skill: {
				en: `For Devin CLI, copy the complete skill folder into .devin/skills/ in your project and invoke /${skill}. For cloud Devin, install a compatible skill plugin from Customize → Plugins.`,
				zh: `使用 Devin CLI 时，将完整技能目录复制到项目的 .devin/skills/，再输入 /${skill}。使用云端 Devin 时，从「Customize → Plugins」安装兼容的技能插件。`,
			},
		},
		{
			name: 'Cursor',
			mcp: {
				en: 'Merge this entry into .cursor/mcp.json or ~/.cursor/mcp.json, then connect and sign in from Cursor settings.',
				zh: '将此条目合并到 .cursor/mcp.json 或 ~/.cursor/mcp.json，然后在 Cursor 设置中连接并登录。',

				code: cursorConfig,
			},
			skill: {
				en: `Install for Cursor, then start a new Agent conversation and select /${skill}.`,
				zh: `为 Cursor 安装后，新建 Agent 会话并选择 /${skill}。`,

				code: `mkdir -p .cursor/skills && unzip ${skill}.zip -d .cursor/skills`,
			},
		},
		{
			name: 'WorkBuddy',
			mcp: {
				en: 'Open Connectors → Custom Connector, enter the URL, and complete OAuth if your edition supports dynamic client registration.',
				zh: '打开「连接器 → 自定义连接器」并填写地址。如果当前版本支持 OAuth 动态客户端注册，按提示授权。',
			},
			skill: {
				en: 'Open Experts · Skills · Connectors → Skills and use local import to upload the complete skill ZIP.',
				zh: '打开「专家 · 技能 · 连接器 → 技能」，通过本地导入上传完整 Skill 的 ZIP。',
			},
		},
		{
			name: '豆包工作',
			mcp: {
				en: 'In a Doubao plugin project, set the remote OAuth MCP URL in the root mcp.json and validate the connection in the Doubao Open Platform debugger.',
				zh: '在豆包插件项目根目录的 mcp.json 中配置远程 OAuth MCP 地址，并在豆包开放平台调试授权。',
			},
			skill: {
				en: 'Include the complete skill under skills/ in a Doubao plugin. Upload the plugin ZIP through the Open Platform and install it once approved for your scope.',
				zh: '将完整 Skill 放入豆包插件的 skills/ 目录，按豆包开放平台指引上传插件 ZIP，审核通过后在对应范围内安装。',
			},
		},
		{
			name: '千问办公',
			mcp: {
				en: 'In Extensions → Connectors, add a custom MCP with this URL. Confirm the selected OAuth mode supports dynamic client registration.',
				zh: '在「扩展 → 连接器」添加自定义 MCP 并填写地址，确认所选 OAuth 模式支持动态客户端注册。',
			},
			skill: {
				en: 'If enabled by your organization, upload the complete skill in Enterprise Space, install it in your workspace and enable it in a conversation.',
				zh: '企业空间开放上传权限时，上传完整 Skill，安装到当前工作空间并在会话中启用。',
			},
		},
	] satisfies Array<{ name: string; mcp: Guide; skill: Guide }>;
};
