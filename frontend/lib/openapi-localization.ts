// SPDX-License-Identifier: Apache-2.0

import type { Locale } from '@/types/guide-locale';

type LocalizedCopy = readonly [english: string, simplifiedChinese: string, japanese: string];

const readCopy = (locale: Locale, copy?: LocalizedCopy) =>
	copy?.[{ en: 0, 'zh-CN': 1, ja: 2 }[locale]];

// Concise UI descriptions keyed by operation ID. The original spec remains available for
// complete contracts, permission details, and response schemas.
const descriptions: Record<string, LocalizedCopy> = {
	get_api_acronyms: [
		'List acronyms, newest first. Providing name checks whether that acronym exists.',
		'按创建时间倒序列出缩写。提供 name 时只检查该缩写是否存在。',
		'略語を新しい順に一覧表示します。name を指定すると、その略語の存在を確認します。',
	],
	post_api_acronyms: [
		'Create a uniquely named acronym with an optional expansion.',
		'创建名称唯一的缩写，可填写其全称。',
		'一意の名前で略語を作成します。展開形は任意です。',
	],
	delete_api_acronyms_id_: [
		'Permanently delete an acronym. A successful request returns 204.',
		'永久删除指定缩写。成功时返回 204。',
		'指定した略語を完全に削除します。成功時は 204 を返します。',
	],
	patch_api_acronyms_id_: [
		'Update the supplied acronym name or expansion.',
		'更新指定缩写的名称或全称，只修改请求中提供的字段。',
		'指定した略語の名前や展開形を更新します。指定した項目だけが変わります。',
	],
	get_api_analytics: [
		'Read usage analytics. Requires permission to view analytics.',
		'查看使用分析报表，需要使用分析的读取权限。',
		'利用分析レポートを取得します。分析の閲覧権限が必要です。',
	],
	get_api_api_tokens: [
		'List your API token metadata. A browser session is required.',
		'列出自己的 API 令牌元数据，需要浏览器会话。',
		'自分の API トークンのメタデータを取得します。ブラウザーセッションが必要です。',
	],
	post_api_api_tokens: [
		'Create an API token with your permissions and an optional expiration. The plaintext token is returned once.',
		'创建具有当前用户权限的 API 令牌，可设过期时间。令牌明文只返回一次。',
		'自分の権限で API トークンを発行します。有効期限は任意で、平文は発行時に一度だけ返します。',
	],
	delete_api_api_tokens_id_: [
		'Immediately and permanently revoke one of your API tokens.',
		'立即且永久撤销自己的一个 API 令牌。',
		'自分の API トークンを直ちに、完全に失効させます。',
	],
	get_api_auth_all_: [
		'Handle Better Auth session lookup and SSO callbacks.',
		'处理 Better Auth 会话查询和单点登录回调。',
		'Better Auth のセッション照会とシングルサインオンのコールバックを処理します。',
	],
	post_api_auth_all_: [
		'Handle Better Auth sign-in, sign-out, and SSO callbacks.',
		'处理 Better Auth 登录、退出登录和单点登录回调。',
		'Better Auth のサインイン、サインアウト、シングルサインオンのコールバックを処理します。',
	],
	post_api_chat_cancel: [
		'Stop an active run in a conversation you own. The turn keeps no assistant reply.',
		'停止自己会话中正在运行的请求。该轮对话不保留助手回复。',
		'自分の会話で実行中の処理を停止します。このターンにアシスタントの回答は保存されません。',
	],
	post_api_chat_completions: [
		'Ask a question and stream its answer and SQL. A conversation ID enables turn history and, for executed results, charts or tables.',
		'提问并流式接收回答和 SQL。提供会话 ID 可保存对话，并为已执行的结果生成图表或表格。',
		'質問に対する回答と SQL をストリーミングします。会話 ID を指定すると履歴を保存し、実行結果に応じてグラフや表を生成します。',
	],
	get_api_chat_watch: [
		'Follow the event stream for an existing run in a conversation you own.',
		'订阅自己会话中已有运行的事件流。',
		'自分の会話で実行中の処理のイベントストリームを購読します。',
	],
	get_api_columns_table_id_: [
		'List the columns of a table.',
		'列出指定表的列。',
		'指定したテーブルの列を一覧表示します。',
	],
	get_api_configurations_distinct_value_probing: [
		'Read whether compilation scans columns with few unique values.',
		'查看语义编译是否扫描唯一值较少的列。',
		'コンパイル時に一意の値が少ない列を調べる設定を取得します。',
	],
	put_api_configurations_distinct_value_probing: [
		'Set whether upcoming compilations scan columns with few unique values.',
		'设置后续语义编译是否扫描唯一值较少的列。',
		'次回以降のコンパイルで、一意の値が少ない列を調べるか設定します。',
	],
	get_api_configurations_pii_detection: [
		'Read whether ingestion detects personally identifiable information in catalog columns.',
		'查看摄取期间是否检测数据目录列中的个人身份信息。',
		'取り込み時にカタログ列の個人識別情報を検出する設定を取得します。',
	],
	put_api_configurations_pii_detection: [
		'Set whether upcoming ingestion runs detect personally identifiable information.',
		'设置后续摄取是否检测个人身份信息。',
		'次回以降の取り込みで個人識別情報を検出するか設定します。',
	],
	get_api_configurations_semantic_compilation: [
		'Read whether scheduled semantic compilation is enabled.',
		'查看是否已启用定时语义编译。',
		'セマンティックコンパイルの定期実行設定を取得します。',
	],
	put_api_configurations_semantic_compilation: [
		'Enable or disable scheduled semantic compilation. Enabling also requests an immediate run.',
		'开启或关闭定时语义编译。开启时也会请求立即运行一次。',
		'セマンティックコンパイルの定期実行を切り替えます。有効化すると即時実行も要求します。',
	],
	get_api_configurations_sql_query_timeout: [
		'Read the instance-wide SQL query timeout in seconds. The default is 30 seconds.',
		'查看实例的 SQL 查询超时秒数，默认值为 30 秒。',
		'インスタンス全体の SQL クエリのタイムアウトを秒単位で取得します。既定値は 30 秒です。',
	],
	put_api_configurations_sql_query_timeout: [
		'Set the instance-wide SQL query timeout to an allowed integer value in seconds.',
		'为实例设置 SQL 查询超时秒数。数值必须是允许范围内的整数。',
		'インスタンス全体の SQL クエリのタイムアウトを設定します。許容範囲内の整数を秒単位で指定します。',
	],
	get_api_configurations_visualization: [
		'Read whether Chat generates visualizations for SQL results.',
		'查看对话是否会为 SQL 结果生成图表。',
		'チャットが SQL の実行結果を可視化する設定を取得します。',
	],
	put_api_configurations_visualization: [
		'Enable or disable chart generation for future Chat results. Result tables remain available.',
		'开启或关闭后续对话结果的图表生成。结果表仍可查看。',
		'今後のチャット結果のグラフ生成を切り替えます。結果のテーブルは引き続き表示できます。',
	],
	get_api_connections: [
		'List configured data connections.',
		'列出已配置的数据连接。',
		'設定済みのデータ接続を一覧表示します。',
	],
	post_api_connections: [
		'Add a data connection. Requires administrator access.',
		'新增数据连接，需要管理员权限。',
		'データ接続を追加します。管理者権限が必要です。',
	],
	delete_api_connections_database_name_: [
		'Remove a data connection. Requires administrator access.',
		'移除指定数据连接，需要管理员权限。',
		'指定したデータ接続を削除します。管理者権限が必要です。',
	],
	put_api_connections_database_name_: [
		'Replace the settings for an existing data connection.',
		'替换指定数据连接的配置。',
		'既存のデータ接続の設定を置き換えます。',
	],
	patch_api_connections_database_name_sso_federation: [
		'Set whether a connection authenticates as the signed-in user.',
		'设置数据连接是否以当前登录用户的身份认证。',
		'データ接続でサインイン済みユーザーの資格情報を使うか設定します。',
	],
	get_api_connections_source: [
		'Check whether data connections are managed by environment configuration.',
		'检查数据连接是否由部署环境配置管理。',
		'データ接続が環境設定で管理されているか確認します。',
	],
	post_api_connections_test: [
		'Test a data connection configuration. Requires administrator access.',
		'测试数据连接配置，需要管理员权限。',
		'データ接続の設定をテストします。管理者権限が必要です。',
	],
	get_api_conversations: [
		'List your conversations, newest first, without their messages.',
		'按时间倒序列出自己的会话，不包含消息。',
		'自分の会話を新しい順に一覧表示します。メッセージは含まれません。',
	],
	post_api_conversations: [
		'Create an empty conversation with an optional title.',
		'创建空会话，可填写标题。',
		'空の会話を作成します。タイトルは任意です。',
	],
	delete_api_conversations_id_: [
		'Delete a conversation you own and its messages.',
		'删除自己的指定会话及其中的消息。',
		'自分の指定した会話と、そのメッセージを削除します。',
	],
	get_api_conversations_id_: [
		'Read your conversation and its complete message history, oldest message first.',
		'读取自己的指定会话及完整消息记录，消息按时间从早到晚排列。',
		'自分の指定した会話と、古い順に並んだすべてのメッセージを取得します。',
	],
	patch_api_conversations_id_: [
		'Rename a conversation you own.',
		'重命名自己的指定会话。',
		'自分の指定した会話の名前を変更します。',
	],
	post_api_conversations_id_messages: [
		'Append a message to a conversation you own.',
		'向自己的指定会话追加一条消息。',
		'自分の指定した会話にメッセージを追加します。',
	],
	get_api_custom_analyses: [
		'List the available custom SQL analyses.',
		'列出可用的自定义 SQL 分析。',
		'利用できるカスタム SQL 分析を一覧表示します。',
	],
	post_api_custom_analyses: [
		'Create a custom SQL analysis. The name and SQL must be unique, and the SQL must reference a recognized table.',
		'创建自定义 SQL 分析。名称和 SQL 必须唯一，SQL 必须引用目录中可识别的表。',
		'カスタム SQL 分析を作成します。名前と SQL は一意で、SQL は認識可能なテーブルを参照する必要があります。',
	],
	delete_api_custom_analyses_analysis_id_: [
		'Delete a custom SQL analysis, its SQL node, and its search embedding.',
		'删除自定义 SQL 分析、关联的 SQL 节点及搜索向量。',
		'カスタム SQL 分析と、関連する SQL ノードおよび検索用埋め込みを削除します。',
	],
	put_api_custom_analyses_analysis_id_: [
		'Update a custom SQL analysis. Requires permission to manage analyses.',
		'更新自定义 SQL 分析，需要分析管理权限。',
		'カスタム SQL 分析を更新します。分析の管理権限が必要です。',
	],
	post_api_custom_analyses_validate: [
		'Check SQL for a custom analysis. Requires permission to manage analyses.',
		'验证自定义分析使用的 SQL，需要分析管理权限。',
		'カスタム分析の SQL を検証します。分析の管理権限が必要です。',
	],
	get_api_custom_prompts: [
		'List the instance-wide custom prompts used by the agent.',
		'列出智能体使用的实例级自定义提示词。',
		'エージェントが使うインスタンス共通のカスタムプロンプトを一覧表示します。',
	],
	post_api_custom_prompts: [
		'Create a custom prompt from the supplied content.',
		'根据提供的内容创建自定义提示词。',
		'指定した内容でカスタムプロンプトを作成します。',
	],
	delete_api_custom_prompts_id_: [
		'Permanently delete a custom prompt.',
		'永久删除指定的自定义提示词。',
		'指定したカスタムプロンプトを完全に削除します。',
	],
	get_api_custom_prompts_id_: [
		'Read a single custom prompt by ID.',
		'按 ID 查看自定义提示词。',
		'ID を指定してカスタムプロンプトを取得します。',
	],
	patch_api_custom_prompts_id_: [
		'Update the text of a custom prompt.',
		'更新指定自定义提示词的正文。',
		'指定したカスタムプロンプトの本文を更新します。',
	],
	get_api_datasources_dbs: [
		'List the databases available in the catalog.',
		'列出数据目录中的可用数据库。',
		'カタログで利用できるデータベースを一覧表示します。',
	],
	get_api_exploration_column_attributes_attr_id_details: [
		'Find the term that owns a column attribute for graph exploration.',
		'查询列属性所属的术语，用于展开探索图。',
		'グラフを展開するために、列属性が属する用語を取得します。',
	],
	get_api_exploration_columns_column_id_details: [
		'Read the column attribute associated with a column for graph exploration.',
		'查询列对应的列属性，用于展开探索图。',
		'グラフを展開するために、列に関連する列属性を取得します。',
	],
	get_api_exploration_edges: [
		'List links between tables that share a SQL query or foreign key.',
		'列出由共享 SQL 查询或外键形成的表之间的关联。',
		'SQL クエリまたは外部キーを共有するテーブル間のリンクを取得します。',
	],
	get_api_exploration_graph: [
		'Read the nodes and links of the data-layer graph.',
		'读取数据层探索图的节点和连线。',
		'データ層の探索グラフのノードとリンクを取得します。',
	],
	get_api_exploration_nodes_node_id_relationships: [
		'List one page of nodes related to the selected exploration node.',
		'分页列出所选探索节点的关联节点。',
		'指定した探索ノードに関連するノードを 1 ページ分取得します。',
	],
	get_api_exploration_semantic_graph: [
		'Read the nodes and links of the semantic-layer graph.',
		'读取语义层探索图的节点和连线。',
		'セマンティック層の探索グラフのノードとリンクを取得します。',
	],
	get_api_exploration_sql_attributes_attr_id_details: [
		"Read a SQL attribute's query and owning term for graph exploration.",
		'查询 SQL 属性对应的查询和所属术语，用于展开探索图。',
		'グラフを展開するために、SQL 属性のクエリと所属する用語を取得します。',
	],
	get_api_exploration_sql_sql_id_details: [
		'Read the analyses, columns, tables, and SQL attributes attached to a SQL query node.',
		'查看 SQL 查询节点关联的分析、列、表和 SQL 属性。',
		'SQL クエリノードに関連する分析、列、テーブル、SQL 属性を取得します。',
	],
	get_api_exploration_tables_table_id_details: [
		'Read the SQL queries and terms linked to a table through its columns.',
		'查看通过表的列关联的 SQL 查询和业务术语。',
		'テーブルの列を通じて関連付けられた SQL クエリと用語を取得します。',
	],
	get_api_exploration_tables_zones: [
		'Read the zone assignments for tables, keyed by table ID.',
		'按表 ID 查看各表的分区归属。',
		'テーブル ID ごとに、テーブルが属するゾーンを取得します。',
	],
	get_api_exploration_terms_term_id_details: [
		'List the tables linked to a term for graph exploration.',
		'列出术语关联的表，用于展开探索图。',
		'グラフを展開するために、用語に関連するテーブルを取得します。',
	],
	get_api_exploration_terms_term_id_path_other_term_id_: [
		'Read the sequence of nodes connecting two terms in the semantic graph.',
		'查看语义图中连接两个术语的节点路径。',
		'セマンティックグラフで 2 つの用語を結ぶノードの経路を取得します。',
	],
	get_api_groups: [
		'List user groups and their members. Requires administrator access.',
		'列出用户组及其成员，需要管理员权限。',
		'ユーザーグループとメンバーを一覧表示します。管理者権限が必要です。',
	],
	post_api_groups: [
		'Create a user group. Requires administrator access.',
		'创建用户组，需要管理员权限。',
		'ユーザーグループを作成します。管理者権限が必要です。',
	],
	delete_api_groups_group_id_: [
		'Remove a user group and its membership assignments.',
		'删除指定用户组及其成员关系。',
		'指定したユーザーグループとメンバーの割り当てを削除します。',
	],
	get_api_groups_group_id_: [
		'Read one user group by ID.',
		'按 ID 查看指定用户组。',
		'ID を指定してユーザーグループを取得します。',
	],
	patch_api_groups_group_id_: [
		'Edit a user group or replace its membership assignments.',
		'编辑用户组或替换其成员列表。',
		'ユーザーグループを編集するか、メンバーの割り当てを置き換えます。',
	],
	get_api_health: [
		'Check frontend and PostgreSQL health. Returns 503 if the instance is degraded.',
		'检查前端和 PostgreSQL 的健康状态。实例异常时返回 503。',
		'フロントエンドと PostgreSQL の稼働状態を確認します。異常時は 503 を返します。',
	],
	get_api_invitations: [
		'List unused invitations, including expired ones. Active invitations include their URL.',
		'列出尚未使用的邀请，包括已过期的邀请。有效邀请会包含链接。',
		'期限切れを含む未使用の招待を取得します。有効な招待には URL が含まれます。',
	],
	post_api_invitations: [
		'Create an invitation link for an email address and replace any unused invitation for it.',
		'为指定邮箱创建邀请链接，并替换该邮箱尚未使用的邀请。',
		'メールアドレスに紐づく招待リンクを作成し、同じアドレスの未使用の招待を置き換えます。',
	],
	delete_api_invitations_token_: [
		'Permanently remove an unused invitation and invalidate its link.',
		'永久删除尚未使用的邀请，并使链接失效。',
		'未使用の招待を完全に削除し、そのリンクを無効にします。',
	],
	post_api_invitations_token_accept: [
		'Redeem a one-time invitation to join or reset a password.',
		'使用一次性邀请加入实例或重置密码。',
		'一度だけ使える招待で参加するか、パスワードをリセットします。',
	],
	post_api_invitations_reset: [
		'Create a password reset link for an existing account.',
		'为现有账户创建密码重置链接。',
		'既存アカウントのパスワード再設定リンクを作成します。',
	],
	post_api_model_export: [
		'Export catalog and semantic-layer data to YAML. Requires administrator access.',
		'将数据目录和语义层导出为 YAML，需要管理员权限。',
		'カタログとセマンティック層を YAML にエクスポートします。管理者権限が必要です。',
	],
	post_api_model_import: [
		'Apply an Auto Ontology or Apache Ossie YAML model to the catalog and semantic layer. This can replace existing data.',
		'将 Auto Ontology 或 Apache Ossie YAML 模型应用到数据目录和语义层，可能替换现有数据。',
		'Auto Ontology または Apache Ossie の YAML モデルをカタログとセマンティック層に適用します。既存データが置き換わることがあります。',
	],
	patch_api_nodes_node_id_: [
		'Update editable properties of a catalog node, subject to the account role or node ownership.',
		'按账户角色或节点归属权限更新目录节点的可编辑属性。',
		'アカウントのロールまたはノードの所有権に基づいて、カタログノードの編集可能な項目を更新します。',
	],
	get_api_owners: [
		'List users and groups that can be selected as catalog owners.',
		'列出可选为数据目录对象归属人的用户和用户组。',
		'カタログの所有者として選択できるユーザーとグループを一覧表示します。',
	],
	get_api_pql_analyses: [
		'List the available PQL analyses.',
		'列出可用的 PQL 分析。',
		'利用できる PQL 分析を一覧表示します。',
	],
	post_api_pql_analyses: [
		'Create a verified PQL example and its search embedding. The name and PQL must be unique.',
		'创建已验证的 PQL 示例及其搜索向量。名称和 PQL 必须唯一。',
		'検証済みの PQL 例と検索用埋め込みを作成します。名前と PQL は一意である必要があります。',
	],
	delete_api_pql_analyses_analysis_id_: [
		'Delete a PQL analysis and its search embedding.',
		'删除指定 PQL 分析及其搜索向量。',
		'指定した PQL 分析とその検索用埋め込みを削除します。',
	],
	put_api_pql_analyses_analysis_id_: [
		'Update a PQL analysis. Requires permission to manage analyses.',
		'更新指定 PQL 分析，需要分析管理权限。',
		'指定した PQL 分析を更新します。分析の管理権限が必要です。',
	],
	post_api_question_entity_coverage: [
		'Check how well the semantic layer covers the entities in a question.',
		'检查语义层对问题中提及的实体的覆盖程度。',
		'質問に含まれるエンティティをセマンティック層がどの程度カバーしているか確認します。',
	],
	get_api_rules: [
		'List tagging rules and their authors. Requires permission to manage tags.',
		'列出打标签的规则及其作者，需要标签管理权限。',
		'タグ付けルールとその作成者を取得します。タグの管理権限が必要です。',
	],
	post_api_rules: [
		'Create a rule that applies tags to items matching a saved search.',
		'创建规则，为匹配已保存搜索条件的对象添加标签。',
		'保存済みの検索条件に一致する項目にタグを付けるルールを作成します。',
	],
	delete_api_rules_rule_id_: [
		'Delete a rule and the tags it applied. Set keep_tags to keep those tags on their objects.',
		'删除规则及其应用的标签关联。设置 keep_tags 可保留对象上的这些标签。',
		'ルールと、そのルールによるタグ付けを削除します。keep_tags を指定するとタグ付けを保持します。',
	],
	patch_api_rules_rule_id_: [
		'Rename a tagging rule and record who made the change.',
		'重命名打标签的规则，并记录修改人。',
		'タグ付けルールの名前を変更し、変更者を記録します。',
	],
	get_api_schemas_db_id_: [
		'List the schemas of a database.',
		'列出指定数据库中的模式。',
		'指定したデータベースのスキーマを一覧表示します。',
	],
	post_api_search_global_search: [
		'Search catalog and semantic objects by text, with optional filters for synonyms, tags, and data scope.',
		'按文本搜索数据目录和语义对象，可按同义词、标签或数据范围筛选。',
		'カタログとセマンティックオブジェクトをテキスト検索します。同義語、タグ、データ範囲で絞り込めます。',
	],
	post_api_search_global_search_count: [
		'Count matching catalog and semantic objects by type for a global search.',
		'按对象类型统计全局搜索命中的目录对象和语义对象。',
		'グローバル検索に一致するカタログとセマンティックオブジェクトを種類ごとに集計します。',
	],
	post_api_semantic_compilation_reset: [
		'Clear the compiled semantic layer for one database or the entire instance.',
		'清除指定数据库或整个实例已编译的语义层。',
		'指定したデータベース、またはインスタンス全体のコンパイル済みセマンティック層を消去します。',
	],
	get_api_semantic_compilation_status: [
		'Check whether the instance has a compiled semantic layer. The layer is ready when at least one term exists.',
		'检查实例是否已生成语义层。存在至少一个术语时，语义层视为就绪。',
		'インスタンスにコンパイル済みのセマンティック層があるか確認します。用語が 1 件以上あれば準備完了です。',
	],
	post_api_sql_attributes: [
		'Create a SQL attribute. Requires permission to edit the catalog.',
		'创建 SQL 属性，需要数据目录编辑权限。',
		'SQL 属性を作成します。カタログの編集権限が必要です。',
	],
	delete_api_sql_attributes_attr_id_: [
		"Delete a SQL attribute, subject to the caller's catalog permissions.",
		'按当前用户的数据目录权限删除指定 SQL 属性。',
		'呼び出し元のカタログ権限に基づいて、指定した SQL 属性を削除します。',
	],
	get_api_sql_attributes_attr_id_: [
		'Read a SQL attribute and its creator and last editor details.',
		'查看 SQL 属性及其创建人和最后修改人。',
		'SQL 属性と、その作成者および最終更新者の情報を取得します。',
	],
	patch_api_sql_attributes_attr_id_: [
		"Update a SQL attribute's name, description, or certification.",
		'更新 SQL 属性的名称、描述或认证状态。',
		'SQL 属性の名前、説明、または認定状態を更新します。',
	],
	put_api_sql_attributes_attr_id_: [
		'Replace the SQL expression for a SQL attribute.',
		'替换指定 SQL 属性的 SQL 表达式。',
		'指定した SQL 属性の SQL 式を置き換えます。',
	],
	get_api_sql_attributes_attr_id_description_suggestion: [
		'Generate and cache a suggested description for a SQL attribute. Requires catalog edit permission.',
		'为 SQL 属性生成并缓存建议描述，需要数据目录编辑权限。',
		'SQL 属性の説明候補を生成してキャッシュします。カタログの編集権限が必要です。',
	],
	post_api_sql_attributes_validate: [
		'Validate a SQL expression without saving it.',
		'验证 SQL 表达式，验证过程不保存表达式。',
		'SQL 式を保存せずに検証します。',
	],
	get_api_sso_discovery: [
		"Discover an issuer's OIDC endpoints. Requires permission to manage single sign-on.",
		'发现签发方的 OIDC 端点，需要单点登录管理权限。',
		'発行者の OIDC エンドポイントを検出します。シングルサインオンの管理権限が必要です。',
	],
	get_api_sso_providers: [
		'List the public information for registered single sign-on providers.',
		'列出已注册单点登录提供商的公开信息。',
		'登録済みシングルサインオンプロバイダーの公開情報を取得します。',
	],
	get_api_tables_schema_id_: [
		'List the tables in a schema.',
		'列出指定模式中的表。',
		'指定したスキーマのテーブルを一覧表示します。',
	],
	get_api_tags: [
		'List catalog tags, with creator and editor details when requested and authorized.',
		'列出目录标签。请求中指定且有权限时，附带创建人和修改人信息。',
		'カタログのタグを一覧表示します。指定と権限がある場合は作成者と更新者を含みます。',
	],
	post_api_tags: [
		'Create a catalog tag. Requires permission to manage tags.',
		'创建目录标签，需要标签管理权限。',
		'カタログタグを作成します。タグの管理権限が必要です。',
	],
	delete_api_tags_tag_id_: [
		'Delete a catalog tag and remove its assignments.',
		'删除指定目录标签及其与对象的关联。',
		'カタログタグと、そのタグの割り当てを削除します。',
	],
	get_api_tags_tag_id_: [
		'Read one tag and optionally the accounts that created or last edited it.',
		'查看指定标签，可附带创建人和最后修改人。',
		'指定したタグを取得します。作成者と最終更新者の情報も取得できます。',
	],
	patch_api_tags_tag_id_: [
		'Rename a catalog tag and apply the new name wherever the tag is used.',
		'重命名目录标签，所有使用该标签的对象都会显示新名称。',
		'カタログタグの名前を変更します。タグを使用しているすべての項目に新しい名前が反映されます。',
	],
	get_api_tags_tag_id_targets: [
		'List a page of objects carrying the tag, including who assigned it.',
		'分页列出带有指定标签的对象，并显示标签添加人。',
		'指定タグが付いた項目を 1 ページ分取得します。タグを付けたユーザーも含みます。',
	],
	post_api_tags_tag_id_targets: [
		'Apply an existing tag to a catalog object you can edit.',
		'为自己有权编辑的目录对象添加已有标签。',
		'編集権限のあるカタログ項目に既存のタグを付けます。',
	],
	delete_api_tags_tag_id_targets_target_type_item_id_: [
		'Remove a tag from a catalog object you can edit.',
		'移除自己有权编辑的目录对象上的指定标签。',
		'編集権限のあるカタログ項目から指定タグを外します。',
	],
	get_api_terms: [
		'Search the business glossary and return a page of terms with counts for their attributes and relationships.',
		'搜索业务术语表，分页返回术语及其属性和关联数量。',
		'ビジネス用語集を検索し、用語とその属性・関連の件数を 1 ページ分取得します。',
	],
	get_api_terms_term_id_: [
		'Read a single term by ID, including who created or last edited it.',
		'按 ID 查看单个术语，并查看创建人和最后修改人。',
		'ID を指定して、作成者や最終更新者を含む用語の詳細を取得します。',
	],
	patch_api_terms_term_id_: [
		"Edit a term when allowed by the caller's role or the term's owner group.",
		'按当前用户角色或术语归属组的权限编辑指定术语。',
		'呼び出し元のロールまたは用語の所有グループに基づき、指定した用語を編集します。',
	],
	get_api_terms_term_id_column_attributes: [
		"List a term's column attributes with their primary and referenced columns.",
		'列出术语的列属性，并附带主列和引用列。',
		'用語の列属性と、その主列・参照列を一覧表示します。',
	],
	patch_api_terms_term_id_column_attributes_attr_id_: [
		"Update a column attribute's name or description and refresh its semantic search embedding.",
		'更新列属性的名称或描述，并刷新语义搜索向量。',
		'列属性の名前や説明を更新し、セマンティック検索用の埋め込みを再生成します。',
	],
	get_api_terms_term_id_sql_attributes: [
		'List the SQL attributes associated with a term.',
		'列出指定术语关联的 SQL 属性。',
		'指定した用語に関連する SQL 属性を一覧表示します。',
	],
	get_api_zones: [
		'List the configured zones.',
		'列出已配置的分区。',
		'設定済みのゾーンを一覧表示します。',
	],
	post_api_zones: [
		'Create a zone. Requires administrator access.',
		'创建分区，需要管理员权限。',
		'ゾーンを作成します。管理者権限が必要です。',
	],
	delete_api_zones_zone_id_: [
		'Remove a configured zone. Requires administrator access.',
		'移除指定分区，需要管理员权限。',
		'指定したゾーンを削除します。管理者権限が必要です。',
	],
	get_api_zones_zone_id_: [
		'Read one zone by ID.',
		'按 ID 查看指定分区。',
		'ID を指定してゾーンを取得します。',
	],
	patch_api_zones_zone_id_: [
		'Edit a zone. Requires administrator access.',
		'编辑指定分区，需要管理员权限。',
		'指定したゾーンを編集します。管理者権限が必要です。',
	],
	patch_api_zones_zone_id_status: [
		'Enable or disable a zone. Requires administrator access.',
		'启用或停用指定分区，需要管理员权限。',
		'指定したゾーンを有効または無効にします。管理者権限が必要です。',
	],
};

const defaultParameters: Record<string, LocalizedCopy> = {
	'path:all': [
		'Better Auth route, relative to /api/auth/.',
		'相对于 /api/auth/ 的 Better Auth 路径。',
		'/api/auth/ からの相対パスで Better Auth のルートを指定します。',
	],
	'path:asset': ['Branding asset identifier.', '品牌素材标识符。', 'ブランド素材の識別子。'],
	'path:table_id': ['ID of the table.', '表的 ID。', 'テーブルの ID。'],
	'path:attr_id': ['ID of the attribute.', '属性的 ID。', '属性の ID。'],
	'path:column_id': ['ID of the column.', '列的 ID。', '列の ID。'],
	'path:sql_id': ['ID of the SQL query node.', 'SQL 查询节点的 ID。', 'SQL クエリノードの ID。'],
	'path:term_id': [
		'ID of the term. Find it in the term search results.',
		'术语的 ID。可从术语搜索结果中取得。',
		'用語の ID。用語検索の結果から取得できます。',
	],
	'path:other_term_id': ['ID of the other term.', '另一个术语的 ID。', 'もう一方の用語の ID。'],
	'path:group_id': ['ID of the user group.', '用户组的 ID。', 'ユーザーグループの ID。'],
	'path:db_id': ['ID of the database.', '数据库的 ID。', 'データベースの ID。'],
	'path:schema_id': ['ID of the schema.', '模式的 ID。', 'スキーマの ID。'],
	'path:tag_id': ['ID of the tag.', '标签的 ID。', 'タグの ID。'],
	'path:zone_id': ['ID of the zone.', '分区的 ID。', 'ゾーンの ID。'],
	'path:node_id': [
		'Use a table ID for the data layer or a term ID for the semantic layer.',
		'数据层使用表 ID，语义层使用术语 ID。',
		'データ層ではテーブル ID、セマンティック層では用語 ID を指定します。',
	],
	'query:name': [
		'Provide a name to check whether the acronym exists.',
		'提供名称以检查该缩写是否存在。',
		'名前を指定して略語の存在を確認します。',
	],
	'query:skip': [
		'Number of rows to skip. The default is 0.',
		'跳过的记录数，默认值为 0。',
		'スキップする行数です。既定値は 0 です。',
	],
	'query:limit': [
		'Page size, up to 100. Leave blank to return all matching rows.',
		'每页记录数，最多 100 条。留空时返回全部匹配记录。',
		'1 ページの件数です。最大 100 件で、空欄の場合は一致するすべての行を返します。',
	],
	'query:layer': [
		'Graph layer. Use data for tables or semantic for terms.',
		'探索图层。表使用 data，术语使用 semantic。',
		'グラフの層。テーブルは data、用語は semantic を指定します。',
	],
	'query:issuer': [
		'HTTPS issuer URL. The endpoint appends /.well-known/openid-configuration.',
		'HTTPS 签发方 URL。接口会附加 /.well-known/openid-configuration。',
		'HTTPS の発行者 URL。末尾に /.well-known/openid-configuration が追加されます。',
	],
	'query:authors': [
		'Include the creator and last editor when available. Off by default.',
		'可用时附带创建人和最后修改人，默认不返回。',
		'利用できる場合に作成者と最終更新者を含めます。既定では含めません。',
	],
	'query:uid': [
		'ID of the requesting user.',
		'发起请求的用户 ID。',
		'リクエストを行うユーザーの ID。',
	],
};

const graphLimit: LocalizedCopy = [
	'Maximum nodes to return, capped at 500. This limit is ignored when database_id is set.',
	'返回的节点数上限，最多 500 个。提供 database_id 时忽略此限制。',
	'返すノードの上限です。最大 500 件で、database_id を指定した場合は無視されます。',
];
const analysisFilter: LocalizedCopy = [
	'Match part of an analysis name, ignoring case.',
	'按分析名称进行部分匹配，不区分大小写。',
	'分析名を部分一致で絞り込みます。大文字と小文字は区別しません。',
];
const parameterOverrides: Record<string, Record<string, LocalizedCopy>> = {
	get_api_chat_watch: {
		'query:conversation_id': [
			'ID of your conversation whose running request you want to follow.',
			'要订阅其运行请求的会话 ID，必须属于当前用户。',
			'実行中の処理を購読する自分の会話の ID。',
		],
	},
	get_api_tables_schema_id_: {
		'query:database_name': [
			'Legacy parameter kept for compatibility. The schema ID already identifies the database.',
			'为兼容旧客户端保留。模式 ID 已能确定数据库。',
			'互換性のための旧パラメーターです。データベースはスキーマ ID で特定されます。',
		],
	},
	post_api_chat_cancel: {
		'query:conversation_id': [
			'ID of your conversation whose running request you want to stop.',
			'要停止运行请求的会话 ID。',
			'実行中のリクエストを停止する会話の ID。',
		],
	},
	post_api_semantic_compilation_reset: {
		'query:database_name': [
			'Specify a database to reset its compiled semantic layer. Leaving this blank resets every database.',
			'填写数据库名仅重置该库的编译语义层。留空会重置所有数据库。',
			'指定したデータベースのコンパイル済みセマンティック層をリセットします。空欄の場合は全データベースが対象です。',
		],
	},
	get_api_analytics: {
		'query:skip': [
			'Number of rows to skip. Invalid values fall back to 0.',
			'跳过的记录数。无效值按 0 处理。',
			'スキップする行数です。無効な値は 0 として扱います。',
		],
		'query:limit': [
			'Page size. Leave blank to return all rows in the available window.',
			'每页记录数。留空时返回可用范围内的全部记录。',
			'1 ページの件数です。空欄の場合は対象範囲のすべての行を返します。',
		],
	},
	get_api_conversations_id_: {
		'path:id': ['ID of your conversation.', '属于当前用户的会话 ID。', '自分の会話の ID。'],
	},
	get_api_custom_analyses: { 'query:query': analysisFilter },
	get_api_pql_analyses: { 'query:query': analysisFilter },
	get_api_custom_prompts_id_: {
		'path:id': ['ID of the custom prompt.', '自定义提示词的 ID。', 'カスタムプロンプトの ID。'],
	},
	get_api_exploration_graph: {
		'query:limit': graphLimit,
		'query:database_id': [
			'Scope the graph to this database and omit the unfiltered graph’s 500-node cap.',
			'将探索图限制在此数据库，并取消未筛选时的 500 节点上限。',
			'グラフを指定したデータベースに絞り込み、未指定時の 500 ノード上限を解除します。',
		],
	},
	get_api_exploration_semantic_graph: {
		'query:limit': graphLimit,
		'query:database_id': [
			'Return all terms linked to tables in this database, without the 500-node cap.',
			'返回与此数据库中的表关联的全部术语，不受 500 节点上限限制。',
			'このデータベースのテーブルに関連するすべての用語を返します。500 ノードの上限は適用されません。',
		],
	},
	get_api_rules: {
		'query:query': [
			'Match part of a rule name or a tag it applies, ignoring case.',
			'按规则名称或其应用的标签名称进行部分匹配，不区分大小写。',
			'ルール名または適用されるタグ名を部分一致で絞り込みます。大文字と小文字は区別しません。',
		],
	},
	get_api_tags: {
		'query:query': [
			'Match part of a tag name, ignoring case.',
			'按标签名称进行部分匹配，不区分大小写。',
			'タグ名を部分一致で絞り込みます。大文字と小文字は区別しません。',
		],
	},
	get_api_terms: {
		'query:query': [
			'Match part of a term name, ignoring case.',
			'按术语名称进行部分匹配，不区分大小写。',
			'用語名を部分一致で絞り込みます。大文字と小文字は区別しません。',
		],
	},
};

const requestBodies: Record<string, LocalizedCopy> = {
	post_api_question_entity_coverage: [
		'Send the question as the question string field.',
		'在 question 字符串字段中填写要检查的问题。',
		'調べる質問を文字列の question フィールドに指定します。',
	],
	post_api_chat_completions: [
		'Include the question string. Add conversation_id to keep the turn in a conversation.',
		'填写 question 字符串。添加 conversation_id 可将本轮对话保存到指定会话中。',
		'文字列の question を指定します。conversation_id を追加すると、このターンが会話に保存されます。',
	],
};

export const openApiDescription = (locale: Locale, id: string) =>
	readCopy(locale, descriptions[id]);

export const openApiParameterDescription = (
	locale: Locale,
	id: string,
	location: string,
	name: string,
) => {
	const key = `${location}:${name}`;
	return readCopy(locale, parameterOverrides[id]?.[key] ?? defaultParameters[key]);
};

export const openApiRequestBodyDescription = (locale: Locale, id: string) =>
	readCopy(locale, requestBodies[id]);
