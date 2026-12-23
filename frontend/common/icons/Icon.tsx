// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { FC, SVGProps } from 'react';

import MenuSvg from './svg/menu.svg';
import DotsVerticalSvg from './svg/dots-vertical.svg';
import PencilSvg from './svg/pencil.svg';
import TrashSvg from './svg/trash.svg';
import SendSvg from './svg/send.svg';
import StopSvg from './svg/stop.svg';
import CheckSvg from './svg/check.svg';
import CopySvg from './svg/copy.svg';
import ChatBubbleSvg from './svg/chat-bubble.svg';
import ChevronDownSvg from './svg/chevron-down.svg';
import ChevronRightSvg from './svg/chevron-right.svg';
import NvidiaLogoSvg from './svg/nvidia-logo.svg';
import DatabaseSvg from './svg/database.svg';
import SettingsSvg from './svg/settings.svg';
import ChartBarSvg from './svg/chart-bar.svg';
import TableSvg from './svg/table.svg';
import ViewSvg from './svg/view.svg';
import MaterializedViewSvg from './svg/materialized-view.svg';
import SchemaSvg from './svg/schema.svg';
import ColumnSvg from './svg/column.svg';
import ChartLineSvg from './svg/chart-line.svg';
import UsersSvg from './svg/users.svg';
import ThemeSvg from './svg/theme.svg';
import UserSvg from './svg/user.svg';
import UserRoleSvg from './svg/user-role.svg';
import EnvelopeSvg from './svg/envelope.svg';
import KeySvg from './svg/key.svg';
import PasswordSvg from './svg/password.svg';
import TagSvg from './svg/tag.svg';
import TermsSvg from './svg/terms.svg';
import ExplorationSvg from './svg/exploration.svg';
import LinkSvg from './svg/link.svg';
import ExternalLinkSvg from './svg/external-link.svg';
import ConnectionSvg from './svg/connection.svg';
import CertificationSvg from './svg/certification.svg';
import CloseSvg from './svg/close.svg';
import PlusSvg from './svg/plus.svg';
import DownloadSvg from './svg/download.svg';
import UploadSvg from './svg/upload.svg';
import FileSvg from './svg/file.svg';
import CodeBracketSvg from './svg/code-bracket.svg';
import LightningSvg from './svg/lightning.svg';
import DiscoverySvg from './svg/discovery.svg';
import FilterSvg from './svg/filter.svg';
import FilterFilledSvg from './svg/filter-filled.svg';
import SnowflakeSvg from './svg/snowflake.svg';
import ViewCardSvg from './svg/view-card.svg';
import ViewListSvg from './svg/view-list.svg';
import DateSvg from './svg/date.svg';
import BirthdaySvg from './svg/birthday.svg';
import SaveSvg from './svg/save.svg';
import TypeIntegerSvg from './svg/type-integer.svg';
import TypeDecimalSvg from './svg/type-decimal.svg';
import TypeStringSvg from './svg/type-string.svg';
import TypeBooleanSvg from './svg/type-boolean.svg';
import TypeBinarySvg from './svg/type-binary.svg';
import TypeGeospatialSvg from './svg/type-geospatial.svg';
import TypeSemiStructuredSvg from './svg/type-semi-structured.svg';
import TypeOtherSvg from './svg/type-other.svg';
import DescriptionSvg from './svg/description.svg';
import SortSvg from './svg/sort.svg';
import CloseXSmallSvg from './svg/close-x-small.svg';
import AddPlusSvg from './svg/add-plus.svg';
import AddPlusSmallSvg from './svg/add-plus-small.svg';
import GoToLinkSvg from './svg/go-to-link.svg';
import ArrowDownFullSvg from './svg/arrow-down-full.svg';
import SortDescendingSvg from './svg/sort-descending.svg';
import CheckedSvg from './svg/checked.svg';
import InfoSvg from './svg/info.svg';
import SampleValuesSvg from './svg/sample-values.svg';
import CertificationMarkSvg from './svg/certification-mark.svg';
import EditSvg from './svg/edit.svg';
import ExcelSvg from './svg/excel.svg';
import SearchSvg from './svg/search.svg';
import CloseXSvg from './svg/close-x.svg';
import ZoneSvg from './svg/zone.svg';
import AttributesSvg from './svg/attributes.svg';
import CollapseLeftSvg from './svg/collapse-left.svg';
import CollapseRightSvg from './svg/collapse-right.svg';
import MaximizeViewSvg from './svg/maximize-view.svg';
import StatusSuccessSvg from './svg/status-success.svg';
import StatusErrorSvg from './svg/status-error.svg';
import ChevronLeftSvg from './svg/chevron-left.svg';
import ChevronUpSvg from './svg/chevron-up.svg';
import SemanticFabricSvg from './svg/semantic-fabric.svg';
import UserManagementSvg from './svg/user-management.svg';
import AccessSvg from './svg/access.svg';
import ClientIdSvg from './svg/client-id.svg';
import UrlSvg from './svg/url.svg';
import CheckboxUncheckedSvg from './svg/checkbox-unchecked.svg';
import CheckboxCheckedSvg from './svg/checkbox-checked.svg';
import CheckboxIndeterminateSvg from './svg/checkbox-indeterminate.svg';
import CheckboxUncheckedDisabledSvg from './svg/checkbox-unchecked-disabled.svg';
import CheckboxCheckedDisabledSvg from './svg/checkbox-checked-disabled.svg';
import RadioUncheckedSvg from './svg/radio-unchecked.svg';
import RadioCheckedSvg from './svg/radio-checked.svg';
import RadioUncheckedDisabledSvg from './svg/radio-unchecked-disabled.svg';
import RadioCheckedDisabledSvg from './svg/radio-checked-disabled.svg';
import ToggleOnSvg from './svg/toggle-on.svg';
import ToggleOffSvg from './svg/toggle-off.svg';
import ToggleOnHoverSvg from './svg/toggle-on-hover.svg';
import ToggleOffHoverSvg from './svg/toggle-off-hover.svg';
import ToggleOnDisabledSvg from './svg/toggle-on-disabled.svg';
import ToggleOffDisabledSvg from './svg/toggle-off-disabled.svg';
import SystemMetricSvg from './svg/system-metric.svg';
import SystemAnalysisSvg from './svg/system-analysis.svg';
import SystemQuerySvg from './svg/system-query.svg';

export enum IconName {
	Close = 'close',
	Plus = 'plus',
	Menu = 'menu',
	DotsVertical = 'dots-vertical',
	Pencil = 'pencil',
	Trash = 'trash',
	Send = 'send',
	Stop = 'stop',
	Check = 'check',
	Copy = 'copy',
	ChatBubble = 'chat-bubble',
	ChevronDown = 'chevron-down',
	ChevronRight = 'chevron-right',
	NvidiaLogo = 'nvidia-logo',
	Database = 'database',
	Settings = 'settings',
	ChartBar = 'chart-bar',
	ChartLine = 'chart-line',
	Table = 'table',
	View = 'view',
	MaterializedView = 'materialized-view',
	Schema = 'schema',
	Column = 'column',
	Users = 'users',
	Theme = 'theme',
	User = 'user',
	UserRole = 'user-role',
	/** An envelope, for sending something by email. */
	Envelope = 'envelope',
	Key = 'key',
	Password = 'password',
	Tag = 'tag',
	Terms = 'terms',
	Exploration = 'exploration',
	Link = 'link',
	ExternalLink = 'external-link',
	Connection = 'connection',
	Certification = 'certification',
	Download = 'download',
	Upload = 'upload',
	File = 'file',
	CodeBracket = 'code-bracket',
	Lightning = 'lightning',
	Discovery = 'discovery',
	Filter = 'filter',
	FilterFilled = 'filter-filled',
	Snowflake = 'snowflake',
	ViewCard = 'view-card',
	ViewList = 'view-list',
	Date = 'date',
	/** A birthday cake, for a date of birth. */
	Birthday = 'birthday',
	/** A floppy disk, for saving. */
	Save = 'save',
	/** The design system's data type icons, one per kind of column type. */
	TypeInteger = 'type-integer',
	TypeDecimal = 'type-decimal',
	TypeString = 'type-string',
	TypeBoolean = 'type-boolean',
	TypeBinary = 'type-binary',
	TypeGeospatial = 'type-geospatial',
	TypeSemiStructured = 'type-semi-structured',
	TypeOther = 'type-other',
	/** The design system's "Sort Ascending" and "Checked Vi" (a menu's selected mark). */
	/** The design system's filled "Arrows / Down Full", the mark on a select. */
	ArrowDownFull = 'arrow-down-full',
	/** The design system's "Plus +" and "Go To, Link". */
	AddPlus = 'add-plus',
	AddPlusSmall = 'add-plus-small',
	GoToLink = 'go-to-link',
	/** The design system's "Close X small", the mark on a removable tag. */
	CloseXSmall = 'close-x-small',
	Sort = 'sort',
	SortDescending = 'sort-descending',
	Checked = 'checked',
	Description = 'description',
	Info = 'info',
	SampleValues = 'sample-values',
	/** The design system's "AO-IL System / Certification": a card's title icon. */
	CertificationMark = 'certification-mark',
	Edit = 'edit',
	Excel = 'excel',
	Search = 'search',
	CloseX = 'close-x',
	/** The design system's "AO-IL System / Zone" and "AO-IL System / Attributes". */
	Zone = 'zone',
	Attributes = 'attributes',
	/** The design system's "Collapse Left/Right", "Maximize View" and the coloured "Status" marks. */
	CollapseLeft = 'collapse-left',
	CollapseRight = 'collapse-right',
	MaximizeView = 'maximize-view',
	StatusSuccess = 'status-success',
	StatusError = 'status-error',
	ChevronLeft = 'chevron-left',
	ChevronUp = 'chevron-up',
	/** The design system's settings navigation icons. */
	SemanticFabric = 'semantic-fabric',
	UserManagement = 'user-management',
	Access = 'access',
	ClientId = 'client-id',
	Url = 'url',
	/** The design system's "AO-IL Checkbox" states. */
	CheckboxUnchecked = 'checkbox-unchecked',
	CheckboxChecked = 'checkbox-checked',
	CheckboxIndeterminate = 'checkbox-indeterminate',
	CheckboxUncheckedDisabled = 'checkbox-unchecked-disabled',
	CheckboxCheckedDisabled = 'checkbox-checked-disabled',
	/** The design system's "AO-IL Radio Button" states. */
	RadioUnchecked = 'radio-unchecked',
	RadioChecked = 'radio-checked',
	RadioUncheckedDisabled = 'radio-unchecked-disabled',
	RadioCheckedDisabled = 'radio-checked-disabled',
	/** The design system's "AO-IL Toggle" states. */
	ToggleOn = 'toggle-on',
	ToggleOff = 'toggle-off',
	ToggleOnHover = 'toggle-on-hover',
	ToggleOffHover = 'toggle-off-hover',
	ToggleOnDisabled = 'toggle-on-disabled',
	ToggleOffDisabled = 'toggle-off-disabled',
	SystemMetric = 'system-metric',
	SystemAnalysis = 'system-analysis',
	SystemQuery = 'system-query',
}

const icons: Record<IconName, FC<SVGProps<SVGSVGElement>>> = {
	[IconName.Close]: CloseSvg,
	[IconName.Plus]: PlusSvg,
	[IconName.Menu]: MenuSvg,
	[IconName.DotsVertical]: DotsVerticalSvg,
	[IconName.Pencil]: PencilSvg,
	[IconName.Trash]: TrashSvg,
	[IconName.Send]: SendSvg,
	[IconName.Stop]: StopSvg,
	[IconName.Check]: CheckSvg,
	[IconName.Copy]: CopySvg,
	[IconName.ChatBubble]: ChatBubbleSvg,
	[IconName.ChevronDown]: ChevronDownSvg,
	[IconName.ChevronRight]: ChevronRightSvg,
	[IconName.NvidiaLogo]: NvidiaLogoSvg,
	[IconName.Database]: DatabaseSvg,
	[IconName.Settings]: SettingsSvg,
	[IconName.ChartBar]: ChartBarSvg,
	[IconName.ChartLine]: ChartLineSvg,
	[IconName.Table]: TableSvg,
	[IconName.View]: ViewSvg,
	[IconName.MaterializedView]: MaterializedViewSvg,
	[IconName.Schema]: SchemaSvg,
	[IconName.Column]: ColumnSvg,
	[IconName.Users]: UsersSvg,
	[IconName.Theme]: ThemeSvg,
	[IconName.User]: UserSvg,
	[IconName.UserRole]: UserRoleSvg,
	[IconName.Envelope]: EnvelopeSvg,
	[IconName.Key]: KeySvg,
	[IconName.Password]: PasswordSvg,
	[IconName.Tag]: TagSvg,
	[IconName.Terms]: TermsSvg,
	[IconName.Exploration]: ExplorationSvg,
	[IconName.Link]: LinkSvg,
	[IconName.ExternalLink]: ExternalLinkSvg,
	[IconName.Connection]: ConnectionSvg,
	[IconName.Certification]: CertificationSvg,
	[IconName.Download]: DownloadSvg,
	[IconName.Upload]: UploadSvg,
	[IconName.File]: FileSvg,
	[IconName.CodeBracket]: CodeBracketSvg,
	[IconName.Lightning]: LightningSvg,
	[IconName.Discovery]: DiscoverySvg,
	[IconName.Filter]: FilterSvg,
	[IconName.FilterFilled]: FilterFilledSvg,
	[IconName.Snowflake]: SnowflakeSvg,
	[IconName.ViewCard]: ViewCardSvg,
	[IconName.ViewList]: ViewListSvg,
	[IconName.Date]: DateSvg,
	[IconName.Birthday]: BirthdaySvg,
	[IconName.Save]: SaveSvg,
	[IconName.TypeInteger]: TypeIntegerSvg,
	[IconName.TypeDecimal]: TypeDecimalSvg,
	[IconName.TypeString]: TypeStringSvg,
	[IconName.TypeBoolean]: TypeBooleanSvg,
	[IconName.TypeBinary]: TypeBinarySvg,
	[IconName.TypeGeospatial]: TypeGeospatialSvg,
	[IconName.TypeSemiStructured]: TypeSemiStructuredSvg,
	[IconName.TypeOther]: TypeOtherSvg,
	[IconName.ArrowDownFull]: ArrowDownFullSvg,
	[IconName.AddPlus]: AddPlusSvg,
	[IconName.AddPlusSmall]: AddPlusSmallSvg,
	[IconName.GoToLink]: GoToLinkSvg,
	[IconName.CloseXSmall]: CloseXSmallSvg,
	[IconName.Sort]: SortSvg,
	[IconName.SortDescending]: SortDescendingSvg,
	[IconName.Checked]: CheckedSvg,
	[IconName.Description]: DescriptionSvg,
	[IconName.Info]: InfoSvg,
	[IconName.SampleValues]: SampleValuesSvg,
	[IconName.CertificationMark]: CertificationMarkSvg,
	[IconName.Edit]: EditSvg,
	[IconName.Excel]: ExcelSvg,
	[IconName.Search]: SearchSvg,
	[IconName.CloseX]: CloseXSvg,
	[IconName.Zone]: ZoneSvg,
	[IconName.Attributes]: AttributesSvg,
	[IconName.CollapseLeft]: CollapseLeftSvg,
	[IconName.CollapseRight]: CollapseRightSvg,
	[IconName.MaximizeView]: MaximizeViewSvg,
	[IconName.StatusSuccess]: StatusSuccessSvg,
	[IconName.StatusError]: StatusErrorSvg,
	[IconName.ChevronLeft]: ChevronLeftSvg,
	[IconName.ChevronUp]: ChevronUpSvg,
	[IconName.SemanticFabric]: SemanticFabricSvg,
	[IconName.UserManagement]: UserManagementSvg,
	[IconName.Access]: AccessSvg,
	[IconName.ClientId]: ClientIdSvg,
	[IconName.Url]: UrlSvg,
	[IconName.CheckboxUnchecked]: CheckboxUncheckedSvg,
	[IconName.CheckboxChecked]: CheckboxCheckedSvg,
	[IconName.CheckboxIndeterminate]: CheckboxIndeterminateSvg,
	[IconName.CheckboxUncheckedDisabled]: CheckboxUncheckedDisabledSvg,
	[IconName.CheckboxCheckedDisabled]: CheckboxCheckedDisabledSvg,
	[IconName.RadioUnchecked]: RadioUncheckedSvg,
	[IconName.RadioChecked]: RadioCheckedSvg,
	[IconName.RadioUncheckedDisabled]: RadioUncheckedDisabledSvg,
	[IconName.RadioCheckedDisabled]: RadioCheckedDisabledSvg,
	[IconName.ToggleOn]: ToggleOnSvg,
	[IconName.ToggleOff]: ToggleOffSvg,
	[IconName.ToggleOnHover]: ToggleOnHoverSvg,
	[IconName.ToggleOffHover]: ToggleOffHoverSvg,
	[IconName.ToggleOnDisabled]: ToggleOnDisabledSvg,
	[IconName.ToggleOffDisabled]: ToggleOffDisabledSvg,
	[IconName.SystemMetric]: SystemMetricSvg,
	[IconName.SystemAnalysis]: SystemAnalysisSvg,
	[IconName.SystemQuery]: SystemQuerySvg,
};

export type IconProps = SVGProps<SVGSVGElement> & {
	name: IconName;
};

export const Icon: FC<IconProps> = ({ name, ...props }) => {
	const SvgComponent = icons[name];
	return <SvgComponent {...props} />;
};
