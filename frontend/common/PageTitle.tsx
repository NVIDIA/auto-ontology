import { Icon, IconName } from '@/common/icons';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';

type PageTitleProps = {
	icon: IconName;
	children: string;
	className?: string;
};

/** The page title every list page opens with: the page's icon and name, as on the settings pages. */
export const PageTitle = ({ icon, children, className = '' }: PageTitleProps) => (
	<div className={`flex min-w-0 items-center gap-3 ${className}`}>
		<Icon name={icon} className="h-6 w-6 shrink-0 text-body" />
		<Text as="h1" variant={TextVariant.PageTitle}>
			{children}
		</Text>
	</div>
);
