import Link from 'next/link';
import { Fragment } from 'react';
import { Icon, IconName } from '@/common/icons';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import type { PageTitleCrumb } from '@/types/pageTitle';

type PageTitleProps = {
	icon: IconName;
	/** A single name, or the trail of a nested page (the earlier names link back). */
	children: string | PageTitleCrumb[];
	className?: string;
};

/** The page title every list page opens with: the page's icon and name, as on the settings pages. */
export const PageTitle = ({ icon, children, className = '' }: PageTitleProps) => {
	const trail = typeof children === 'string' ? [{ label: children }] : children;
	return (
		<div className={`flex min-w-0 items-center gap-3 ${className}`}>
			<Icon name={icon} className="h-6 w-6 shrink-0 text-body" />
			<h1 className="flex min-w-0 items-center gap-1">
				{trail.map((crumb, index) => (
					<Fragment key={index}>
						{index > 0 && (
							<Icon
								name={IconName.ChevronRight}
								className="h-6 w-6 shrink-0 text-secondary"
							/>
						)}
						{crumb.href != null && index < trail.length - 1 ? (
							<Link
								href={crumb.href}
								className="min-w-0 rounded-lg transition-colors hover:text-action-text"
							>
								<Text variant={TextVariant.PageTitle} text={crumb.label} />
							</Link>
						) : (
							<Text variant={TextVariant.PageTitle} text={crumb.label} />
						)}
					</Fragment>
				))}
			</h1>
		</div>
	);
};
