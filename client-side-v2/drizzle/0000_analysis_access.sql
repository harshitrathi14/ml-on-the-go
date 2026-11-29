CREATE TABLE `analysis_access` (
	`account_key` text PRIMARY KEY NOT NULL,
	`completed_run` text,
	`reserved_run` text,
	`lease_until` integer,
	`test_paid` integer DEFAULT 0 NOT NULL
);
--> statement-breakpoint
CREATE TABLE `access_razorpay_subscriptions` (
	`account_key` text NOT NULL,
	`plan_id` text NOT NULL,
	`attempt_id` text NOT NULL,
	`started_at` integer NOT NULL,
	`subscription_id` text,
	`provider_status` text DEFAULT 'creating' NOT NULL,
	`valid_from` integer,
	`valid_until` integer,
	`revision` integer DEFAULT 0 NOT NULL,
	PRIMARY KEY(`account_key`, `plan_id`)
);
--> statement-breakpoint
CREATE UNIQUE INDEX `access_razorpay_subscriptions_attempt_id_unique` ON `access_razorpay_subscriptions` (`attempt_id`);--> statement-breakpoint
CREATE UNIQUE INDEX `access_razorpay_subscriptions_subscription_id_unique` ON `access_razorpay_subscriptions` (`subscription_id`);