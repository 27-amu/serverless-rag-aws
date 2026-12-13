# Cloud Onboarding Guide (Sample Company - fictional)

## Getting AWS access
New engineers request AWS access through the IT service desk. Access is granted
through AWS IAM Identity Center (SSO); long-lived IAM user access keys are not
allowed. Production access requires a second approval from the platform team.

## Tagging standard
Every AWS resource must carry the tags `team`, `environment` and `cost-center`.
Untagged resources are reported every Monday and deleted after 14 days.

## Budgets
Each team has a monthly AWS budget alert at 80% and 100% of its limit. Alerts go
to the team's Slack channel and to the platform on-call engineer.
