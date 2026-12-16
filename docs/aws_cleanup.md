# CloudPulse — AWS Deployment, Cleanup, and Billing Record (Day 23)

## 1. AWS Deployment Summary
- **Deployment Date:** December 16, 2026
- **Region:** `ap-south-1`
- **Provisioned Resources:** 10 Terraform-managed resources
- **Architecture:** EC2 → CloudWatch → EventBridge → Lambda → private S3
- **EC2 Configuration:** `t3.micro`, Standard CPU credits (`cpu_credits = "standard"`), 8 GB `gp3` root EBS (`delete_on_termination = true`), IMDSv2 required (`http_tokens = "required"`), basic monitoring (`monitoring = false`), `instance_initiated_shutdown_behavior = "terminate"`
- **Lambda Configuration:** `cloudpulse-collector`, Python 3.12 runtime, 128 MB memory, 30-second timeout
- **EventBridge Schedule:** `rate(5 minutes)` (`cloudpulse-every-5-min`)

## 2. Data Collection
- **Collected File:** `data/sample/aws_run.csv`
- **Collection Date:** December 16, 2026 (`2026-12-16 11:11:00` to `2026-12-16 13:46:00`)
- **Observations:** 32 actual CPU utilization rows at 5-minute intervals
- **Integration:** Validated and evaluated on Day 22 via `python -m scripts.aws_demo_eval` (14 evaluation rows after `lag_12` + `H = 6` windowing; used strictly as a small-sample demonstration without retraining existing models)

## 3. Cleanup Verification
- **Terraform Destroy:** All 10 Terraform-managed resources were destroyed cleanly on the same day.
- **State Check:** `terraform state list` returned empty.
- **Post-Destroy Resource Verification (`ap-south-1`):** Checks for S3 bucket (`cloudpulse-*`), Lambda function, EventBridge rule, EC2 instance, EBS volumes, Elastic IPs, NAT Gateways, CloudWatch log group, and collector IAM role returned no remaining resources.
- **Local Artifacts:** `data/sample/aws_run.csv` was preserved; local Terraform state and saved `tfplan` files were removed.

## 4. Billing Snapshot — December 16, 2026
- **Estimated December Bill:** USD 0.00 (Pending)
- **Total Available Credits:** USD 160.00
- **Estimated Credit Amount Used:** USD 0.00
- **Active Credits:**
  - AWS Free Tier: $100.00
  - AWS Budgets: $20.00
  - AWS Lambda: $20.00
  - AWS EC2: $20.00

> **Billing Notice:** These figures are preliminary estimates, not finalized billing results. AWS updates estimated credit usage approximately every 24 hours, and final charges must be confirmed after the billing cycle updates.

## 5. Configuration Discrepancy — EC2 Public IPv4 Address
- **Observed Discrepancy:** Although `infra/main.tf` sets `associate_public_ip_address = false` (and the pre-deployment audit expected no public IPv4 address), the `terraform destroy` state refresh showed that the `aws_instance.load` EC2 instance had an assigned public IPv4 address during the run.
- **Likely Configuration Cause:** Inspecting `infra/main.tf` shows that `aws_instance.load` does not specify a `subnet_id`, so EC2 launched into the account's default VPC and default subnet. Default AWS subnets typically have auto-assign public IPv4 (`map_public_ip_on_launch = true`) enabled, which can cause a public IPv4 address to be assigned to the instance's primary network interface on launch despite `associate_public_ip_address = false` in the Terraform configuration.
- **Status:** The instance and its network interface were terminated/destroyed during `terraform destroy`. Future runs that strictly require zero public IPv4 assignment should explicitly target a private subnet (`subnet_id`) with auto-assign public IP disabled.

## 6. Security and Cost Precautions
- **Standard CPU Credits:** `cpu_credits = "standard"` prevented T3 Unlimited overage charges, paired with `infra/user_data.sh` resting 7–15 minutes between short 30–149 second CPU bursts.
- **Automatic EC2 Shutdown:** `shutdown -h +270` combined with `instance_initiated_shutdown_behavior = "terminate"` acted as a 270-minute backup termination timer for EC2 (not a substitute for `terraform destroy`, which is required to remove EventBridge, Lambda, S3, IAM, and CloudWatch resources).
- **Private S3 & Least-Privilege IAM:** `aws_s3_bucket_public_access_block` blocked all public access, `force_destroy = true` enabled clean bucket removal, and the Lambda IAM role was restricted to `cloudwatch:GetMetricStatistics`, `s3:PutObject` on `aws_run.csv` only, and `logs:CreateLogStream`/`logs:PutLogEvents` on `/aws/lambda/cloudpulse-collector`.
- **Short CloudWatch Retention:** Log retention was limited to 1 day (`retention_in_days = 1`), and basic 5-minute EC2 monitoring (`monitoring = false`) avoided detailed-monitoring fees.
- **Same-Day Cleanup & Post-Cleanup Billing Check:** All 10 Terraform-managed resources were destroyed on December 16, 2026. This stopped further charges from those resources after deletion, although charges may still apply for usage before cleanup. Final billing verification remains pending; recheck AWS Bills and Credits after the approximately 24-hour estimate update window.
