terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.4"
    }
  }
}

provider "aws" {
  region = "ap-south-1"
  default_tags {
    tags = {
      Project = "CloudPulse"
    }
  }
}

data "aws_ami" "al2023" {
  most_recent = true
  owners      = ["amazon"]
  filter {
    name   = "name"
    values = ["al2023-ami-2023.*-x86_64"]
  }
  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

# Private bucket. force_destroy lets terraform destroy empty it.
resource "aws_s3_bucket" "data" {
  bucket_prefix = "cloudpulse-"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# The load machine: Standard credits (T3 default is Unlimited), no public IP, no key,
# no IAM role, basic 5-minute monitoring, deletes itself on shutdown.
resource "aws_instance" "load" {
  ami                                  = data.aws_ami.al2023.id
  instance_type                        = "t3.micro"
  associate_public_ip_address          = false
  instance_initiated_shutdown_behavior = "terminate"
  monitoring                           = false
  user_data                            = replace(file("${path.module}/user_data.sh"), "\r\n", "\n")

  credit_specification {
    cpu_credits = "standard"
  }

  metadata_options {
    http_tokens = "required"
  }

  root_block_device {
    volume_size           = 8
    volume_type           = "gp3"
    delete_on_termination = true
  }

  tags = {
    Name = "cloudpulse-load"
  }
}

resource "aws_cloudwatch_log_group" "collector" {
  name              = "/aws/lambda/cloudpulse-collector"
  retention_in_days = 1
}

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

# Least privilege: three small permissions and nothing else.
data "aws_iam_policy_document" "collector" {
  statement {
    sid       = "ReadCpuMetric"
    actions   = ["cloudwatch:GetMetricStatistics"]
    resources = ["*"] # this action cannot be limited to one resource
  }
  statement {
    sid       = "WriteOneObject"
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.data.arn}/aws_run.csv"]
  }
  statement {
    sid       = "WriteOwnLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.collector.arn}:*"]
  }
}

resource "aws_iam_role" "collector" {
  name               = "cloudpulse-collector-role"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

resource "aws_iam_role_policy" "collector" {
  name   = "cloudpulse-collector-policy"
  role   = aws_iam_role.collector.id
  policy = data.aws_iam_policy_document.collector.json
}

# No VPC, so no NAT gateway is needed.
data "archive_file" "collector" {
  type        = "zip"
  source_file = "${path.module}/../src/cloud/collector.py"
  output_path = "${path.module}/collector.zip"
}

resource "aws_lambda_function" "collector" {
  function_name    = "cloudpulse-collector"
  role             = aws_iam_role.collector.arn
  runtime          = "python3.12"
  handler          = "collector.handler"
  filename         = data.archive_file.collector.output_path
  source_code_hash = data.archive_file.collector.output_base64sha256
  timeout          = 30
  memory_size      = 128

  environment {
    variables = {
      INSTANCE_ID = aws_instance.load.id
      BUCKET      = aws_s3_bucket.data.id
    }
  }

  depends_on = [aws_cloudwatch_log_group.collector, aws_iam_role_policy.collector]
}

resource "aws_cloudwatch_event_rule" "every_5_min" {
  name                = "cloudpulse-every-5-min"
  schedule_expression = "rate(5 minutes)"
}

resource "aws_cloudwatch_event_target" "collector" {
  rule = aws_cloudwatch_event_rule.every_5_min.name
  arn  = aws_lambda_function.collector.arn
}

resource "aws_lambda_permission" "events" {
  statement_id  = "AllowEventBridge"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.collector.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.every_5_min.arn
}

output "bucket_name" {
  value = aws_s3_bucket.data.id
}

output "instance_id" {
  value = aws_instance.load.id
}
