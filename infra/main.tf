terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "project_name" {
  description = "Prefix applied to AWS resources for the scientific training lab."
  type        = string
  default     = "dist-sciml-lab"
}

variable "environment" {
  description = "Deployment environment name."
  type        = string
  default     = "research"
}

variable "aws_region" {
  description = "AWS region for the artifact bucket and Batch compute queue."
  type        = string
  default     = "eu-central-1"
}

variable "batch_max_vcpus" {
  description = "Upper vCPU cap for the managed Fargate Batch compute environment."
  type        = number
  default     = 16
}

variable "container_image" {
  description = "Container image executed by AWS Batch verification and sweep jobs."
  type        = string
  default     = "ghcr.io/zuhalsicim/dist-sciml-lab:latest"
}

variable "subnet_ids" {
  description = "Private subnet IDs used by AWS Batch Fargate tasks."
  type        = list(string)
  default     = ["subnet-00000000000000001", "subnet-00000000000000002"]
}

variable "security_group_ids" {
  description = "Security group IDs attached to AWS Batch Fargate tasks."
  type        = list(string)
  default     = ["sg-00000000000000001"]
}

locals {
  common_tags = {
    Project     = var.project_name
    Environment = var.environment
    ManagedBy   = "terraform"
  }
}

resource "aws_s3_bucket" "artifacts" {
  bucket        = "${var.project_name}-${var.environment}-artifacts"
  force_destroy = false
  tags          = local.common_tags
}

resource "aws_s3_bucket_versioning" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket                  = aws_s3_bucket.artifacts.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_iam_role" "batch_execution" {
  name = "${var.project_name}-${var.environment}-batch-exec"
  tags = local.common_tags

  assume_role_policy = jsonencode({
    Version = "2012-10-17"

    Statement = [
      {
        Effect = "Allow"
        Action = "sts:AssumeRole"

        Principal = {
          Service = "ecs-tasks.amazonaws.com"
        }
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "batch_execution" {
  role       = aws_iam_role.batch_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_batch_compute_environment" "sciml_sweep" {
  compute_environment_name = "${var.project_name}-${var.environment}-ce"
  type                     = "MANAGED"
  tags                     = local.common_tags

  compute_resources {
    max_vcpus          = var.batch_max_vcpus
    security_group_ids = var.security_group_ids
    subnets            = var.subnet_ids
    type               = "FARGATE"
  }
}

resource "aws_batch_job_queue" "sciml_sweep" {
  name     = "${var.project_name}-${var.environment}-queue"
  state    = "ENABLED"
  priority = 1
  tags     = local.common_tags

  compute_environment_order {
    order               = 1
    compute_environment = aws_batch_compute_environment.sciml_sweep.arn
  }
}

resource "aws_batch_job_definition" "sciml_verification" {
  name                  = "${var.project_name}-${var.environment}-verify"
  type                  = "container"
  platform_capabilities = ["FARGATE"]
  tags                  = local.common_tags

  container_properties = jsonencode({
    image            = var.container_image
    command          = ["python", "-m", "dist_sciml_lab.run_verification"]
    executionRoleArn = aws_iam_role.batch_execution.arn

    fargatePlatformConfiguration = {
      platformVersion = "LATEST"
    }

    resourceRequirements = [
      {
        type  = "VCPU"
        value = "4"
      },
      {
        type  = "MEMORY"
        value = "8192"
      }
    ]

    environment = [
      {
        name  = "XLA_FLAGS"
        value = "--xla_force_host_platform_device_count=4"
      },
      {
        name  = "ARTIFACT_BUCKET"
        value = aws_s3_bucket.artifacts.bucket
      }
    ]
  })
}

output "artifact_bucket_name" {
  description = "S3 bucket name for MLflow artifacts and verification manifests."
  value       = aws_s3_bucket.artifacts.bucket
}

output "batch_job_queue_arn" {
  description = "ARN of the AWS Batch job queue for distributed scientific sweeps."
  value       = aws_batch_job_queue.sciml_sweep.arn
}

output "batch_job_definition_arn" {
  description = "ARN of the AWS Batch job definition for verification runs."
  value       = aws_batch_job_definition.sciml_verification.arn
}
