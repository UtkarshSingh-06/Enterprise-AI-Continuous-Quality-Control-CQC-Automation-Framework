# Terraform - Infrastructure as Code for CQC ML Platform
# Provisions: compute, monitoring stack, storage, networking

terraform {
  required_version = ">= 1.0"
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

# ECR for model images
resource "aws_ecr_repository" "cqc_model" {
  name                 = "cqc-fraud-detection"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

# S3 for models and data
resource "aws_s3_bucket" "ml_artifacts" {
  bucket = "${var.project_name}-ml-artifacts-${var.environment}"

  tags = {
    Name        = "CQC ML Artifacts"
    Environment = var.environment
  }
}

resource "aws_s3_bucket_versioning" "ml_artifacts" {
  bucket = aws_s3_bucket.ml_artifacts.id

  versioning_configuration {
    status = "Enabled"
  }
}

# CloudWatch log group
resource "aws_cloudwatch_log_group" "cqc_logs" {
  name              = "/cqc/fraud-detection"
  retention_in_days = 14
}

# Outputs
output "ecr_repository_url" {
  value = aws_ecr_repository.cqc_model.repository_url
}

output "s3_bucket" {
  value = aws_s3_bucket.ml_artifacts.bucket
}
