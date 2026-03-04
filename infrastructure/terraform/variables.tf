variable "aws_region" {
  description = "AWS region"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Project name"
  type        = string
  default     = "cqc"
}

variable "environment" {
  description = "Environment (staging/production)"
  type        = string
  default     = "staging"
}
