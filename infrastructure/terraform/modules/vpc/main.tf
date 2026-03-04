# Placeholder VPC module - extend for full networking
# For minimal setup, default VPC is often sufficient

variable "vpc_cidr" {
  default = "10.0.0.0/16"
}

# Outputs for use by other modules
output "vpc_id" {
  value = "default"
}
