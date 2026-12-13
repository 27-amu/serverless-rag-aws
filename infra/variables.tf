variable "region" {
  type    = string
  default = "us-east-1"
}

variable "project" {
  type    = string
  default = "serverless-rag"
}

variable "environment" {
  type    = string
  default = "dev"
}

variable "image_tag" {
  type    = string
  default = "latest"
}

variable "bedrock_embed_model" {
  type    = string
  default = "amazon.titan-embed-text-v2:0"
}

variable "bedrock_chat_model" {
  type        = string
  default     = "amazon.nova-micro-v1:0"
  description = "Any Bedrock model that supports the Converse API and is enabled in your account."
}

variable "min_score" {
  type    = number
  default = 0.25
}

variable "ingest_reserved_concurrency" {
  type        = number
  default     = 1
  description = "1 serialises index writes. Use -1 on new accounts whose concurrency limit is 10."
}
