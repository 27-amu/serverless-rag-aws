#!/usr/bin/env bash
# Build the Lambda image, push it to ECR and apply the Terraform stack.
# Needs: AWS CLI v2 (configured), Docker, Terraform >= 1.5, Bedrock model access enabled.
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
TAG="$(git rev-parse --short HEAD 2>/dev/null || date +%s)"
cd "$(dirname "$0")/infra"

terraform init -input=false
# 1) Create the ECR repository first (the Lambdas need an image to exist).
terraform apply -input=false -auto-approve -var "region=$REGION" -target=aws_ecr_repository.app
REPO="$(terraform output -raw ecr_repository_url)"

# 2) Build for x86_64 Lambda and push. --provenance=false keeps a single-arch manifest Lambda accepts.
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${REPO%%/*}"
docker buildx build --platform linux/amd64 --provenance=false -t "$REPO:$TAG" --push ..

# 3) Everything else.
terraform apply -input=false -auto-approve -var "region=$REGION" -var "image_tag=$TAG"
echo
echo "API:    $(terraform output -raw api_url)"
echo "Bucket: $(terraform output -raw bucket_name)"
