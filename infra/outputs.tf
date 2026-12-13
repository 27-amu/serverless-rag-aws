output "api_url" {
  value = aws_apigatewayv2_api.http.api_endpoint
}

output "bucket_name" {
  value = aws_s3_bucket.docs.bucket
}

output "ecr_repository_url" {
  value = aws_ecr_repository.app.repository_url
}

output "analytics_table" {
  value = aws_dynamodb_table.analytics.name
}
