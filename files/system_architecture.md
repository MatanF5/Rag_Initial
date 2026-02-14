    # System Architecture Overview

The backend system is composed of multiple microservices deployed on Kubernetes.

## Services
- API Gateway (Go)
- Authentication Service (Python)
- Analytics Service (Python)
- Frontend served via CDN

## Communication
- Services communicate over HTTP and gRPC.
- Kafka is used for asynchronous events.
- Redis is used for caching.

## Deployment
- All services are containerized using Docker.
- CI/CD pipelines deploy to staging and production.
- Observability is handled via OpenTelemetry.

## Notes
- Services are designed to be stateless.
- Horizontal scaling is preferred over vertical scaling.