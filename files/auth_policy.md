# Authentication and Authorization Policy

All users must authenticate using OAuth 2.0 with OpenID Connect (OIDC).

## Authentication
- Users authenticate via an external Identity Provider (IdP).
- Access tokens are issued as JWTs.
- Tokens expire after 15 minutes.

## Authorization
- Role-Based Access Control (RBAC) is enforced.
- Roles include: admin, engineer, viewer.
- Admin users can access all internal APIs.
- Engineers can access development and staging systems.
- Viewers have read-only access.

## Multi-Factor Authentication
- MFA is required for all admin users.
- MFA is optional but recommended for engineers.
- Supported MFA methods include TOTP and hardware keys.

## Security Notes
- Tokens must never be logged.
- Secrets must not be exposed in prompts or logs.