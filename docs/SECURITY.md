
# RetinaAI Security and Privacy

## 1. Scope

RetinaAI is an academic research application.

The implemented security controls are intended
to protect the experimental application and its
local user data.

The project has not undergone independent
production security certification.

## 2. Password Security

User passwords are hashed using Argon2id.

The implementation uses pwdlib and
Argon2-compatible password hashing.

Password controls include:

- Minimum password length of 12 characters.
- Maximum password length of 128 characters.
- Secure password hashing.
- Password verification.
- Duplicate account rejection.
- Invalid credential rejection.

Plaintext user passwords are not stored
in the application database.

## 3. Session Security

The application uses server-side sessions.

Security measures include:

- Cryptographically generated session tokens.
- Hashed session tokens in the database.
- HttpOnly session cookies.
- SameSite Strict cookie policy.
- Configurable Secure cookie attribute.
- Eight-hour session expiration.
- Session rotation.
- Logout-based session revocation.
- Expired session rejection.

Production mode requires HTTPS and
secure session cookies.

## 4. Authentication Rate Limiting

The application implements process-local
sliding-window authentication rate limiting.

Configured limits include:

| Operation | Limit |
|---|---|
| Login | 5 attempts per 300-second window |
| Registration | 5 attempts per one-hour window |

Rate limiting includes configured account
and network-address protections.

The limiter has bounded in-memory state.

The current implementation is not a shared
distributed rate-limiting system.

## 5. Request Origin Protection

State-changing application operations are
protected by configured origin validation.

The default development origin is:

    http://127.0.0.1:8000

Production deployments must configure the
correct HTTPS application origin.

## 6. Upload Security

The application limits uploaded image sizes
and incoming request bodies.

| Protection | Configured Value |
|---|---|
| Maximum image size | 20 MiB |
| Maximum multipart body | 21 MiB |
| Maximum authentication body | 16 KiB |
| Request reception timeout | 60 seconds |
| Concurrent request-body reception | 2 |

Additional protections include:

- Image decoding and validation.
- Invalid Content-Length rejection.
- Duplicate Content-Length rejection.
- Request-length mismatch rejection.
- Oversized streamed request rejection.
- Temporary request storage cleanup.
- Client-disconnection cleanup.

These controls reduce resource exhaustion risk
but do not eliminate denial-of-service threats.

## 7. Response Security

The application implements security-related
HTTP response headers, including:

- Content type sniffing protection.
- Frame embedding restrictions.
- Referrer restrictions.
- Permissions policy.
- Cache restrictions for protected content.
- HSTS for applicable production HTTPS responses.

Content Security Policy hardening remains
part of future production security work.

## 8. Database Security

SQLite stores application accounts, session
records and optional saved analyses.

Security measures include:

- Parameterized SQL queries.
- Password hashing.
- Hashed session tokens.
- Account ownership verification.
- Foreign key enforcement.
- Protected application storage paths.

The database is not encrypted by the
application.

Operating system and deployment-level storage
protection must be configured separately.

## 9. Research Image Privacy

Prediction requests do not automatically
create persistent analysis history records.

Users must explicitly select the saving
option to retain an analysis.

Saved analysis records may contain:

- Selected model information.
- Predicted classification.
- Model probabilities.
- Creation timestamp.
- Original uploaded image bytes.

Generated Grad-CAM images and PDF reports
are not automatically stored in analysis history.

The current per-account history limits are:

- Maximum saved analyses: 10.
- Maximum stored image bytes: 50 MiB.

Saved records are accessible only to the
authenticated owning account through the
implemented application APIs.

## 10. Deletion and Retention Limitations

Users can delete their saved analyses.

Application-level deletion does not guarantee
secure physical erasure from database pages,
filesystem storage, or backups.

The current application does not implement:

- Application-level database encryption.
- Guaranteed secure deletion.
- Automated image expiration.
- A global persistent storage quota.
- Complete production retention governance.

Identifiable medical images must not be used
in the current research deployment.

## 11. Model Artifact Security

Inference artifacts use FP32 Safetensors.

Model security controls include:

- Trusted local manifest.
- SHA-256 artifact verification.
- Strict model state dictionary loading.
- Revision-pinned Hugging Face retrieval.
- Local model priority.
- Remote loading disabled by default.
- Private model repository access.

Artifact integrity verification confirms
matching file content.

It does not independently establish clinical
validity, model safety, or complete upstream
supply-chain trust.

## 12. Credential Management

Credentials must never be included in:

- Git commits.
- Source code.
- Documentation.
- Shared screenshots.
- Public logs.
- Distributed backup archives.

Hugging Face credentials should use the
minimum necessary repository permissions.

Deployment secrets must be provided through
protected environment configuration or
an appropriate secret-management service.

## 13. Repository Privacy

Version-control exclusion rules protect:

- Raw and processed datasets.
- Model weights.
- Runtime databases.
- Private model administration scripts.
- Local backups.
- Environment credentials.
- Original training notebooks.
- Individual prediction records.
- Generated verification tensors.

Only selected aggregate research outputs
are eligible for source control.

Git ignore rules do not replace source-code,
secret and Git history security audits.

## 14. Security Verification

The application has passed integration
tests covering:

| Test Area | Status |
|---|---|
| Authentication | Passed |
| Authentication rate limiting | Passed |
| Upload security | Passed |
| Privacy and session security | Passed |
| Analysis history ownership | Passed |
| Resource management | Passed |

The complete regression pipeline passed
10 of 10 suites with 135 reported checks
in passed suites.

These results describe the tested
development environment.

They are not a guarantee that the
application is free from vulnerabilities.

## 15. Dependency Security

Dependency versions are explicitly recorded
in the requirements files.

Dependency vulnerability auditing is supported
through pip-audit.

Known-vulnerability scans have limitations
and may not fully cover specialized binary
packages or newly disclosed vulnerabilities.

A fresh dependency audit is required
before repository publishing and deployment.

## 16. Outstanding Production Security Work

Before broader deployment, the project requires:

- Verified HTTPS configuration.
- Secure reverse proxy configuration.
- Trusted proxy handling.
- Content Security Policy review.
- Protected persistent database storage.
- Image retention and deletion policies.
- Storage quota boundary testing.
- Production resource and concurrency testing.
- Fresh dependency vulnerability auditing.
- Secret and Git history scanning.
- Deployment-specific access controls.

Multiple independent application workers
may duplicate model memory and rate limiter
state.

The currently verified configuration is
a single-process research application.

## 17. Vulnerability Reporting

Security concerns should be reported privately
to the project maintainers.

Do not include real credentials, identifiable
patient images, or sensitive clinical records
in a vulnerability report.


## Final Repository Audit - 1 December 2026

The repository underwent a preliminary security and
privacy audit before GitHub publishing preparation.

| Audit Component | Result |
|---|---|
| Publishing candidates inspected | 123 |
| Historical Git commits inspected | 5 |
| Unique historical blobs inspected | 37 |
| Automated security findings | 0 |
| Research plot visual review | 6/6 passed |
| Research plot metadata review | 6/6 passed within inspected scope |
| Dataset consistency checks | 36/36 passed |
| Original aggregate research checksum | Matched |
| Git object integrity | Passed |
| Known dependency vulnerabilities | None reported in audited packages |

The dependency vulnerability audit skipped the
specialized CPU builds of PyTorch and TorchVision.

A supplementary audit of their corresponding base
versions reported no known vulnerabilities.

This supplementary audit does not independently
verify the installed CPU binary distributions.

The repository audit used filename checks, pattern-based
credential detection, historical Git content inspection,
and aggregate research data verification.

These checks do not guarantee the absence of every
possible credential, vulnerability, or privacy risk.

Public redistribution clearance, original upstream
license notice review, and production security
validation remain outstanding.


## 18. Disclaimer

RetinaAI is a research prototype.

It has not been clinically validated,
independently security-certified, or
approved for medical diagnosis.
