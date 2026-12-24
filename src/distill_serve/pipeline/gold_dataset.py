"""Curated Gold Evaluation Set builder and loader (60 diverse B2B SaaS support tickets).

HONESTY NOTICE:
Every record in `data/gold/support_tickets_gold.jsonl` carries `"synthetic": true` and
`"data_origin": "synthetic_gold_curated_v1"`. When deploying to production, replace or
augment this file with human-annotated production support tickets.
"""

from __future__ import annotations

import json
from pathlib import Path

from distill_serve.models.stubs import deterministic_oracle_triage
from distill_serve.schemas import (
    CustomerTier,
    IntakeChannel,
    LabeledTicketExample,
    TicketInput,
)

GOLD_SCENARIO_BLUEPRINTS: list[tuple[CustomerTier, IntakeChannel, str, str]] = [
    # 1. DATA_PIPELINE_OUTAGE (8 cases)
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.PAGER_WEBHOOK,
        "PROD DOWN: Kafka ingestion API returning 503 Service Unavailable in us-east-1",
        "Our primary event pipeline started throwing HTTP 503 Service Unavailable across all us-east-1 ingestion endpoints at 02:14 UTC. Zero events are landing in Snowflake. Immediate SRE escalation required.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.SLACK_CONNECT,
        "Warehouse sync halted with 45-minute ingestion lag on eu-central cluster",
        "We are seeing a severe pipeline outage on our eu-central workspace. Kafka ingestion lag has crossed 12M records and warehouse sync halted completely. Production analytics dashboards are stale.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.PAGER_WEBHOOK,
        "Zero events delivered to BigQuery sink since 09:00 UTC deployment",
        "After 09:00 UTC, our production ingestion pipeline stopped delivering rows. Status page shows green, but our webhook and Kafka ingestion metrics show data loss on partition 4.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.EMAIL,
        "Stream processor pipeline outage causing dead-letter queue spike",
        "Our production stream transformation pipeline is failing with 503 Service Unavailable errors from the ingestion coordinator. Over 400k events are stuck in the DLQ.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.WEB_FORM,
        "Ingestion lag of 2 hours on clickstream topic",
        "Hi team, our clickstream pipeline is experiencing a 2-hour ingestion lag since this morning. No schema changes were made on our end; please check the ingestion cluster health.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.PAGER_WEBHOOK,
        "PROD DOWN: Complete data loss on CDC Postgres replication connector",
        "Urgent: Our CDC replication connector crashed with out-of-memory errors and warehouse sync halted. Production order fulfillment depends on this real-time feed.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.EMAIL,
        "Intermittent 503 Service Unavailable on batch parquet upload endpoint",
        "Roughly 30% of our hourly batch uploads are failing with 503 Service Unavailable from the ingestion gateway. Retries eventually succeed but latency is degraded.",
    ),
    (
        CustomerTier.FREE,
        IntakeChannel.WEB_FORM,
        "Sandbox test events showing ingestion lag in developer console",
        "I am testing the free tier in my dev project and noticed a 20-minute ingestion lag before events show up in the live debugger.",
    ),
    # 2. SECURITY_AND_COMPLIANCE (8 cases)
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.PAGER_WEBHOOK,
        "URGENT SECURITY: Suspected compromised key and unauthorized access in audit logs",
        "Our SIEM detected API calls from an unrecognized IP range using a service account token leak. Please revoke all active tokens for org_9921 immediately and preserve audit log tamper evidence.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.SLACK_CONNECT,
        "Active token leak detected in public CI log — emergency rotation needed",
        "One of our contractors accidentally printed a workspace master key in a public build log. We see unauthorized access attempts on audit logs. Escalate to security immediately.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.EMAIL,
        "Missing immutable events in audit log tamper verification check",
        "During our quarterly security review, we noticed a 15-minute gap in the cryptographic hash chain for our audit log export. We need IAM Security to verify audit log integrity.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.EMAIL,
        "SOC2 Type II bridge letter and penetration test executive summary request",
        "Our vendor risk committee requires your latest SOC2 Type II report and annual penetration test summary to complete our enterprise security and compliance renewal.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.WEB_FORM,
        "GDPR deletion request SLA verification for EU customer records",
        "We submitted 14 GDPR deletion requests via the privacy API 25 days ago. Can your compliance team confirm cryptographic erasure across cold backups and audit logs?",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.EMAIL,
        "Vulnerability disclosure inquiry regarding CVE-2026-4109 in agent image",
        "Our container scanner flagged CVE-2026-4109 in your log forwarder container image v2.4.1. Please provide a patched digest or security advisory.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.SLACK_CONNECT,
        "Suspicious unauthorized access alert from disabled contractor account",
        "We disabled a user yesterday, yet our audit logs show a read query executed under their principal ID two hours ago. Please investigate this potential security breach immediately.",
    ),
    (
        CustomerTier.FREE,
        IntakeChannel.WEB_FORM,
        "Question about HIPAA BAA availability and SOC2 compliance documentation",
        "We are evaluating the platform for a healthcare startup. At what subscription tier can we sign a HIPAA BAA and access SOC2 security documentation?",
    ),
    # 3. AUTH_AND_SSO (8 cases)
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.SLACK_CONNECT,
        "Okta SAML SSO login failing for all 450 engineers after certificate rotation",
        "We rotated our Okta IdP X.509 signing certificate 20 minutes ago and uploaded the new metadata XML, but every SSO login fails with SAML signature validation error. Entire org is blocked.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.EMAIL,
        "SCIM provisioning returning 409 Conflict when syncing Azure AD groups",
        "Our automated SCIM provisioning connector in Entra ID is failing to sync role assignments to the auth service, blocking 30 new hires from accessing production dashboards.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.SLACK_CONNECT,
        "OIDC login redirect loop with invalid_grant error on custom domain",
        "Users logging in via Google Workspace OIDC are stuck in an infinite MFA loop returning `invalid_grant` from `/oauth/token`. Happening across all browser sessions.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.EMAIL,
        "JWT signature verification failing on service-to-service OAuth tokens",
        "After upgrading to JWKS endpoint v2, our backend microservices are rejecting JWT signature headers issued by the auth service with `kid not found`.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.WEB_FORM,
        "User locked out in MFA loop after losing hardware authenticator phone",
        "One of our project admins lost their phone and recovery codes. They are stuck in an MFA loop and need an MFA reset on their account.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.PAGER_WEBHOOK,
        "PROD DOWN: SAML assertion consumer service returning 500 on SSO login",
        "No enterprise users can authenticate into the control plane via SAML SSO login. The `/sso/acs` endpoint is throwing HTTP 500 Internal Server Error.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.EMAIL,
        "How to configure SAML JIT group mapping for read-only analysts",
        "We are setting up Okta SAML and want users in the `analytics-readonly` group to map automatically to the Viewer role on first SSO login.",
    ),
    (
        CustomerTier.FREE,
        IntakeChannel.WEB_FORM,
        "GitHub OAuth social login button returns invalid_grant on Firefox",
        "When I click Sign in with GitHub on the free tier login page, I get an `invalid_grant` error message unless I clear cookies.",
    ),
    # 4. API_AND_RATE_LIMITS (8 cases)
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.SLACK_CONNECT,
        "Unexpected HTTP 429 Too Many Requests on production webhook dispatcher",
        "Our enterprise contract includes 5,000 RPS burst capacity, but we are getting HTTP 429 rate limit responses at 1,200 RPS on `/v2/webhooks/dispatch`, causing production order delays.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.EMAIL,
        "API gateway 504 timeout and webhook timeout on bulk export endpoint",
        "Requests to `/v2/events/query` with a 24-hour window consistently hit an API gateway 504 timeout after 29 seconds. Our automated reporting job is broken.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.PAGER_WEBHOOK,
        "PROD DOWN: Webhook dispatcher dropping 80% of callbacks with HTTP 429",
        "Critical issue: outbound webhook dispatcher is throttling our primary fulfillment endpoint with HTTP 429 Too Many Requests despite zero traffic increase on our side.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.SLACK_CONNECT,
        "GraphQL quota exhausted prematurely due to nested query cost calculation",
        "Our integration started failing with `GRAPHQL_QUOTA_EXCEEDED` and HTTP 429 errors even though we only send 40 requests per minute.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.WEB_FORM,
        "Requesting temporary burst throttle increase for weekend data migration",
        "We are migrating 10M historical records this Saturday and want to know if our Pro tier API rate limit can be temporarily raised to avoid HTTP 429 errors.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.EMAIL,
        "Webhook timeout retry backoff policy not honoring Retry-After header",
        "When our receiver returns 429 with `Retry-After: 30`, your webhook dispatcher retries after 1 second instead of waiting 30 seconds.",
    ),
    (
        CustomerTier.FREE,
        IntakeChannel.WEB_FORM,
        "Getting HTTP 429 Too Many Requests when running local integration tests",
        "My pytest suite hits the free tier rate limit after 60 requests per minute. Is there a mock header or sandbox rate limit bucket I can use?",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.EMAIL,
        "Cursor pagination token expiring during large REST API list traversal",
        "When paginating through `/v1/customers` under normal API rate limits, the cursor expires after 5 minutes with a 400 error before we finish reading all pages.",
    ),
    # 5. BILLING_AND_INVOICING (7 cases)
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.EMAIL,
        "Incorrect overage fee of $18,400 on annual enterprise invoice INV-9042",
        "Our October invoice INV-9042 includes an $18,400 event overage fee, but our signed order form specifies pooled annual commitment pricing with no monthly overage penalties.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.EMAIL,
        "Duplicate charge on corporate AMEX card for invoice INV-7731",
        "Our accounting department flagged a duplicate charge of $2,950 on our corporate credit card for October's subscription. Please refund the duplicate charge immediately.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.WEB_FORM,
        "Need VAT tax ID added to past three monthly invoices for EU audit",
        "Hello, we forgot to enter our German VAT tax number (`DE998877665`) when upgrading to Pro. Could Billing Ops reissue the last 3 PDF invoices with reverse-charge VAT applied?",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.SLACK_CONNECT,
        "Seat proration calculation error after removing 12 inactive seats",
        "We removed 12 user seats prior to our renewal date, but the billing engine still charged us for 50 seats without applying seat proration.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.EMAIL,
        "ACH wire transfer remittance matching and PO number update on invoice",
        "Our AP team sent a $72,000 wire transfer yesterday (ref WT-88210). Please attach PO #PO-2026-119 to the open invoice and mark the balance paid.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.EMAIL,
        "Credit card declined despite valid expiration date in billing portal",
        "I am trying to update our Visa corporate credit card in the billing portal, but the form fails with a generic card error even though our bank sees no block.",
    ),
    (
        CustomerTier.FREE,
        IntakeChannel.WEB_FORM,
        "Accidental upgrade to Pro plan — requesting cancellation and refund",
        "I clicked the wrong trial button and was billed $99 on my personal credit card. We have zero usage; could we get a refund and revert to the Free plan?",
    ),
    # 6. SDK_AND_INTEGRATION (7 cases)
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.SLACK_CONNECT,
        "Terraform provider v1.9.0 crashing with state lock panic on workspace_rule",
        "Upgrading your Terraform provider from 1.8.2 to 1.9.0 causes a nil pointer dereference and state lock failure whenever `resource.workspace_rule` has an empty tags map.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.EMAIL,
        "Python SDK v3.4 async client memory leak under high concurrency",
        "When using `AsyncTriageClient` in Python SDK v3.4 with `asyncio.gather`, resident memory grows by 50MB/hour due to unclosed `httpx` connection pools.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.WEB_FORM,
        "Go client gRPC stub failing TLS ALPN handshake behind Envoy proxy",
        "Our Go microservices using your gRPC stub v2.1 fail to connect through our egress Envoy proxy with `tls: no application protocol`.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.EMAIL,
        "TypeScript SDK ESM import error in Next.js 15 App Router build",
        "Importing `@platform/sdk` in a Next.js server component fails during webpack bundling with `ERR_PACKAGE_PATH_NOT_EXPORTED`.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.EMAIL,
        "Helm chart v4.2 missing PodDisruptionBudget and custom tolerations",
        "Our Kubernetes platform team cannot deploy the self-hosted relay Helm chart to production EKS because `tolerations` are not templated onto the daemonset spec.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.WEB_FORM,
        "Terraform provider drift detected on every plan for webhook secret field",
        "Running `terraform plan` always marks `webhook_endpoint.secret` as changed even when no configuration has been modified.",
    ),
    (
        CustomerTier.FREE,
        IntakeChannel.WEB_FORM,
        "Python SDK quickstart example raises AttributeError on Python 3.13",
        "Hi, I followed the README example for the Python SDK on Python 3.13 and got an AttributeError when calling `client.events.flush()`.",
    ),
    # 7. FEATURE_REQUEST (7 cases)
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.SLACK_CONNECT,
        "Feature request: Terraform export button for existing dashboard alerts",
        "We love the alerting engine! Our SRE team would love to see a one-click 'Export to HCL' feature in the Dashboard UI to codify manually created alerts.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.WEB_FORM,
        "Feature request: dark mode and custom color palette for embedded charts",
        "Thank you for the recent speed improvements. Could you add a dark mode theme and custom color hex support for iframe-embedded dashboard widgets?",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.EMAIL,
        "Enhancement request: Slack thread unfurling for shared trace links",
        "Great product overall! It would be super helpful if pasting a trace URL into Slack automatically unfurled a summary preview with latency and status.",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.EMAIL,
        "Roadmap inquiry: native Iceberg table sink for multi-region workspaces",
        "We are planning our Q1 data architecture and would love to see native Apache Iceberg catalog integration on your product roadmap.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.WEB_FORM,
        "Feature request: export CSV option for filtered audit log searches",
        "We appreciate the new filter syntax in the dashboard! Please add an export CSV option so non-technical auditors can download filtered views.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.EMAIL,
        "Enhancement: weekly digest email summarizing top 5 noisy alert rules",
        "Our team is a big fan of the platform. We would love a weekly summary email highlighting our noisiest alert rules to help reduce alert fatigue.",
    ),
    (
        CustomerTier.FREE,
        IntakeChannel.WEB_FORM,
        "Feature request: vim keybindings in the web SQL query editor",
        "Love the fast web query editor! Adding optional vim keybindings would make editing complex SQL queries much faster.",
    ),
    # 8. ACCOUNT_MANAGEMENT (7 cases)
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.EMAIL,
        "Transfer primary organization owner role after VP of Engineering departure",
        "Our former VP of Engineering left the company last Friday. Please transfer the primary Organization Owner role in the dashboard UI to `ctaylor@acme-corp.io`.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.SLACK_CONNECT,
        "Consolidate two separate business workspaces under single parent org",
        "Following our acquisition of DataPulse Inc., we need Customer Success to help merge their workspace (`ws_4410`) into our primary parent organization.",
    ),
    (
        CustomerTier.BUSINESS,
        IntakeChannel.EMAIL,
        "Update primary technical contact email list for maintenance notifications",
        "Please add `platform-ops@finserve.io` to our account's scheduled maintenance notification list and remove two legacy distribution addresses.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.WEB_FORM,
        "Rename workspace slug and update organization display name after rebrand",
        "Our startup recently rebranded from CloudMetrics to VeraPulse. How can we update our organization slug in the dashboard UI without breaking links?",
    ),
    (
        CustomerTier.ENTERPRISE,
        IntakeChannel.EMAIL,
        "Schedule quarterly business review (QBR) and workspace adoption audit",
        "We would like to schedule our Q4 executive QBR with Customer Success to review workspace seat utilization and upcoming team onboarding.",
    ),
    (
        CustomerTier.PRO,
        IntakeChannel.EMAIL,
        "Increase sandbox sub-project limit from 3 to 5 for QA staging environments",
        "Our team needs two additional staging sub-projects under our Pro account to mirror our QA and UAT environments.",
    ),
    (
        CustomerTier.FREE,
        IntakeChannel.WEB_FORM,
        "How to delete unused personal sandbox workspace and unlink GitHub email",
        "I created a test workspace with my work email by mistake and want to delete the empty sandbox workspace so I can accept my team's invite.",
    ),
]


def build_curated_gold_dataset() -> list[LabeledTicketExample]:
    """Construct the 60-example labelled gold evaluation dataset."""
    examples: list[LabeledTicketExample] = []
    for idx, (tier, channel, subject, body) in enumerate(GOLD_SCENARIO_BLUEPRINTS, start=1):
        ticket = TicketInput(
            ticket_id=f"GOLD-{idx:04d}",
            customer_tier=tier,
            channel=channel,
            subject=subject,
            body=body,
            synthetic=True,
        )
        label = deterministic_oracle_triage(ticket)
        examples.append(
            LabeledTicketExample(
                ticket=ticket,
                label=label,
                synthetic=True,
                data_origin="synthetic_gold_curated_v1",
                teacher_confidence=1.0,
                raw_teacher_json=json.dumps(label.model_dump(mode="json"), sort_keys=True),
            )
        )
    return examples


def save_gold_dataset(path: str | Path) -> Path:
    """Write the curated gold dataset to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    examples = build_curated_gold_dataset()
    with out_path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.model_dump(mode="json"), sort_keys=True) + "\n")
    return out_path


def load_gold_dataset(path: str | Path) -> list[LabeledTicketExample]:
    """Load the gold evaluation dataset from JSONL (auto-creating if missing)."""
    in_path = Path(path)
    if not in_path.exists():
        save_gold_dataset(in_path)
    examples: list[LabeledTicketExample] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            examples.append(LabeledTicketExample.model_validate_json(line))
    return examples
