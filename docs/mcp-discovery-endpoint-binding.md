# Registered MCP discovery endpoint binding

A registered server ID, its endpoint and its upstream authentication configuration
are one binding. `/mcp/discover`, rebaseline discovery and boundary review use the
same discovery transport helper for both `legacy` and `2026-07-28` profiles.

When `server_id` is nonempty it must identify a live registry row. The helper
canonicalizes that row's URL and the required compatibility field `server_url`
using `core.url_security.canonicalize_outbound_url`. It compares the **entire
canonical string**. A conflict returns `mcp_discovery_endpoint_mismatch` before
credential resolution, HTTP client construction, DNS, network access or any
discovery write. It does not silently repair a conflicting request. A matching
request uses the canonical URL derived from the registry row.

The contract is the existing outbound HTTPX URL parser (pinned HTTPX 0.28.1),
with surrounding whitespace stripped, HTTP/HTTPS required, a hostname required,
and URL userinfo prohibited. This canonicalization does not perform DNS. The
normal outbound destination guard still runs after binding succeeds.
The same parser is applied again to its output because HTTPX 0.28.1 considers
default ports before lowercasing the scheme on its first pass.

| Component | Equivalence contract |
| --- | --- |
| Scheme | HTTPX normalizes case; HTTP and HTTPS differ. |
| Host | HTTPX normalizes case and IDNA; distinct hosts and trailing-dot spellings differ. Hostname-only equality is insufficient. |
| Port | An explicit scheme-default port equals its omission (HTTP 80, HTTPS 443). Other ports differ. |
| Path | HTTPX's canonical path is compared exactly, including case, trailing slash and retained percent escapes. Literal dot segments are normalized by HTTPX. An omitted root path and `/` remain distinct strings. |
| Query | Included exactly after HTTPX encoding. Order, repeated parameters, values and an explicit empty `?` matter. |
| Fragment | Included, even though it is not transmitted in the HTTP request target. Changing or adding a fragment, including empty `#`, is a conflict. |

For example, ` HTTPS://EXAMPLE.TEST:443/mcp ` and
`https://example.test/mcp` are equivalent. `/mcp` and `/other`, `/MCP`, `/mcp/`
or `/%6dcp` are not. This deliberately makes no claim that application-specific
aliases, percent-decoding rules or query reordering identify the same service.

Missing, null or empty `server_id` selects an **unauthenticated legacy preview**:
it does not look up a registration by URL, resolve registered credentials or
persist metadata under an inferred identity. A supplied unknown ID returns
`server_not_found` without discovery. Clients that previously omitted an ID to
implicitly obtain registered authentication must now supply that ID. Registered
legacy tools/list and MCP 2026 server/discover plus tools/list retain their
existing wire behavior, authentication headers and redirect policy.

Discovery retains the registry row it fetched, including its registration
generation, URL, authentication configuration and protocol profile. Every new
registration (including demo seeding) receives a fresh generation. Existing rows
migrate with an empty generation; subsequent unregister/re-register operations
receive a new one. Synchronous discovery persistence rechecks this binding while
holding the existing per-server database transaction and, on PostgreSQL, a row
lock. Existing metadata, snapshot and audit writers share that transaction.
Rebaseline candidate staging performs the same locked comparison. A stale result
is rejected before writing to a replacement registration. No database lock spans
the upstream network request. Receipt schemas and quarantine rules are unchanged.

Discovery transport and candidate validation failures contain bounded
categories/messages, without the endpoint URL, upstream body, headers, token,
exception chain or traceback.
Candidate failures include at most 16 rejected-tool summaries with digest labels,
static reasons and validator threat classes; the message counts all rejected tools.
Normal successful discovery still returns tool definitions and its canonical URL;
registry URLs should not be used as secret storage. The existing outbound client
keeps redirects disabled and suppresses HTTPX/HTTPCore URL logging by default.
Operator overrides of dependency logging are outside that default guarantee.

This is endpoint/credential binding for gateway-mediated discovery. It is not
complete SSRF prevention, DNS-rebinding prevention, upstream authentication or
MCP safety certification, or protection for traffic bypassing the gateway.
An already-sent request cannot be recalled if registration changes in flight;
its stale result cannot be persisted under the replacement binding. Environment
token-value rotation is not a registry generation change. Direct database edits
that deliberately restore an old generation and binding are outside the registry
API's lifecycle guarantee.
