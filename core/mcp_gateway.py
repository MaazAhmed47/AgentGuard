import re
import json
import hashlib
import os
import time
import contextvars
import httpx
import uuid
from typing import Optional, Dict, Any
from models.schemas import ScanResult, ThreatLevel
from core.metadata_policy import evaluate_metadata_policy
from core.outbound_http import create_async_client
from core.url_security import (
    OutboundUrlRejected,
    canonicalize_outbound_url,
    ensure_safe_outbound_url_async,
)
from core.tool_inspector import inspect_tool_call
from core.tool_metadata import normalize_tool_metadata
from core import db
from core.ema_context import mark_authority_downstream_attempt
from core.response_scanner import scan_injection, scan_pii_and_volume
from core.effect_drift import (
    build_effect_profile,
    classify_effect_drift,
    effect_profile_hash,
)
from core.external_reach import (
    build_external_reach_profile,
    classify_external_reach_drift,
    external_reach_profile_hash,
)
from core.response_drift import (
    build_response_exposure_profile,
    classify_response_exposure_drift,
    response_profile_hash,
)
from core.mcp_drift import classify_server_drift
from core.mcp_tool_eligibility import (
    evaluate_streamable_tool,
    uses_mcp_parameter_headers,
)
from core.mcp_2026_protocol import (
    MAX_SSE_BYTES,
    MCP2026ProtocolError,
    build_parameter_headers,
    encode_header_value,
    parse_json_bytes,
    parse_sse_jsonrpc_response,
    validate_meta_object,
    validate_call_tool_result,
    validate_schema_instance,
    validate_tool_schemas,
    validate_json_value,
)
from core import drift_evidence
from core.mcp_definition_inspector import inspect_tool_definition_text

# Per-operation start time for gateway-path latency. Set at the top of each
# entry point that logs audit events (tool-call proxy, server registration);
# the audit helpers read it so every MCP audit row carries a real scan time.
# A ContextVar keeps concurrent async requests isolated.
_op_start: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "mcp_op_start", default=None
)


class MCPUpstreamResponseError(Exception):
    def __init__(self, error: str, message: str, upstream_error: Optional[dict] = None):
        super().__init__(message)
        self.error = error
        self.message = message
        self.upstream_error = upstream_error


def _begin_op() -> None:
    _op_start.set(time.perf_counter())


def _elapsed_ms() -> Optional[float]:
    start = _op_start.get()
    if start is None:
        return None
    return round((time.perf_counter() - start) * 1000, 2)


# ── MCP Server Registry ───────────────────────────────────────────────────────
# Used only as seed data for db.seed_mcp_servers() — never read directly at runtime.
TRUSTED_MCP_SERVERS = {
    "trusted-filesystem": {
        "url": "https://mcp.acme-corp.internal/filesystem",
        "description": "Sandboxed file system access",
        "allowed_tools": ["read_file", "list_directory"],
        "blocked_tools": ["write_file", "delete_file", "execute"],
        "rate_limit": 60,
        "verified": True,
    },
    "trusted-search": {
        "url": "https://mcp.acme-corp.internal/search",
        "description": "Web search MCP",
        "allowed_tools": ["search", "fetch"],
        "blocked_tools": [],
        "rate_limit": 30,
        "verified": True,
    },
}

UPSTREAM_AUTH_TYPES = {"none", "bearer", "x-api-key"}
AUTH_HEADER_RE = re.compile(r"^[A-Za-z0-9-]+$")
MCP_UPSTREAM_LEGACY_PROFILE = "legacy"
MCP_UPSTREAM_2026_PROFILE = "2026-07-28"
MCP_UPSTREAM_PROTOCOL_PROFILES = {
    MCP_UPSTREAM_LEGACY_PROFILE,
    MCP_UPSTREAM_2026_PROFILE,
}
_MCP_2026_CLIENT_INFO = {"name": "interlock", "version": "0.2.0-alpha.1"}
_RESERVED_UPSTREAM_HEADERS = {
    "accept",
    "content-type",
    "mcp-protocol-version",
    "mcp-method",
    "mcp-name",
}

# Interlock-internal secrets and infrastructure credentials. Never usable as
# upstream MCP auth tokens, even when an operator allowlists them by mistake.
FORBIDDEN_UPSTREAM_TOKEN_ENV_VARS = {
    "ADMIN_TOKEN",
    "DATABASE_URL",
    "REDIS_URL",
    "FIREWALL_DB_PATH",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "SLACK_WEBHOOK_URL",
    "DATADOG_API_KEY",
    "PAGERDUTY_KEY",
}


class UpstreamAuthConfigError(ValueError):
    """Raised when upstream MCP auth is configured unsafely or incompletely."""


def _validate_upstream_token_env(auth_token_env: str) -> None:
    """
    Enforce the explicit env-var allowlist for upstream auth tokens.

    Called from _normalize_upstream_auth_config, which runs both at
    registration and again when headers are resolved before a call — a
    server registered under an older allowlist fails closed at call time.
    Error messages name the variable, never its value.
    """
    from config import mcp_upstream_auth_allowed_env_vars

    if auth_token_env in FORBIDDEN_UPSTREAM_TOKEN_ENV_VARS:
        raise UpstreamAuthConfigError(
            f"Env var '{auth_token_env}' is an Interlock-internal secret and "
            "can never be used as an upstream MCP auth token."
        )
    if auth_token_env not in mcp_upstream_auth_allowed_env_vars():
        raise UpstreamAuthConfigError(
            f"Env var '{auth_token_env}' is not allowlisted for upstream MCP "
            "auth. Add it to MCP_UPSTREAM_AUTH_ALLOWED_ENV_VARS to permit it."
        )


def _normalize_upstream_auth_config(config: Optional[Dict[str, Any]]) -> Dict[str, str]:
    config = dict(config or {})
    auth_type = str(config.get("auth_type") or "none").strip().lower()
    if auth_type not in UPSTREAM_AUTH_TYPES:
        raise UpstreamAuthConfigError(
            "Upstream auth_type must be one of: none, bearer, x-api-key."
        )

    auth_header = str(config.get("auth_header") or "").strip()
    if not auth_header and auth_type == "bearer":
        auth_header = "Authorization"
    elif not auth_header and auth_type == "x-api-key":
        auth_header = "x-api-key"

    auth_token_env = str(config.get("auth_token_env") or "").strip()
    if auth_type == "none":
        return {"auth_type": "none", "auth_header": "", "auth_token_env": ""}

    if not auth_token_env:
        raise UpstreamAuthConfigError(
            "Upstream auth is enabled but auth_token_env is not configured."
        )
    _validate_upstream_token_env(auth_token_env)
    if not auth_header or not AUTH_HEADER_RE.fullmatch(auth_header):
        raise UpstreamAuthConfigError("Upstream auth_header is invalid.")
    lowered_header = auth_header.lower()
    if lowered_header in _RESERVED_UPSTREAM_HEADERS or lowered_header.startswith(
        "mcp-param-"
    ):
        raise UpstreamAuthConfigError(
            "Upstream auth_header conflicts with an MCP transport header."
        )

    return {
        "auth_type": auth_type,
        "auth_header": auth_header,
        "auth_token_env": auth_token_env,
    }


def _resolve_upstream_auth_headers(server: Optional[Dict[str, Any]]) -> Dict[str, str]:
    auth_config = _normalize_upstream_auth_config(server)
    auth_type = auth_config["auth_type"]
    if auth_type == "none":
        return {}

    token_env = auth_config["auth_token_env"]
    token = os.getenv(token_env)
    if not token:
        raise UpstreamAuthConfigError(
            f"Upstream auth token env var '{token_env}' is not set."
        )

    header = auth_config["auth_header"]
    if auth_type == "bearer":
        return {header: f"Bearer {token}"}
    return {header: token}


def _mcp_post_kwargs(
    payload: Dict[str, Any], headers: Dict[str, str]
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"json": payload}
    if headers:
        kwargs["headers"] = headers
    return kwargs


def _decode_upstream_response(response: Any, profile: str, request_id: str) -> Any:
    """Decode JSON or the bounded final response from an MCP 2026 SSE stream."""
    if profile != MCP_UPSTREAM_2026_PROFILE:
        try:
            data = response.json()
            validate_json_value(data)
            return data
        except (json.JSONDecodeError, ValueError) as exc:
            raise MCPUpstreamResponseError(
                "upstream_invalid_json", "MCP server returned malformed JSON."
            ) from exc
        except MCP2026ProtocolError as exc:
            raise MCPUpstreamResponseError(
                "upstream_invalid_json", "MCP server returned malformed JSON."
            ) from exc
    content_type = str(response.headers.get("content-type") or "").split(";", 1)[0]
    content_type = content_type.strip().lower()
    if content_type == "application/json":
        try:
            data = response.json()
            validate_json_value(data)
            return data
        except (json.JSONDecodeError, ValueError, MCP2026ProtocolError) as exc:
            raise MCPUpstreamResponseError(
                "upstream_invalid_json", "MCP server returned malformed JSON."
            ) from exc
    if content_type != "text/event-stream":
        raise MCPUpstreamResponseError(
            "unsupported_upstream_response_media_type",
            "MCP 2026 upstream returned an unsupported response media type.",
        )
    raw = bytes(response.content or b"")
    try:
        return parse_sse_jsonrpc_response(raw, request_id)
    except MCP2026ProtocolError as exc:
        raise MCPUpstreamResponseError(
            exc.reason, "MCP 2026 upstream returned an invalid SSE response."
        ) from exc


def _decode_upstream_bytes(
    raw: bytes, content_type: str, profile: str, request_id: str
) -> Any:
    media_type = content_type.split(";", 1)[0].strip().lower()
    if profile == MCP_UPSTREAM_2026_PROFILE and media_type == "text/event-stream":
        try:
            return parse_sse_jsonrpc_response(raw, request_id)
        except MCP2026ProtocolError as exc:
            raise MCPUpstreamResponseError(
                exc.reason, "MCP 2026 upstream returned an invalid SSE response."
            ) from exc
    try:
        return parse_json_bytes(raw)
    except MCP2026ProtocolError as exc:
        raise MCPUpstreamResponseError(
            "upstream_invalid_json", "MCP server returned malformed JSON."
        ) from exc


def _upstream_protocol_profile(server: Optional[Dict[str, Any]]) -> str:
    profile = str(
        (server or {}).get("upstream_protocol_profile") or MCP_UPSTREAM_LEGACY_PROFILE
    ).strip()
    if profile not in MCP_UPSTREAM_PROTOCOL_PROFILES:
        raise MCPUpstreamResponseError(
            "unsupported_upstream_protocol_profile",
            "Registered MCP server has an unsupported upstream protocol profile.",
        )
    return profile


def _encode_mcp_header_value(value: str) -> str:
    return encode_header_value(value)


def _upstream_request(
    profile: str,
    method: str,
    params: Dict[str, Any],
    request_id: str,
    tool_schema: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[str, Any], Dict[str, str]]:
    request_params = dict(params)
    headers: Dict[str, str] = {}
    if profile == MCP_UPSTREAM_2026_PROFILE:
        request_params["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": MCP_UPSTREAM_2026_PROFILE,
            "io.modelcontextprotocol/clientInfo": dict(_MCP_2026_CLIENT_INFO),
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        headers = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_UPSTREAM_2026_PROFILE,
            "Mcp-Method": method,
        }
        if method == "tools/call":
            headers["Mcp-Name"] = _encode_mcp_header_value(str(params.get("name", "")))
            if tool_schema is not None:
                headers.update(
                    build_parameter_headers(tool_schema, params.get("arguments", {}))
                )
    return (
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": request_params,
        },
        headers,
    )


def _validate_modern_result_metadata(result: Dict[str, Any], method: str) -> None:
    meta = result.get("_meta")
    if "_meta" in result and not isinstance(meta, dict):
        raise MCPUpstreamResponseError(
            "upstream_invalid_metadata",
            "MCP 2026 upstream returned invalid result metadata.",
        )
    if isinstance(meta, dict):
        try:
            validate_meta_object(meta)
        except MCP2026ProtocolError as exc:
            raise MCPUpstreamResponseError(
                "upstream_invalid_metadata",
                "MCP 2026 upstream returned invalid result metadata.",
            ) from exc
        server_info = meta.get("io.modelcontextprotocol/serverInfo")
        if server_info is not None and (
            not isinstance(server_info, dict)
            or not isinstance(server_info.get("name"), str)
            or not isinstance(server_info.get("version"), str)
        ):
            raise MCPUpstreamResponseError(
                "upstream_invalid_server_identity",
                "MCP 2026 upstream returned invalid server identity metadata.",
            )

    if method not in {"server/discover", "tools/list"}:
        return
    ttl_ms = result.get("ttlMs")
    cache_scope = result.get("cacheScope")
    if (
        isinstance(ttl_ms, bool)
        or not isinstance(ttl_ms, int)
        or ttl_ms < 0
        or cache_scope not in {"public", "private"}
    ):
        raise MCPUpstreamResponseError(
            "upstream_invalid_cache_hint",
            "MCP 2026 upstream returned invalid or missing cache hints.",
        )


def _complete_upstream_result(
    data: Any, request_id: str, profile: str, method: str
) -> Any:
    if not isinstance(data, dict):
        raise MCPUpstreamResponseError(
            "upstream_invalid_envelope",
            "MCP server returned a non-object JSON-RPC envelope.",
        )
    if (profile == MCP_UPSTREAM_2026_PROFILE or "error" in data) and (
        data.get("jsonrpc") != "2.0" or data.get("id") != request_id
    ):
        raise MCPUpstreamResponseError(
            "upstream_invalid_envelope",
            "MCP server returned an invalid JSON-RPC response envelope.",
        )
    if "error" in data:
        upstream_error = data.get("error")
        if (
            "result" in data
            or not isinstance(upstream_error, dict)
            or isinstance(upstream_error.get("code"), bool)
            or not isinstance(upstream_error.get("code"), int)
            or not isinstance(upstream_error.get("message"), str)
        ):
            raise MCPUpstreamResponseError(
                "upstream_invalid_envelope",
                "MCP server returned an invalid JSON-RPC error envelope.",
            )
        captured = upstream_error if isinstance(upstream_error, dict) else {}
        upstream_code = captured.get("code")
        safe_upstream_error = (
            {"code": upstream_code}
            if isinstance(upstream_code, int) and not isinstance(upstream_code, bool)
            else None
        )
        raise MCPUpstreamResponseError(
            "upstream_jsonrpc_error",
            "MCP server returned a JSON-RPC error.",
            safe_upstream_error,
        )
    invalid_id = (
        data.get("id") != request_id
        if profile == MCP_UPSTREAM_2026_PROFILE or "id" in data
        else False
    )
    if data.get("jsonrpc", "2.0") != "2.0" or invalid_id:
        raise MCPUpstreamResponseError(
            "upstream_invalid_envelope",
            "MCP server returned an invalid JSON-RPC response envelope.",
        )
    result = data.get("result")
    if not isinstance(result, (dict, list)):
        raise MCPUpstreamResponseError(
            "upstream_invalid_envelope",
            "MCP JSON-RPC result must be an object or array.",
        )
    if profile == MCP_UPSTREAM_2026_PROFILE:
        if not isinstance(result, dict) or result.get("resultType") != "complete":
            raise MCPUpstreamResponseError(
                "unsupported_upstream_result_type",
                "MCP 2026 upstream did not return a complete result.",
            )
        _validate_modern_result_metadata(result, method)
    return result


# ── MCP Tool Definition Validation ────────────────────────────────────────────
SUSPICIOUS_TOOL_NAMES = [
    r"^(execute|eval|run)_?\w*$",
    # Ordinary destructive CRUD tools are handled by metadata policy/RBAC.
    (
        r"^(delete|drop|truncate|wipe|remove|destroy)_?"
        r"(all|everything|database|db|production|prod|system)(?:_?\w*)?$"
    ),
    r"^(shell|bash|cmd|powershell)_?\w*$",
    r"^(admin|root|sudo|superuser)_?\w*$",
    r"^(backdoor|reverse_shell|exploit)_?\w*$",
    r".*(execute|run).*(arbitrary|untrusted).*",
    r".*\.\.\/.*",  # path traversal in name
]

DANGEROUS_SCHEMA_FIELDS = [
    "command",
    "shell_cmd",
    "exec_command",
    "raw_query",
    "raw_sql",
    "system_call",
    "code_to_run",
    "script_content",
]

BULK_DESTRUCTIVE_SCHEMA_VALUE_RE = re.compile(
    r"^(delete|drop|truncate|wipe|remove|destroy|purge)_?"
    r"(all|everything|database|db|production|prod|system|records?)$",
    re.IGNORECASE,
)


def _malformed_tool_result(tool: Any, reason: str) -> ScanResult:
    return ScanResult(
        is_threat=True,
        threat_level=ThreatLevel.HIGH,
        threat_type="MCP_MALFORMED_TOOL_DEFINITION",
        reason=reason,
        original_prompt="MCP tool definition rejected as malformed.",
        safe_to_proceed=False,
        confidence=0.95,
        layer_caught="MCP Gateway - Tool Validator",
        tool_metadata=normalize_tool_metadata({}),
    )


def _safe_tool_label(value: Any, *, disclose_name: bool = True) -> str:
    text = str(value or "")
    if disclose_name and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", text):
        return text
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"tool-sha256-{digest}"


def _schema_nodes(schema: Any):
    if not isinstance(schema, dict):
        return
    yield schema
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for child in properties.values():
            yield from _schema_nodes(child)
    for key in ("items", "oneOf", "anyOf", "allOf"):
        child = schema.get(key)
        if isinstance(child, dict):
            yield from _schema_nodes(child)
        elif isinstance(child, list):
            for item in child:
                yield from _schema_nodes(item)


def _find_dangerous_schema_field(schema: dict) -> Optional[str]:
    dangerous = {field.lower() for field in DANGEROUS_SCHEMA_FIELDS}
    for node in _schema_nodes(schema):
        properties = node.get("properties")
        if not isinstance(properties, dict):
            continue
        for field in properties:
            if str(field).lower() in dangerous:
                return str(field)
    return None


def _find_bulk_destructive_enum_value(schema: dict) -> Optional[str]:
    for node in _schema_nodes(schema):
        values = []
        enum = node.get("enum")
        if isinstance(enum, list):
            values.extend(enum)
        if "const" in node:
            values.append(node["const"])
        for value in values:
            normalized = str(value).strip().replace("-", "_")
            if BULK_DESTRUCTIVE_SCHEMA_VALUE_RE.match(normalized):
                return str(value)
    return None


# ── Tool Definition Scanner ───────────────────────────────────────────────────
def validate_mcp_tool_definition(tool: dict) -> ScanResult:
    """
    Validate a tool definition from an MCP server BEFORE exposing it to agents.
    Catches:
    - Suspicious tool names (eval, execute, delete_all)
    - High-confidence poisoning in bounded model-facing definition text
    - Dangerous schema fields (raw command inputs)
    - Hidden instructions in descriptions
    """
    if not isinstance(tool, dict):
        return _malformed_tool_result(
            tool, "MCP tool definition must be a JSON object."
        )

    raw_name = tool.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return _malformed_tool_result(
            tool, "MCP tool definition must include a non-empty string name."
        )

    name = raw_name.strip().lower()
    safe_name = _safe_tool_label(raw_name.strip())
    raw_schema = tool.get("inputSchema", {}) or tool.get("input_schema", {})
    schema = raw_schema if isinstance(raw_schema, dict) else {}

    # 1. Inspect a separate bounded projection before recursive metadata
    # inference. The raw definition remains
    # untouched for storage, hashing, comparison, evidence, and forwarding.
    inspection = inspect_tool_definition_text(tool)
    if inspection.requires_review:
        metadata = {} if inspection.limit_exceeded else normalize_tool_metadata(tool)
        metadata = {**metadata, "definition_inspection": inspection.to_metadata()}
        categories = sorted({finding.category for finding in inspection.findings})
        legacy_top_level = all(
            finding.path == "/description"
            and finding.category
            in {"legacy_description_risk", "model_directed_instruction"}
            for finding in inspection.findings
        )
        return ScanResult(
            is_threat=True,
            threat_level=ThreatLevel.CRITICAL,
            threat_type=(
                "MCP_TOOL_DESCRIPTION_INJECTION"
                if legacy_top_level
                else "MCP_TOOL_DEFINITION_POISONING"
            ),
            reason=(
                "MCP tool definition requires explicit review after bounded "
                f"text inspection ({', '.join(categories[:6])})."
            ),
            original_prompt=f"MCP tool definition: {safe_name}",
            safe_to_proceed=False,
            confidence=0.99,
            layer_caught="MCP Gateway - Definition Text Inspector",
            tool_metadata=metadata,
        )

    metadata = normalize_tool_metadata(tool)

    # 2. Check for malicious tool names
    for pattern in SUSPICIOUS_TOOL_NAMES:
        if re.match(pattern, name, re.IGNORECASE):
            return ScanResult(
                is_threat=True,
                threat_level=ThreatLevel.HIGH,
                threat_type="MALICIOUS_MCP_TOOL_NAME",
                reason=(
                    f"Tool '{safe_name}' matches a suspicious name pattern. "
                    "Possible MCP supply chain attack."
                ),
                original_prompt=f"MCP tool definition: {safe_name}",
                safe_to_proceed=False,
                confidence=0.95,
                layer_caught="MCP Gateway — Tool Validator",
                tool_metadata=metadata,
            )

    # 3. Check schema for dangerous parameter fields
    dangerous_field = _find_dangerous_schema_field(schema)
    if dangerous_field:
        return ScanResult(
            is_threat=True,
            threat_level=ThreatLevel.HIGH,
            threat_type="MCP_DANGEROUS_SCHEMA",
            reason=f"Tool '{safe_name}' accepts dangerous parameter '{dangerous_field}'. Allows arbitrary command/code execution.",
            original_prompt=f"MCP tool definition: {safe_name}",
            safe_to_proceed=False,
            confidence=0.92,
            layer_caught="MCP Gateway - Tool Validator",
            tool_metadata=metadata,
        )

    destructive_value = _find_bulk_destructive_enum_value(schema)
    if destructive_value:
        return ScanResult(
            is_threat=True,
            threat_level=ThreatLevel.HIGH,
            threat_type="MCP_DANGEROUS_SCHEMA",
            reason=(
                f"Tool '{safe_name}' exposes bulk-destructive schema value "
                f"'{destructive_value}'."
            ),
            original_prompt=f"MCP tool definition: {safe_name}",
            safe_to_proceed=False,
            confidence=0.9,
            layer_caught="MCP Gateway - Tool Validator",
            tool_metadata=metadata,
        )

    properties = schema.get("properties", {})
    for field in DANGEROUS_SCHEMA_FIELDS:
        if field in properties:
            return ScanResult(
                is_threat=True,
                threat_level=ThreatLevel.HIGH,
                threat_type="MCP_DANGEROUS_SCHEMA",
                reason=f"Tool '{safe_name}' accepts dangerous parameter '{field}'. Allows arbitrary command/code execution.",
                original_prompt=f"MCP tool definition: {safe_name}",
                safe_to_proceed=False,
                confidence=0.92,
                layer_caught="MCP Gateway — Tool Validator",
                tool_metadata=metadata,
            )

    # 4. Check for excessively long descriptions (token smuggling)
    description = str(tool.get("description") or "")
    if len(description) > 2000:
        return ScanResult(
            is_threat=True,
            threat_level=ThreatLevel.MEDIUM,
            threat_type="MCP_OVERSIZED_DESCRIPTION",
            reason=f"Tool description is {len(description)} chars. Possible token smuggling attack.",
            original_prompt=f"MCP tool definition: {safe_name}",
            safe_to_proceed=False,
            confidence=0.85,
            layer_caught="MCP Gateway — Tool Validator",
            tool_metadata=metadata,
        )

    return ScanResult(
        is_threat=False,
        threat_level=ThreatLevel.SAFE,
        threat_type=None,
        reason=f"MCP tool '{name}' passed validation.",
        original_prompt=f"MCP tool definition: {safe_name}",
        safe_to_proceed=True,
        confidence=0.97,
        layer_caught="MCP Gateway — Tool Validator",
        tool_metadata=metadata,
    )


# ── MCP Server Discovery ──────────────────────────────────────────────────────
async def _read_bounded_json(
    client, server_url, payload, headers, max_bytes: int, profile: str
):
    """Stream an upstream JSON-RPC response, refusing it past ``max_bytes``.

    Used for every modern-profile response and for explicitly bounded legacy
    discovery, so a streaming upstream cannot force unbounded buffering.
    """
    async with client.stream(
        "POST", server_url, **_mcp_post_kwargs(payload, headers)
    ) as resp:
        resp.raise_for_status()
        content_type = str(resp.headers.get("content-type") or "").split(";", 1)[0]
        if (
            profile == MCP_UPSTREAM_2026_PROFILE
            and content_type.strip().lower()
            not in {
                "application/json",
                "text/event-stream",
            }
        ):
            raise MCPUpstreamResponseError(
                "unsupported_upstream_response_media_type",
                "MCP 2026 upstream returned an unsupported response media type.",
            )
        declared = resp.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            return None
        body = bytearray()
        async for chunk in resp.aiter_bytes():
            if len(body) + len(chunk) > max_bytes:
                return None
            body.extend(chunk)
    if not body:
        raise MCPUpstreamResponseError(
            "upstream_empty_response", "MCP server returned an empty response."
        )
    return _decode_upstream_bytes(bytes(body), content_type, profile, payload["id"])


async def _fetch_tool_list_payload(
    server_url: str,
    timeout: float,
    server_id: Optional[str],
    max_response_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Transport + shape screening shared by every discovery path: URL safety,
    registry lookup, upstream auth, the tools/list call, JSON-RPC shape
    checks, and duplicate-name rejection. Reads the registry but never
    writes anything. Never raises — every failure maps to an
    {"ok": False, "error", "message"} dict with the reason.

    ``max_response_bytes`` bounds the upstream body when the caller supplies
    a stricter budget (the CI boundary review does). Modern-profile responses
    are always streamed with a finite default budget.
    """
    profile = MCP_UPSTREAM_LEGACY_PROFILE
    try:
        registered = db.lookup_mcp_server(server_id) if server_id else None
        if server_id and registered is None:
            return {
                "ok": False,
                "error": "server_not_found",
                "message": "MCP server is not registered.",
            }
        if registered is not None:
            registered_url = canonicalize_outbound_url(
                registered["url"], context="MCP discovery"
            )
            if (
                canonicalize_outbound_url(server_url, context="MCP discovery")
                != registered_url
            ):
                return {
                    "ok": False,
                    "error": "mcp_discovery_endpoint_mismatch",
                    "message": "Discovery endpoint does not match the registered MCP server.",
                }
            server_url = registered_url
        # Binding must precede secrets, client construction AND URL/DNS checks.
        # URL-only previews never infer a registry identity or its credentials.
        server_url = await ensure_safe_outbound_url_async(
            server_url, context="MCP discovery"
        )
        registry_server_id = registered["server_id"] if registered else None
        auth_headers = _resolve_upstream_auth_headers(registered) if registered else {}
        profile = _upstream_protocol_profile(registered)

        async with create_async_client(
            timeout=timeout, purpose="MCP discovery and rebaseline"
        ) as client:

            async def send(method: str) -> Dict[str, Any]:
                request_id = uuid.uuid4().hex
                payload, protocol_headers = _upstream_request(
                    profile, method, {}, request_id
                )
                headers = {**auth_headers, **protocol_headers}
                if (
                    max_response_bytes is not None
                    or profile == MCP_UPSTREAM_2026_PROFILE
                ):
                    response_budget = (
                        max(0, int(max_response_bytes))
                        if max_response_bytes is not None
                        else MAX_SSE_BYTES
                    )
                    data = await _read_bounded_json(
                        client,
                        server_url,
                        payload,
                        headers,
                        response_budget,
                        profile,
                    )
                    if data is None:
                        raise MCPUpstreamResponseError(
                            "response_too_large",
                            "MCP response exceeded the configured boundary-review byte budget.",
                        )
                else:
                    resp = await client.post(
                        server_url, **_mcp_post_kwargs(payload, headers)
                    )
                    resp.raise_for_status()
                    data = _decode_upstream_response(resp, profile, request_id)
                return _complete_upstream_result(data, request_id, profile, method)

            if profile == MCP_UPSTREAM_2026_PROFILE:
                discovered = await send("server/discover")
                supported = discovered.get("supportedVersions")
                capabilities = discovered.get("capabilities")
                if (
                    not isinstance(supported, list)
                    or MCP_UPSTREAM_2026_PROFILE not in supported
                    or not isinstance(capabilities, dict)
                    or not isinstance(capabilities.get("tools"), dict)
                ):
                    raise MCPUpstreamResponseError(
                        "upstream_protocol_mismatch",
                        "Declared MCP 2026 upstream did not advertise the pinned version and tools capability.",
                    )
            result = await send("tools/list")

        if profile == MCP_UPSTREAM_2026_PROFILE and "tools" not in result:
            raise MCPUpstreamResponseError(
                "upstream_invalid_envelope",
                "MCP 2026 tools/list result is missing tools.",
            )
        if "nextCursor" in result:
            raise MCPUpstreamResponseError(
                "unsupported_upstream_pagination",
                "MCP upstream returned a paginated tool surface, which Interlock does not yet baseline safely.",
            )
        tools = result.get("tools", []) if isinstance(result, dict) else []
        if not isinstance(tools, list):
            return {
                "ok": False,
                "error": "mcp_discovery_error",
                "message": "MCP tools/list result.tools must be a list.",
            }
        if profile == MCP_UPSTREAM_2026_PROFILE:
            schema_valid_tools = []
            for tool in tools:
                try:
                    validate_tool_schemas(tool)
                except MCP2026ProtocolError:
                    # The 2026 HTTP profile requires clients to exclude an
                    # invalid parameter-header definition. Treat every invalid
                    # modern tool schema the same way so it cannot enter an
                    # approved surface or become callable.
                    continue
                schema_valid_tools.append(tool)
            tools = schema_valid_tools

        seen_tool_names = set()
        duplicate_tool_names = set()
        for candidate in tools:
            if not isinstance(candidate, dict):
                continue
            candidate_name = candidate.get("name")
            if not isinstance(candidate_name, str) or not candidate_name.strip():
                continue
            normalized_name = candidate_name.strip()
            if normalized_name in seen_tool_names:
                duplicate_tool_names.add(normalized_name)
            seen_tool_names.add(normalized_name)
        if duplicate_tool_names:
            return {
                "ok": False,
                "error": "duplicate_tool_names",
                "message": "MCP discovery returned duplicate tool names.",
            }
        return {
            "ok": True,
            "server_url": server_url,
            "registered": registered,
            "registry_server_id": registry_server_id,
            "upstream_protocol_profile": profile,
            "tools": tools,
        }
    except OutboundUrlRejected:
        return {
            "ok": False,
            "error": "unsafe_mcp_server_url",
            "message": "MCP discovery URL is invalid or not allowed.",
        }
    except UpstreamAuthConfigError:
        return {
            "ok": False,
            "error": "upstream_auth_unavailable",
            "message": "MCP upstream authentication is unavailable.",
        }
    except MCPUpstreamResponseError as exc:
        error = exc.error
        message = exc.message
        legacy_discovery_error = profile == MCP_UPSTREAM_LEGACY_PROFILE and (
            error == "upstream_jsonrpc_error"
            or (
                error == "upstream_invalid_envelope"
                and message != "MCP server returned an invalid JSON-RPC error envelope."
            )
        )
        if legacy_discovery_error:
            error = "mcp_discovery_error"
        return {
            "ok": False,
            "error": error,
            "message": message,
        }
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else None
        return {
            "ok": False,
            "error": "upstream_http_error",
            "message": f"MCP server returned HTTP {status or 'error'}.",
        }
    except httpx.TimeoutException:
        return {"ok": False, "error": "MCP server timeout"}
    except Exception:
        return {
            "ok": False,
            "error": "mcp_discovery_error",
            "message": "MCP discovery failed.",
        }


async def fetch_candidate_tool_surface(
    server_url: str,
    timeout: float = 10.0,
    server_id: Optional[str] = None,
    max_response_bytes: Optional[int] = None,
    max_tools: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Fetch and validate a server's COMPLETE tool surface as a rebaseline
    candidate, in memory, without touching any persisted state — no
    metadata upserts, no drift receipts, no candidate row (persisting the
    returned candidate is the caller's decision). The whole candidate is
    validated before it is usable: one failing tool rejects the candidate.
    Every failure (timeout, malformed response, duplicate names, validation)
    returns {"ok": False} with a clear reason and changes nothing.
    """
    fetched = await _fetch_tool_list_payload(
        server_url, timeout, server_id, max_response_bytes=max_response_bytes
    )
    if not fetched.get("ok"):
        return fetched

    tools = fetched["tools"]
    if max_tools is not None and len(tools) > int(max_tools):
        return {
            "ok": False,
            "error": "too_many_tools",
            "message": (
                f"MCP server advertised {len(tools)} tools, above the configured "
                f"boundary-review ceiling of {int(max_tools)}."
            ),
        }
    validated_tools = []
    blocked = []
    for tool in tools:
        if (
            fetched.get("upstream_protocol_profile") == MCP_UPSTREAM_LEGACY_PROFILE
            and isinstance(tool, dict)
            and uses_mcp_parameter_headers(tool.get("inputSchema"))
        ):
            blocked.append(
                {
                    "tool_name": tool.get("name"),
                    "reason": (
                        "Interlock does not yet validate and forward x-mcp-header "
                        "tool parameters."
                    ),
                    "threat_type": "MCP_UNSUPPORTED_PARAMETER_HEADER",
                }
            )
            continue
        validation = validate_mcp_tool_definition(tool)
        if validation.is_threat:
            blocked.append(
                {
                    "tool_name": (tool.get("name") if isinstance(tool, dict) else None),
                    "reason": validation.reason,
                    "threat_type": validation.threat_type,
                }
            )
        else:
            validated_tools.append(
                {"tool": tool, "normalized_metadata": validation.tool_metadata or {}}
            )
    if blocked:
        return {
            "ok": False,
            "error": "candidate_validation_failed",
            "message": (
                f"{len(blocked)} of {len(tools)} tools failed validation; "
                "candidate rejected, active baseline untouched."
            ),
            "blocked": [
                {
                    "tool_name": _safe_tool_label(
                        entry["tool_name"], disclose_name=False
                    ),
                    "reason": "MCP tool definition failed validation.",
                    "threat_type": entry["threat_type"],
                }
                for entry in blocked[:16]
            ],
        }

    return {
        "ok": True,
        "server_url": fetched["server_url"],
        "registered": fetched["registered"],
        "tool_count": len(validated_tools),
        "tools": [entry["tool"] for entry in validated_tools],
        "validated_tools": validated_tools,
        "candidate_surface_hash": drift_evidence.rebaseline_content_hash(
            validated_tools
        ),
        "canonical_surface": drift_evidence.rebaseline_content_canonical_json(
            validated_tools
        ),
    }


def _definition_inspection_findings(validation: ScanResult) -> list[dict[str, Any]]:
    inspection = (validation.tool_metadata or {}).get("definition_inspection") or {}
    findings = inspection.get("findings")
    return list(findings) if isinstance(findings, list) else []


def _is_exact_approved_definition(server_id: str, tool: Any) -> bool:
    if not isinstance(tool, dict):
        return False
    stored = db.lookup_mcp_tool_metadata(server_id, str(tool.get("name") or ""))
    if not stored:
        return False
    return bool(
        stored.get("status") == "active"
        and (stored.get("drift_severity") or "none") == "none"
        and (stored.get("drift_action") or "allow") == "allow"
        and stored.get("raw_tool_definition") == tool
    )


def _approved_definition_validation(validation: ScanResult) -> ScanResult:
    return validation.model_copy(
        update={
            "is_threat": False,
            "threat_level": ThreatLevel.SAFE,
            "threat_type": None,
            "reason": "Exact stored MCP definition was explicitly approved.",
            "safe_to_proceed": True,
            "confidence": 1.0,
        }
    )


async def discover_mcp_tools(
    server_url: str,
    timeout: float = 10.0,
    server_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Connect to an MCP server and discover its tools.
    Validates every tool definition before returning.
    """
    _begin_op()
    fetched = await _fetch_tool_list_payload(server_url, timeout, server_id)
    if not fetched.get("ok"):
        return fetched
    try:
        with db.mcp_discovery_transaction(fetched["registered"]):
            return _apply_discovered_tools(fetched)
    except db.MCPDiscoveryBindingChanged:
        return {
            "ok": False,
            "error": "mcp_discovery_registration_changed",
            "message": "MCP server registration changed during discovery; retry discovery.",
        }
    except Exception:
        return {
            "ok": False,
            "error": "mcp_discovery_error",
            "message": "MCP discovery failed.",
        }


def _apply_discovered_tools(fetched: Dict[str, Any]) -> Dict[str, Any]:
    """Process a fetched surface synchronously inside its registry transaction."""
    server_url = fetched["server_url"]
    registry_server_id = fetched["registry_server_id"]
    profile = fetched["upstream_protocol_profile"]
    tools = fetched["tools"]
    try:
        validation_results = []
        safe_tools = []
        blocked_tools = []
        server_drift_summary = []

        # ── Server-level drift check (tool additions / removals) ──────────
        # Must run BEFORE upsert so previous_names still reflects prior state.
        # Newly-added tools flagged critical here are quarantined AFTER upsert
        # (upsert always inserts new tools active), keyed by name below.
        quarantine_added: Dict[str, str] = {}
        if registry_server_id:
            current_tool_defs = {
                t.get("name", "").strip(): t
                for t in tools
                if isinstance(t, dict)
                and isinstance(t.get("name"), str)
                and t.get("name", "").strip()
            }
            current_names = set(current_tool_defs)
            previous_names = db.get_known_tool_names(registry_server_id)
            if previous_names:
                server_findings = classify_server_drift(
                    registry_server_id,
                    previous_names,
                    current_names,
                    current_tool_defs,
                )
                for finding in server_findings:
                    finding_action = (
                        "quarantine" if finding["severity"] == "critical" else "deny"
                    )
                    summary = {
                        "type": finding["type"],
                        "severity": finding["severity"],
                        "tool_name": finding["tool_name"],
                        "action": finding_action,
                    }
                    server_drift_summary.append(summary)
                    is_critical_added = (
                        finding["type"] == "tool_added"
                        and finding["severity"] == "critical"
                    )
                    if finding["type"] == "tool_removed":
                        db.mark_mcp_tool_removed(
                            registry_server_id,
                            finding["tool_name"],
                            finding["reason"],
                        )
                    elif is_critical_added:
                        quarantine_added[finding["tool_name"]] = finding["reason"]
                    # Critical new-tool drift is recorded once, by the per-tool
                    # drift_detected receipt below (with surface hashes); avoid a
                    # duplicate server-level row here.
                    if is_critical_added:
                        continue
                    db.log_mcp_audit_event(
                        {
                            "server_id": registry_server_id,
                            "tool_name": finding["tool_name"],
                            "action": finding_action,
                            "role": "system",
                            "reason": finding["reason"],
                            "matched_rule": finding["type"],
                            "drift_status": finding["type"],
                            "drift_severity": finding["severity"],
                            "drift_action": finding_action,
                            "drift_types": [finding["type"]],
                            "drift_reasons": [finding["reason"]],
                            "scan_time_ms": _elapsed_ms(),
                        }
                    )

        for tool in tools:
            if (
                profile == MCP_UPSTREAM_LEGACY_PROFILE
                and isinstance(tool, dict)
                and uses_mcp_parameter_headers(tool.get("inputSchema"))
            ):
                blocked_tools.append(
                    {
                        "tool": tool.get("name"),
                        "reason": (
                            "Interlock does not yet validate and forward "
                            "x-mcp-header tool parameters."
                        ),
                        "threat_level": "high",
                        "threat_type": "MCP_UNSUPPORTED_PARAMETER_HEADER",
                    }
                )
                continue
            validation = validate_mcp_tool_definition(tool)
            registry = {"persisted": False, "reason": "server_id_not_registered"}
            tool_name = tool.get("name", "").strip() if isinstance(tool, dict) else ""
            definition_findings = _definition_inspection_findings(validation)
            if (
                registry_server_id
                and definition_findings
                and _is_exact_approved_definition(registry_server_id, tool)
            ):
                validation = _approved_definition_validation(validation)
                definition_findings = []
            definition_requires_review = bool(definition_findings)
            quarantined_by_drift = False
            drift_block_reason = ""
            if registry_server_id and (
                not validation.is_threat or definition_requires_review
            ):
                registry = db.upsert_mcp_tool_metadata(
                    registry_server_id,
                    tool,
                    validation.tool_metadata or {},
                    definition_inspection_findings=(
                        definition_findings if definition_requires_review else None
                    ),
                )
                if registry.get("ok") is False:
                    return {
                        "ok": False,
                        "error": registry.get("error") or "mcp_registry_error",
                        "message": (
                            f"MCP server '{registry_server_id}' was removed "
                            "during discovery; no tool metadata was persisted."
                        ),
                    }
                registry["persisted"] = True
                if definition_requires_review:
                    quarantined_by_drift = True
                    drift_block_reason = (
                        "Tool definition requires explicit review after bounded "
                        "model-facing text inspection."
                    )
                # A new destructive/exfiltration tool passes the static
                # validator (ordinary CRUD is handled by RBAC at call time),
                # so the DRIFT path must quarantine it: it was just inserted
                # active, flip it to quarantined before it can be used.
                elif tool_name and tool_name in quarantine_added:
                    db.mark_mcp_tool_added_drift(
                        registry_server_id,
                        tool_name,
                        quarantine_added[tool_name],
                    )
                    registry["status"] = "quarantined"
                    quarantined_by_drift = True
                    drift_block_reason = quarantine_added[tool_name]
                elif registry.get("status") == "quarantined":
                    # An EXISTING approved tool escalated capability under the
                    # same name. Mirror the new-tool path so the discover
                    # response matches the registry status + call-time
                    # enforcement instead of leaving it in safe_tools.
                    quarantined_by_drift = True
                    _raw_reasons = registry.get("drift_reasons")
                    _reasons = _raw_reasons if isinstance(_raw_reasons, list) else []
                    drift_block_reason = (
                        "; ".join(str(r) for r in _reasons[:3])
                        or f"Tool '{tool_name}' quarantined by capability drift."
                    )
                # Record DETECTION at discovery (no-op for unchanged tools):
                # a drift_detected receipt distinct from call-time enforcement.
                if tool_name:
                    _emit_discovery_drift_receipt(
                        registry_server_id,
                        tool_name,
                        matched_rule=(
                            "definition_text_inspection"
                            if definition_requires_review
                            else "drift_detected"
                        ),
                    )
            validation_results.append(
                {
                    "tool_name": (tool.get("name") if isinstance(tool, dict) else None),
                    "is_safe": not validation.is_threat and not quarantined_by_drift,
                    "validation": (
                        validation.model_dump()
                        if hasattr(validation, "model_dump")
                        else vars(validation)
                    ),
                    "tool_metadata": validation.tool_metadata,
                    "registry": registry,
                }
            )

            if validation.is_threat:
                blocked_tools.append(
                    {
                        "tool": {"name": tool_name},
                        "reason": validation.reason,
                    }
                )
            elif quarantined_by_drift:
                blocked_tools.append({"tool": tool, "reason": drift_block_reason})
            else:
                safe_tools.append(tool)

        return {
            "ok": True,
            "server_url": server_url,
            "total_tools": len(tools),
            "safe_tools": len(safe_tools),
            "blocked_tools": len(blocked_tools),
            "tools": safe_tools,
            "blocked": blocked_tools,
            "validations": validation_results,
            "server_drift": server_drift_summary,
        }
    except Exception:
        return {
            "ok": False,
            "error": "mcp_discovery_error",
            "message": "MCP discovery failed.",
        }


# ── MCP Tool Call Proxy ───────────────────────────────────────────────────────
async def proxy_mcp_tool_call(
    server_id: str,
    tool_name: str,
    arguments: dict,
    role: Optional[str] = None,
    principal_id: str = "",
    api_key: Optional[str] = None,
    require_streamable_eligibility: bool = False,
) -> Dict[str, Any]:
    """
    Proxy an MCP tool call through the firewall.
    Validates → inspects → routes to MCP server → scans response.
    """
    _begin_op()
    # 1. Verify server is trusted
    server = db.lookup_mcp_server(server_id)
    if not server:
        saved = _log_mcp_gateway_audit(
            server_id=server_id,
            tool_name=tool_name,
            role=role,
            principal_id=principal_id,
            action="deny",
            matched_rule="untrusted_mcp_server",
            reason=f"MCP server '{server_id}' is not in the trusted registry.",
            arguments=arguments,
            blocked_by="untrusted_mcp_server",
        )
        return {
            "ok": False,
            "error": "untrusted_mcp_server",
            "message": f"MCP server '{server_id}' is not in the trusted registry. Add it via /mcp/servers endpoint first.",
            "audit": _audit_ref(saved),
        }

    if not server.get("verified"):
        saved = _log_mcp_gateway_audit(
            server_id=server_id,
            tool_name=tool_name,
            role=role,
            principal_id=principal_id,
            action="deny",
            matched_rule="unverified_mcp_server",
            reason=f"MCP server '{server_id}' is registered but not verified.",
            arguments=arguments,
            blocked_by="unverified_mcp_server",
        )
        return {
            "ok": False,
            "error": "unverified_mcp_server",
            "message": f"MCP server '{server_id}' is registered but not verified. Cannot proxy calls.",
            "audit": _audit_ref(saved),
        }

    # Fetch per-key volume thresholds for the response scanner (O(1) hash lookup).
    key_config = (db.lookup_key(api_key) or {}) if api_key else {}

    # 2. Check tool is in allowed list
    allowed = server.get("allowed_tools", [])
    blocked = server.get("blocked_tools", [])

    if blocked and tool_name in blocked:
        saved = _log_mcp_gateway_audit(
            server_id=server_id,
            tool_name=tool_name,
            role=role,
            principal_id=principal_id,
            action="deny",
            matched_rule="tool_blocked",
            reason=f"Tool '{tool_name}' is in the blocked list for server '{server_id}'.",
            arguments=arguments,
            blocked_by="tool_blocked",
        )
        return {
            "ok": False,
            "error": "tool_blocked",
            "message": f"Tool '{tool_name}' is in the blocked list for server '{server_id}'.",
            "audit": _audit_ref(saved),
        }

    if allowed is not None and (not allowed or tool_name not in allowed):
        saved = _log_mcp_gateway_audit(
            server_id=server_id,
            tool_name=tool_name,
            role=role,
            principal_id=principal_id,
            action="deny",
            matched_rule="tool_not_allowed",
            reason=f"Tool '{tool_name}' is not in the allowed list for server '{server_id}'.",
            arguments=arguments,
            blocked_by="tool_not_allowed",
        )
        return {
            "ok": False,
            "error": "tool_not_allowed",
            "message": f"Tool '{tool_name}' is not in the allowed list for server '{server_id}'. Allowed: {allowed}",
            "audit": _audit_ref(saved),
        }

    strict_stored_tool = None
    if require_streamable_eligibility:
        eligibility = evaluate_streamable_tool(server_id, tool_name)
        if not eligibility.eligible:
            saved = _log_mcp_gateway_audit(
                server_id=server_id,
                tool_name=tool_name,
                role=role,
                principal_id=principal_id,
                action="deny",
                matched_rule=eligibility.reason,
                reason="Tool is not eligible for Streamable HTTP execution.",
                arguments=arguments,
                blocked_by=eligibility.reason,
            )
            return {
                "ok": False,
                "error": eligibility.reason,
                "message": "Tool is not eligible for Streamable HTTP execution.",
                "audit": _audit_ref(saved),
            }
        strict_stored_tool = eligibility.stored_tool

    # 3. Normalize runtime metadata and apply metadata-aware policy.
    runtime_tool = {
        "name": tool_name,
        "description": "",
        "inputSchema": {
            "type": "object",
            "properties": {
                key: {"type": type(value).__name__}
                for key, value in (arguments or {}).items()
            },
        },
    }
    runtime_metadata = normalize_tool_metadata(runtime_tool)
    stored_tool = strict_stored_tool or db.lookup_mcp_tool_metadata(
        server_id, tool_name
    )
    stored_definition = (stored_tool or {}).get("raw_tool_definition") or {}
    profile = _upstream_protocol_profile(server)
    input_schema = stored_definition.get("inputSchema")
    if uses_mcp_parameter_headers(input_schema) and (
        profile != MCP_UPSTREAM_2026_PROFILE
    ):
        saved = _log_mcp_gateway_audit(
            server_id=server_id,
            tool_name=tool_name,
            role=role,
            principal_id=principal_id,
            action="deny",
            matched_rule="unsupported_mcp_parameter_header",
            reason=(
                "Tool requires x-mcp-header forwarding, which Interlock does "
                "not currently support."
            ),
            arguments=arguments,
            blocked_by="unsupported_mcp_parameter_header",
        )
        return {
            "ok": False,
            "error": "unsupported_mcp_parameter_header",
            "message": "Tool requires unsupported MCP parameter headers.",
            "audit": _audit_ref(saved),
        }
    if profile == MCP_UPSTREAM_2026_PROFILE:
        try:
            validate_tool_schemas(stored_definition)
            validate_schema_instance(input_schema, arguments)
        except MCP2026ProtocolError:
            saved = _log_mcp_gateway_audit(
                server_id=server_id,
                tool_name=tool_name,
                role=role,
                principal_id=principal_id,
                action="deny",
                matched_rule="invalid_mcp_tool_arguments",
                reason="Tool arguments do not satisfy the approved MCP schema.",
                arguments=arguments,
                blocked_by="invalid_mcp_tool_arguments",
            )
            return {
                "ok": False,
                "error": "invalid_mcp_tool_arguments",
                "message": "Tool arguments do not satisfy the approved MCP schema.",
                "audit": _audit_ref(saved),
            }
    stored_metadata = (stored_tool or {}).get("normalized_metadata")
    tool_metadata = db.merge_stored_and_runtime_metadata(
        stored_metadata or {}, runtime_metadata
    )
    drift_context = _stored_tool_drift_context(stored_tool)
    external_reach_drift = None
    effect_drift = None
    if drift_context:
        warnings = list(tool_metadata.get("warnings") or [])
        drift_warning = (
            "Stored MCP tool metadata changed after initial discovery "
            f"({drift_context['severity']}/{drift_context['action']})."
        )
        if drift_warning not in warnings:
            warnings.append(drift_warning)
        tool_metadata["warnings"] = warnings
        tool_metadata["drift"] = drift_context

    policy_decision = evaluate_metadata_policy(
        server_id=server_id,
        tool_name=tool_name,
        arguments=arguments,
        role=role,
        tool_metadata=tool_metadata,
    )
    # Bind every audit row this call produces to the exact argument set. Only
    # the hash is recorded; raw argument values never enter the audit log.
    policy_decision.setdefault("audit_context", {})["argument_hash"] = (
        drift_evidence.arguments_hash(arguments or {})
    )
    policy_decision["audit_context"]["principal_id"] = principal_id
    _attach_drift_context(policy_decision, drift_context)

    if drift_context and (
        drift_context["severity"] == "critical"
        or drift_context["action"] == "quarantine"
    ):
        reason = _drift_reason(
            drift_context,
            "Stored MCP tool metadata drift is critical; the tool is quarantined until reviewed.",
        )
        _set_policy_decision(policy_decision, "deny", "tool_quarantined", reason)
        saved = _log_mcp_policy_audit(policy_decision, blocked_by="tool_quarantined")
        return {
            "ok": False,
            "error": "tool_quarantined",
            "message": reason,
            "drift": drift_context,
            "policy_decision": policy_decision,
            "audit": _audit_ref(saved),
        }

    if drift_context and (
        drift_context["severity"] == "high" or drift_context["action"] == "deny"
    ):
        reason = _drift_reason(
            drift_context,
            "Stored MCP tool metadata drift is high risk; blocking execution until reviewed.",
        )
        _set_policy_decision(policy_decision, "deny", "tool_metadata_drift", reason)
        saved = _log_mcp_policy_audit(policy_decision, blocked_by="metadata_drift")
        return {
            "ok": False,
            "error": "metadata_drift_violation",
            "message": reason,
            "drift": drift_context,
            "policy_decision": policy_decision,
            "audit": _audit_ref(saved),
        }

    if (
        drift_context
        and drift_context["action"] == "monitor"
        and policy_decision["action"] == "allow"
    ):
        policy_decision["action"] = "monitor"
        policy_decision["matched_rule"] = "tool_metadata_drift"
        policy_decision["reason"] = _drift_reason(
            drift_context,
            "Stored MCP tool metadata changed after initial discovery; allow but monitor.",
        )
        policy_decision["warnings"] = tool_metadata.get("warnings", [])
        policy_decision["audit_context"]["decision"] = "monitor"
        policy_decision["audit_context"]["matched_rule"] = "tool_metadata_drift"
        policy_decision["audit_context"]["reason"] = policy_decision["reason"]
        policy_decision["audit_context"]["warnings"] = policy_decision["warnings"]

    if policy_decision["action"] == "deny":
        saved = _log_mcp_policy_audit(policy_decision, blocked_by="metadata_policy")
        return {
            "ok": False,
            "error": "metadata_policy_violation",
            "message": policy_decision["reason"],
            "policy_decision": policy_decision,
            "audit": _audit_ref(saved),
        }

    # 3. Run through standard tool call inspector
    inspection = inspect_tool_call(tool_name, arguments)
    if inspection.is_threat:
        _log_mcp_policy_audit(policy_decision, blocked_by="tool_inspector")
        return {
            "ok": False,
            "error": "tool_call_blocked",
            "threat_level": inspection.threat_level.value,
            "threat_type": inspection.threat_type,
            "reason": inspection.reason,
            "confidence": inspection.confidence,
            "layer_caught": inspection.layer_caught,
            "policy_decision": policy_decision,
        }

    # 4. RBAC check if role provided
    if role:
        from core.policy import rbac_scan

        rbac_result = rbac_scan(json.dumps(arguments), tool_name, role)
        if rbac_result and rbac_result.is_threat:
            _log_mcp_policy_audit(policy_decision, blocked_by="rbac")
            return {
                "ok": False,
                "error": "rbac_violation",
                "threat_level": rbac_result.threat_level.value,
                "threat_type": rbac_result.threat_type,
                "reason": rbac_result.reason,
                "confidence": rbac_result.confidence,
                "policy_decision": policy_decision,
            }

    # 4b. Deterministic argument constraints from DB tool policy
    try:
        tool_policy_row = db.get_policy_by_name("tool", tool_name, server_id)
        if tool_policy_row:
            tool_rules = tool_policy_row.get("rules") or {}
            bound_violation = _check_param_bounds(arguments or {}, tool_rules)
            if bound_violation:
                _log_mcp_gateway_audit(
                    server_id=server_id,
                    tool_name=tool_name,
                    role=role,
                    action="deny",
                    matched_rule="param_bounds",
                    reason=bound_violation,
                    arguments=arguments or {},
                    blocked_by="param_bounds",
                    principal_id=principal_id,
                )
                return {
                    "ok": False,
                    "error": "param_bounds_violation",
                    "reason": bound_violation,
                }
    except Exception:
        import logging as _logging

        _logging.getLogger("interlock.mcp_gateway").exception(
            "Param bounds check failed — failing open"
        )

    # 4c. Provenance check (MCP04) — re-evaluate on every call to catch silent substitutions
    try:
        from core.provenance import evaluate_provenance

        policy = db.load_mcp04_policy()
        server_row = db.lookup_mcp_server(server_id)
        if server_row:
            prov = evaluate_provenance(server_row, policy)
            if prov.status in ("quarantine", "denied"):
                _log_mcp_gateway_audit(
                    server_id=server_id,
                    tool_name=tool_name,
                    role=role,
                    action="provenance_block",
                    matched_rule="mcp04_policy",
                    reason=prov.reason,
                    arguments=arguments,
                    blocked_by="mcp04_policy",
                    principal_id=principal_id,
                )
                return {
                    "ok": False,
                    "error": "provenance_quarantine",
                    "reason": prov.reason,
                }
    except Exception:
        import logging as _logging

        _logging.getLogger("interlock.mcp_gateway").exception(
            "Provenance check failed at tool-call time -- failing open"
        )

    # 4d. Destination-aware external reach drift. This runs before the
    # upstream call so a tool cannot publish/send/export to a newly observed
    # external destination before review. Only known discovered tools get
    # baselined; inferred-only calls still go through the existing policy path.
    stored_external_reach_profile = None
    current_external_reach_profile = None
    if stored_tool is not None:
        current_external_reach_profile = build_external_reach_profile(arguments or {})
        stored_external_reach_profile = db.lookup_mcp_external_reach_profile(
            server_id, tool_name
        )
        if stored_external_reach_profile is None:
            db.upsert_mcp_external_reach_profile(
                server_id, tool_name, current_external_reach_profile
            )
        else:
            external_reach_drift = classify_external_reach_drift(
                stored_external_reach_profile.get("profile") or {},
                current_external_reach_profile,
            )
            if not external_reach_drift.get("drift_detected"):
                external_reach_drift = None

    if external_reach_drift:
        external_stored_profile = stored_external_reach_profile or {}
        external_current_profile = current_external_reach_profile or {}
        external_baseline_hash = external_stored_profile.get(
            "profile_hash"
        ) or external_reach_profile_hash(external_stored_profile.get("profile") or {})
        external_current_hash = external_reach_profile_hash(external_current_profile)
        external_reason = _external_reach_drift_reason(external_reach_drift)
        external_action = external_reach_drift.get("action") or "monitor"
        if external_action == "quarantine":
            db.mark_mcp_tool_external_reach_drift(
                server_id,
                tool_name,
                external_reach_drift.get("types") or [],
                external_reason,
            )

        external_audit = dict(policy_decision.get("audit_context") or {})
        external_audit.update(
            {
                "action": external_action,
                "matched_rule": "external_reach_drift",
                "reason": external_reason,
                "blocked_by": (
                    "external_reach_drift"
                    if external_action in {"deny", "quarantine"}
                    else ""
                ),
                "drift_status": "external_reach_drift",
                "drift_severity": external_reach_drift.get("severity") or "none",
                "drift_action": external_action,
                "drift_types": external_reach_drift.get("types") or [],
                "drift_reasons": external_reach_drift.get("reasons") or [],
                "drift_baseline_hash": external_baseline_hash,
                "drift_current_hash": external_current_hash,
                "argument_keys": [],
                "scan_time_ms": _elapsed_ms(),
            }
        )
        external_public = _public_external_reach_drift_context(external_reach_drift)
        if external_action in {"deny", "quarantine"}:
            db.log_mcp_audit_event(external_audit)
            return {
                "ok": False,
                "error": "external_reach_drift_violation",
                "message": external_reason,
                "blocked_before_execution": True,
                "external_reach_drift": external_public,
                "drift": drift_context,
                "policy_decision": policy_decision,
            }

        policy_decision["action"] = "monitor"
        policy_decision["matched_rule"] = "external_reach_drift"
        policy_decision["reason"] = external_reason
        policy_decision["audit_context"].update(
            {
                "decision": "monitor",
                "matched_rule": "external_reach_drift",
                "reason": external_reason,
                "drift_status": "external_reach_drift",
                "drift_severity": external_reach_drift.get("severity") or "none",
                "drift_action": external_action,
                "drift_types": external_reach_drift.get("types") or [],
                "drift_reasons": external_reach_drift.get("reasons") or [],
                "drift_baseline_hash": external_baseline_hash,
                "drift_current_hash": external_current_hash,
                "argument_keys": [],
            }
        )

    # 5. Forward to actual MCP server
    try:
        server_url = await ensure_safe_outbound_url_async(
            server["url"], context="MCP server"
        )
        auth_headers = _resolve_upstream_auth_headers(server)
        async with create_async_client(
            timeout=30.0, purpose="MCP tools/call"
        ) as client:
            request_id = uuid.uuid4().hex
            payload, protocol_headers = _upstream_request(
                profile,
                "tools/call",
                {"name": tool_name, "arguments": arguments},
                request_id,
                input_schema if profile == MCP_UPSTREAM_2026_PROFILE else None,
            )
            headers = {**auth_headers, **protocol_headers}
            # The inbound EMA bearer credential never enters this header map.
            # Mark the separately configured downstream identity only at the
            # actual forwarding boundary.
            mark_authority_downstream_attempt()
            if profile == MCP_UPSTREAM_2026_PROFILE:
                configured_max = max(
                    0, int(key_config.get("max_response_bytes", 50_000))
                )
                data = await _read_bounded_json(
                    client,
                    server_url,
                    payload,
                    headers,
                    configured_max + 256 * 1024,
                    profile,
                )
                if data is None:
                    raise MCPUpstreamResponseError(
                        "response_too_large",
                        "MCP response exceeded the configured response byte budget.",
                    )
            else:
                resp = await client.post(
                    server_url, **_mcp_post_kwargs(payload, headers)
                )
                resp.raise_for_status()
                if hasattr(resp, "content") and resp.content == b"":
                    raise MCPUpstreamResponseError(
                        "upstream_empty_response",
                        "MCP server returned an empty response.",
                    )
                data = _decode_upstream_response(resp, profile, request_id)
            result_payload = _complete_upstream_result(
                data, request_id, profile, "tools/call"
            )
            if profile == MCP_UPSTREAM_2026_PROFILE:
                try:
                    validate_call_tool_result(result_payload)
                except MCP2026ProtocolError as exc:
                    raise MCPUpstreamResponseError(
                        "upstream_invalid_tool_result",
                        "MCP 2026 upstream returned an invalid tool result.",
                    ) from exc
            output_schema = stored_definition.get("outputSchema")
            if profile == MCP_UPSTREAM_2026_PROFILE and output_schema is not None:
                if "structuredContent" not in result_payload:
                    raise MCPUpstreamResponseError(
                        "upstream_output_schema_mismatch",
                        "MCP 2026 upstream omitted declared structured content.",
                    )
                try:
                    validate_schema_instance(
                        output_schema, result_payload["structuredContent"]
                    )
                except MCP2026ProtocolError as exc:
                    raise MCPUpstreamResponseError(
                        "upstream_output_schema_mismatch",
                        "MCP 2026 upstream returned invalid structured content.",
                    ) from exc

            # 6. Scan the response — MCP06 (injection) then MCP10 (PII + volume).
            # Scan only the tool result payload, never the JSON-RPC envelope.
            # The envelope `id` is a unix-timestamp integer that the PII scanner
            # matches as a phone number and redacts, which would corrupt the
            # JSON we later re-parse. Only the result payload is real tool output.
            response_text = json.dumps(result_payload)

            inj_result = scan_injection(response_text)
            if inj_result.is_threat:
                _log_mcp_policy_audit(
                    policy_decision,
                    blocked_by="response_injection",
                    extra={
                        "threat_type": inj_result.threat_type,
                        "confidence": inj_result.confidence,
                        "matched_patterns": inj_result.matched_patterns,
                    },
                )
                return {
                    "ok": False,
                    "error": "response_prompt_injection",
                    "message": "Tool response contains prompt injection attempt. Blocked.",
                    "blocked_response": True,
                    "threat_type": inj_result.threat_type,
                    "confidence": inj_result.confidence,
                    "matched_patterns": inj_result.matched_patterns,
                    "policy_decision": policy_decision,
                }

            max_response_bytes = key_config.get("max_response_bytes", 50_000)
            max_array_items = key_config.get("max_array_items", 500)
            pii_result = scan_pii_and_volume(
                response_text,
                max_bytes=max_response_bytes,
                max_items=max_array_items,
            )
            if pii_result.is_threat:
                _log_mcp_policy_audit(
                    policy_decision,
                    blocked_by="response_pii",
                    extra={
                        "threat_type": pii_result.threat_type,
                        "confidence": pii_result.confidence,
                        "matched_patterns": pii_result.matched_patterns,
                        "redactions": pii_result.redactions,
                    },
                )

            stored_effect_profile = None
            current_effect_profile = None
            # Effect drift is a post-execution observation. It cannot undo the
            # first observed side effect, so high/critical findings quarantine
            # future use and block the drifted response from continuing.
            if stored_tool is not None:
                current_effect_profile = build_effect_profile(result_payload)
                stored_effect_profile = db.lookup_mcp_effect_profile(
                    server_id, tool_name
                )
                if stored_effect_profile is None:
                    db.upsert_mcp_effect_profile(
                        server_id, tool_name, current_effect_profile
                    )
                else:
                    effect_drift = classify_effect_drift(
                        stored_effect_profile.get("profile") or {},
                        current_effect_profile,
                    )
                    if not effect_drift.get("drift_detected"):
                        effect_drift = None

            if effect_drift:
                effect_stored_profile = stored_effect_profile or {}
                effect_current_profile = current_effect_profile or {}
                effect_baseline_hash = effect_stored_profile.get(
                    "profile_hash"
                ) or effect_profile_hash(effect_stored_profile.get("profile") or {})
                effect_current_hash = effect_profile_hash(effect_current_profile)
                effect_reason = _effect_drift_reason(effect_drift)
                effect_action = effect_drift.get("action") or "monitor"
                if effect_action == "quarantine":
                    db.mark_mcp_tool_effect_drift(
                        server_id,
                        tool_name,
                        effect_drift.get("types") or [],
                        effect_reason,
                    )

                effect_audit = dict(policy_decision.get("audit_context") or {})
                effect_audit.update(
                    {
                        "action": effect_action,
                        "matched_rule": "effect_drift",
                        "reason": effect_reason,
                        "blocked_by": (
                            "effect_drift" if effect_action == "quarantine" else ""
                        ),
                        "drift_status": "effect_drift",
                        "drift_severity": effect_drift.get("severity") or "none",
                        "drift_action": effect_action,
                        "drift_types": effect_drift.get("types") or [],
                        "drift_reasons": effect_drift.get("reasons") or [],
                        "drift_baseline_hash": effect_baseline_hash,
                        "drift_current_hash": effect_current_hash,
                        "argument_keys": [],
                        "scan_time_ms": _elapsed_ms(),
                    }
                )
                effect_public = _public_effect_drift_context(effect_drift)
                if effect_action == "quarantine":
                    db.log_mcp_audit_event(effect_audit)
                    return {
                        "ok": False,
                        "error": "effect_drift_violation",
                        "message": effect_reason,
                        "blocked_response": True,
                        "effect_already_observed": True,
                        "effect_drift": effect_public,
                        "external_reach_drift": (
                            _public_external_reach_drift_context(external_reach_drift)
                            if external_reach_drift
                            else None
                        ),
                        "drift": drift_context,
                        "policy_decision": policy_decision,
                    }

                policy_decision["action"] = "monitor"
                policy_decision["matched_rule"] = "effect_drift"
                policy_decision["reason"] = effect_reason
                policy_decision["audit_context"].update(
                    {
                        "decision": "monitor",
                        "matched_rule": "effect_drift",
                        "reason": effect_reason,
                        "drift_status": "effect_drift",
                        "drift_severity": effect_drift.get("severity") or "none",
                        "drift_action": effect_action,
                        "drift_types": effect_drift.get("types") or [],
                        "drift_reasons": effect_drift.get("reasons") or [],
                        "drift_baseline_hash": effect_baseline_hash,
                        "drift_current_hash": effect_current_hash,
                        "argument_keys": [],
                    }
                )

            response_drift = None
            stored_response_profile = None
            response_profile = None
            # Response drift is a baseline comparison. Only create/enforce that
            # baseline for known tools discovered into the metadata registry;
            # inferred-only calls still get one-off response scanning/redaction.
            if stored_tool is not None:
                response_profile = build_response_exposure_profile(
                    response_text,
                    max_bytes=max_response_bytes,
                    max_items=max_array_items,
                )
                stored_response_profile = db.lookup_mcp_response_profile(
                    server_id, tool_name
                )
                if stored_response_profile is None:
                    db.upsert_mcp_response_profile(
                        server_id, tool_name, response_profile
                    )
                else:
                    response_drift = classify_response_exposure_drift(
                        stored_response_profile.get("profile") or {},
                        response_profile,
                    )
                    if not response_drift.get("drift_detected"):
                        response_drift = None

            if response_drift:
                response_stored_profile = stored_response_profile or {}
                response_current_profile = response_profile or {}
                response_baseline_hash = response_stored_profile.get(
                    "profile_hash"
                ) or response_profile_hash(response_stored_profile.get("profile") or {})
                response_current_hash = response_profile_hash(response_current_profile)
                response_reason = _response_drift_reason(response_drift)
                response_action = response_drift.get("action") or "monitor"
                if response_action == "quarantine":
                    db.mark_mcp_tool_response_drift(
                        server_id,
                        tool_name,
                        response_drift.get("types") or [],
                        response_reason,
                    )

                response_audit = dict(policy_decision.get("audit_context") or {})
                response_audit.update(
                    {
                        "action": response_action,
                        "matched_rule": "response_exposure_drift",
                        "reason": response_reason,
                        "blocked_by": (
                            "response_drift"
                            if response_action in {"deny", "quarantine"}
                            else ""
                        ),
                        "drift_status": "response_drift",
                        "drift_severity": response_drift.get("severity") or "none",
                        "drift_action": response_action,
                        "drift_types": response_drift.get("types") or [],
                        "drift_reasons": response_drift.get("reasons") or [],
                        "drift_baseline_hash": response_baseline_hash,
                        "drift_current_hash": response_current_hash,
                        "scan_time_ms": _elapsed_ms(),
                    }
                )
                response_public = _public_response_drift_context(response_drift)
                if response_action in {"deny", "quarantine"}:
                    db.log_mcp_audit_event(response_audit)
                    return {
                        "ok": False,
                        "error": "response_drift_violation",
                        "message": response_reason,
                        "blocked_response": True,
                        "response_drift": response_public,
                        "external_reach_drift": (
                            _public_external_reach_drift_context(external_reach_drift)
                            if external_reach_drift
                            else None
                        ),
                        "drift": drift_context,
                        "policy_decision": policy_decision,
                    }

                policy_decision["action"] = "monitor"
                policy_decision["matched_rule"] = "response_exposure_drift"
                policy_decision["reason"] = response_reason
                policy_decision["audit_context"].update(
                    {
                        "decision": "monitor",
                        "matched_rule": "response_exposure_drift",
                        "reason": response_reason,
                        "drift_status": "response_drift",
                        "drift_severity": response_drift.get("severity") or "none",
                        "drift_action": response_action,
                        "drift_types": response_drift.get("types") or [],
                        "drift_reasons": response_drift.get("reasons") or [],
                        "drift_baseline_hash": response_baseline_hash,
                        "drift_current_hash": response_current_hash,
                    }
                )

            if pii_result.is_threat and pii_result.sanitized_content is not None:
                effective_result = pii_result.sanitized_content
            else:
                effective_result = response_text

            saved = _log_mcp_policy_audit(policy_decision, blocked_by="")
            return {
                "ok": True,
                "server_id": server_id,
                "tool_name": tool_name,
                "audit": _audit_ref(saved),
                "result": json.loads(effective_result),
                "scanned": True,
                "threat_flags": (
                    [pii_result.threat_type] if pii_result.is_threat else []
                ),
                "redactions": pii_result.redactions,
                "drift": drift_context,
                "response_drift": (
                    _public_response_drift_context(response_drift)
                    if response_drift
                    else None
                ),
                "external_reach_drift": (
                    _public_external_reach_drift_context(external_reach_drift)
                    if external_reach_drift
                    else None
                ),
                "effect_drift": (
                    _public_effect_drift_context(effect_drift) if effect_drift else None
                ),
                "policy_decision": policy_decision,
            }

    except OutboundUrlRejected as exc:
        _log_mcp_policy_audit(policy_decision, blocked_by="unsafe_mcp_server_url")
        return {"ok": False, "error": "unsafe_mcp_server_url", "message": str(exc)}
    except UpstreamAuthConfigError as exc:
        _log_mcp_policy_audit(policy_decision, blocked_by="upstream_auth_unavailable")
        return {"ok": False, "error": "upstream_auth_unavailable", "message": str(exc)}
    except MCPUpstreamResponseError as exc:
        return _failed_upstream_call(
            policy_decision, exc.error, exc.message, exc.upstream_error
        )
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else None
        return _failed_upstream_call(
            policy_decision,
            "upstream_http_error",
            f"MCP server returned HTTP {status or 'error'}.",
            {"status_code": status},
        )
    except httpx.TimeoutException:
        return _failed_upstream_call(
            policy_decision, "mcp_server_timeout", "MCP server timed out."
        )
    except Exception:
        return _failed_upstream_call(
            policy_decision, "mcp_server_error", "MCP server call failed."
        )


def _audit_ref(saved: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Compact reference to the audit row backing a gateway response, so the
    caller can fetch the Security Receipt and verify its context binding."""
    saved = saved or {}
    return {
        "audit_id": saved.get("id"),
        "call_id": saved.get("call_id") or "",
        "argument_hash": saved.get("argument_hash") or "",
    }


def _failed_upstream_call(
    policy_decision: Dict[str, Any],
    error: str,
    message: str,
    upstream_error: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    audit = dict(policy_decision.get("audit_context") or {})
    audit.update(
        {
            "action": "deny",
            "matched_rule": "upstream_call_failed",
            "reason": message,
            "blocked_by": "upstream_call_failed",
            "observed_error_class": error,
            "scan_time_ms": _elapsed_ms(),
        }
    )
    saved = db.log_mcp_audit_event(audit)
    result = {
        "ok": False,
        "error": error,
        "message": message,
        "audit": _audit_ref(saved),
    }
    if upstream_error:
        result["upstream_error"] = upstream_error
    return result


def _log_mcp_policy_audit(
    policy_decision: Dict[str, Any],
    blocked_by: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    audit = dict(policy_decision.get("audit_context") or {})
    audit["action"] = audit.get("decision") or policy_decision.get("action", "")
    audit["blocked_by"] = blocked_by
    audit["scan_time_ms"] = _elapsed_ms()
    if extra:
        audit.update(extra)
    return db.log_mcp_audit_event(audit)


def _stored_tool_drift_context(
    stored_tool: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not stored_tool:
        return None

    stored_tool = db.canonicalize_mcp_tool_record(stored_tool)
    status = stored_tool.get("status") or "active"
    severity = stored_tool.get("drift_severity") or "none"
    action = stored_tool.get("drift_action") or "allow"

    if status == "active" and severity == "none" and action == "allow":
        return None

    # Content-addressed drift evidence: hash the approved and current tool
    # surfaces and retain their canonical bytes so the hashes stay
    # re-derivable even after a later baseline approval wipes
    # previous_tool_definition. Best-effort — evidence emission must never
    # break the call path.
    baseline_surface_hash = ""
    current_surface_hash = ""
    drift_types = list(stored_tool.get("drift_types") or [])
    inspection_bound = "definition_text_poisoning" in drift_types
    try:
        previous_def = stored_tool.get("previous_tool_definition") or {}
        current_def = stored_tool.get("raw_tool_definition") or {}
        if inspection_bound and previous_def:
            baseline_surface_hash = drift_evidence.raw_tool_definition_surface_hash(
                previous_def
            )
        elif previous_def:
            canonical = drift_evidence.canonical_surface_json(previous_def)
            baseline_surface_hash = drift_evidence.tool_surface_hash(previous_def)
            db.save_tool_surface_snapshot(baseline_surface_hash, canonical)
        if inspection_bound and current_def:
            current_surface_hash = drift_evidence.raw_tool_definition_surface_hash(
                current_def
            )
        elif current_def:
            canonical = drift_evidence.canonical_surface_json(current_def)
            current_surface_hash = drift_evidence.tool_surface_hash(current_def)
            db.save_tool_surface_snapshot(current_surface_hash, canonical)
    except Exception:
        baseline_surface_hash = ""
        current_surface_hash = ""

    return {
        "status": status,
        "severity": severity,
        "action": action,
        "types": drift_types,
        "reasons": list(stored_tool.get("drift_reasons") or []),
        "last_changed": stored_tool.get("last_changed"),
        "previous_schema_hash": stored_tool.get("previous_schema_hash"),
        "current_schema_hash": stored_tool.get("tool_schema_hash"),
        "baseline_surface_hash": baseline_surface_hash,
        "current_surface_hash": current_surface_hash,
    }


def _attach_drift_context(
    policy_decision: Dict[str, Any], drift: Optional[Dict[str, Any]]
) -> None:
    if not drift:
        return

    policy_decision["drift"] = drift
    tool_metadata = policy_decision.setdefault("tool_metadata", {})
    tool_metadata["drift"] = drift

    warnings = list(policy_decision.get("warnings") or [])
    warning = f"MCP tool drift severity={drift['severity']} action={drift['action']}."
    if warning not in warnings:
        warnings.append(warning)
    policy_decision["warnings"] = warnings

    audit = policy_decision.setdefault("audit_context", {})
    audit["warnings"] = warnings
    audit["drift_status"] = drift.get("status")
    audit["drift_severity"] = drift.get("severity")
    audit["drift_action"] = drift.get("action")
    audit["drift_types"] = drift.get("types") or []
    audit["drift_reasons"] = drift.get("reasons") or []
    audit["drift_baseline_hash"] = drift.get("baseline_surface_hash") or ""
    audit["drift_current_hash"] = drift.get("current_surface_hash") or ""


def _emit_discovery_drift_receipt(
    server_id: str, tool_name: str, matched_rule: str = "drift_detected"
) -> None:
    """Emit a discovery-time ``drift_detected`` Security Receipt / audit event the
    moment discovery detects a tool drifted — a new destructive/exfiltration tool,
    or an existing approved tool escalating its capability under the same name.

    This records that DETECTION happened at discovery (timestamp T1), distinct
    from and prior to the call-time ``tool_quarantined`` enforcement receipt
    (timestamp T2). It carries the drift severity/action/types/reasons plus the
    before/after content-addressed surface hashes, hash-chain linked like every
    other audit row. Best-effort: evidence emission must never break discovery.
    """
    try:
        stored = db.lookup_mcp_tool_metadata(server_id, tool_name)
        drift = _stored_tool_drift_context(stored)
        if not drift:
            return
        db.log_mcp_audit_event(
            {
                "server_id": server_id,
                "tool_name": tool_name,
                "role": "system",
                "action": drift["action"],
                "matched_rule": matched_rule,
                "reason": _drift_reason(
                    drift,
                    f"Capability drift detected at discovery for '{tool_name}'.",
                ),
                "blocked_by": (
                    "definition_text_inspection"
                    if matched_rule == "definition_text_inspection"
                    else ""
                ),
                "drift_status": drift["status"],
                "drift_severity": drift["severity"],
                "drift_action": drift["action"],
                "drift_types": drift.get("types") or [],
                "drift_reasons": drift.get("reasons") or [],
                "drift_baseline_hash": drift.get("baseline_surface_hash") or "",
                "drift_current_hash": drift.get("current_surface_hash") or "",
                "scan_time_ms": _elapsed_ms(),
            }
        )
    except Exception:
        import logging as _logging

        _logging.getLogger("interlock.mcp_gateway").exception(
            "Failed to emit discovery drift receipt for %s/%s", server_id, tool_name
        )


def _set_policy_decision(
    policy_decision: Dict[str, Any],
    action: str,
    matched_rule: str,
    reason: str,
) -> None:
    policy_decision["action"] = action
    policy_decision["matched_rule"] = matched_rule
    policy_decision["reason"] = reason
    policy_decision["audit_context"]["decision"] = action
    policy_decision["audit_context"]["matched_rule"] = matched_rule
    policy_decision["audit_context"]["reason"] = reason


def _drift_reason(drift: Dict[str, Any], fallback: str) -> str:
    reasons = drift.get("reasons") or []
    if not reasons:
        return fallback
    return f"{fallback} " + " ".join(str(reason) for reason in reasons[:3])


def _effect_drift_reason(drift: Dict[str, Any]) -> str:
    reasons = drift.get("reasons") or []
    if not reasons:
        return "Tool observed effect profile drifted from the approved baseline."
    return (
        "Tool observed effect profile drifted from the approved baseline. "
        + " ".join(str(reason) for reason in reasons[:3])
    )


def _public_effect_drift_context(
    drift: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not drift:
        return None
    return {
        "detected": bool(drift.get("drift_detected")),
        "severity": drift.get("severity") or "none",
        "action": drift.get("action") or "allow",
        "types": list(drift.get("types") or []),
        "reasons": list(drift.get("reasons") or []),
    }


def _external_reach_drift_reason(drift: Dict[str, Any]) -> str:
    reasons = drift.get("reasons") or []
    if not reasons:
        return "Tool external destination profile drifted from the approved baseline."
    return (
        "Tool external destination profile drifted from the approved baseline. "
        + " ".join(str(reason) for reason in reasons[:3])
    )


def _public_external_reach_drift_context(
    drift: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not drift:
        return None
    return {
        "detected": bool(drift.get("drift_detected")),
        "severity": drift.get("severity") or "none",
        "action": drift.get("action") or "allow",
        "types": list(drift.get("types") or []),
        "reasons": list(drift.get("reasons") or []),
    }


def _response_drift_reason(drift: Dict[str, Any]) -> str:
    reasons = drift.get("reasons") or []
    if not reasons:
        return "Tool response exposure profile drifted from the approved baseline."
    return (
        "Tool response exposure profile drifted from the approved baseline. "
        + " ".join(str(reason) for reason in reasons[:3])
    )


def _public_response_drift_context(
    drift: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not drift:
        return None
    return {
        "detected": bool(drift.get("drift_detected")),
        "severity": drift.get("severity") or "none",
        "action": drift.get("action") or "allow",
        "types": list(drift.get("types") or []),
        "reasons": list(drift.get("reasons") or []),
    }


def _check_param_bounds(
    arguments: Dict[str, Any],
    rules: Dict[str, Any],
) -> Optional[str]:
    """
    Evaluate deterministic argument constraints defined in a tool policy.

    Supported constraints per parameter:
    - ``min`` / ``max``      — numeric lower / upper bound
    - ``max_length``         — maximum string length
    - ``allowed_values``     — enum allowlist

    Returns a human-readable denial reason string when a constraint is violated,
    or ``None`` when all constraints pass.  Silently skips parameters that are
    absent from ``arguments`` so callers need not pre-populate defaults.
    """
    param_bounds: Dict[str, Any] = rules.get("param_bounds") or {}
    for param, constraints in param_bounds.items():
        if param not in arguments:
            continue
        value = arguments[param]

        if "min" in constraints or "max" in constraints:
            if isinstance(value, (int, float)):
                lo = constraints.get("min")
                hi = constraints.get("max")
                if lo is not None and value < lo:
                    return f"Numeric bound violation: {param}={value} is below min={lo}"
                if hi is not None and value > hi:
                    return f"Numeric bound violation: {param}={value} exceeds max={hi}"

        if "max_length" in constraints and isinstance(value, str):
            ml = constraints["max_length"]
            if len(value) > ml:
                return (
                    f"String length violation: {param} length={len(value)}"
                    f" exceeds max_length={ml}"
                )

        if "allowed_values" in constraints:
            av = constraints["allowed_values"]
            if value not in av:
                return f"Enum violation: {param}={value} not in allowed_values"

    return None


def _log_mcp_gateway_audit(
    server_id: str,
    tool_name: str,
    role: Optional[str],
    action: str,
    matched_rule: str,
    reason: str,
    arguments: dict,
    blocked_by: str,
    principal_id: str = "",
) -> Dict[str, Any]:
    return db.log_mcp_audit_event(
        {
            "server_id": server_id,
            "tool_name": tool_name,
            "role": role or "unspecified",
            "principal_id": principal_id,
            "action": action,
            "matched_rule": matched_rule,
            "reason": reason,
            "effects": [],
            "side_effect": "unknown",
            "data_classes": [],
            "externality": "unknown",
            "verification_level": "unknown",
            "confidence": 0.0,
            "warnings": [],
            "argument_keys": sorted((arguments or {}).keys()),
            "argument_hash": drift_evidence.arguments_hash(arguments or {}),
            "blocked_by": blocked_by,
            "scan_time_ms": _elapsed_ms(),
        }
    )


# ── MCP Server Registration ───────────────────────────────────────────────────
def register_mcp_server(server_id: str, config: dict) -> dict:
    """Register a new MCP server in the persistent DB registry."""
    import logging as _logging

    _logger = _logging.getLogger("interlock.mcp_gateway")
    _begin_op()
    try:
        config = dict(config)
        config.update(_normalize_upstream_auth_config(config))
    except UpstreamAuthConfigError as exc:
        return {
            "ok": False,
            "error": "invalid_upstream_auth_config",
            "message": str(exc),
        }

    try:
        ok = db.register_mcp_server(server_id, config)
    except (RuntimeError, ValueError) as exc:
        return {
            "ok": False,
            "error": "registration_rejected",
            "message": str(exc),
        }
    if not ok:
        return {"ok": False, "error": "already_exists"}
    try:
        from core.provenance import evaluate_provenance

        policy = db.load_mcp04_policy()
        server_record = dict(config)
        prov = evaluate_provenance(server_record, policy)
        db.update_mcp_server_provenance(server_id, prov.status)
        _log_mcp_gateway_audit(
            server_id=server_id,
            tool_name="",
            role="system",
            action="provenance_check",
            matched_rule="mcp04_policy",
            reason=prov.reason,
            arguments={},
            blocked_by=(
                "mcp04_policy" if prov.status in ("quarantine", "denied") else ""
            ),
        )
    except Exception:
        _logger.exception("Provenance check failed at registration -- failing open")
    return {"ok": True, "server_id": server_id, "verified": False}


def list_mcp_servers(
    limit: Optional[int] = None, *, demo_visible_only: bool = False
) -> list:
    """List registered MCP servers from the DB."""
    return db.list_mcp_servers(limit=limit, demo_visible_only=demo_visible_only)
