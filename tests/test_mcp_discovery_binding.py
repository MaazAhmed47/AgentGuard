"""Hermetic regressions for registered discovery endpoint/credential binding."""

import asyncio
import ast
import inspect
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import httpx
import httpcore
import pytest

from core import db, mcp_gateway as gateway
from core import outbound_http
from core.url_security import canonicalize_outbound_url

SERVER_ID = "_discovery_binding"
URL = "https://example.test/mcp"
TOKEN_ENV = "INTERLOCK_TEST_DISCOVERY_TOKEN"
TOKEN = "synthetic-discovery-credential"
TOOL = {
    "name": "read_document",
    "description": "Read a document.",
    "inputSchema": {"type": "object", "properties": {}},
}
PROFILES = ["legacy", "2026-07-28"]
CONFLICTS = [
    "http://example.test/mcp",
    "https://other.test/mcp",
    "https://example.test:444/mcp",
    "https://example.test/other",
    "https://example.test/mcp?credential=query-sentinel",
    "https://example.test/mcp#fragment-sentinel",
]


@pytest.fixture
def lab(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("INTERLOCK_ENV", "development")
    monkeypatch.setenv("INTERLOCK_EGRESS_PROFILE", "phase1")
    monkeypatch.delenv("INTERLOCK_OUTBOUND_HTTP_PROXY", raising=False)
    monkeypatch.setenv("MCP_REGISTRY_ALLOWED_HOSTS", "example.test,other.test")
    monkeypatch.setenv("MCP_UPSTREAM_AUTH_ALLOWED_ENV_VARS", TOKEN_ENV)
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(db, "USE_POSTGRES", False)
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "binding.db"))
    monkeypatch.setattr("core.url_security.protect_outbound_urls", lambda: False)
    db.init_db()
    requests = []
    response_hook = [None]

    async def transport(request):
        requests.append(request)
        if response_hook[0]:
            return await response_hook[0](request)
        payload = json.loads(request.content)
        result = (
            {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}
            if payload["method"] == "server/discover"
            else {"tools": [TOOL]}
        )
        result.update({"resultType": "complete", "ttlMs": 0, "cacheScope": "private"})
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result}
        )

    def client(**kwargs):
        return outbound_http.create_async_client(
            **kwargs, transport=httpx.MockTransport(transport)
        )

    client_spy = Mock(side_effect=client)
    auth_spy = Mock(wraps=gateway._resolve_upstream_auth_headers)
    safety_calls = []
    original_safety = gateway.ensure_safe_outbound_url_async

    async def safety(url, **kwargs):
        safety_calls.append(url)
        return await original_safety(url, **kwargs)

    monkeypatch.setattr(gateway, "create_async_client", client_spy)
    monkeypatch.setattr(gateway, "_resolve_upstream_auth_headers", auth_spy)
    monkeypatch.setattr(gateway, "ensure_safe_outbound_url_async", safety)
    dns = Mock(side_effect=AssertionError("Real DNS is forbidden"))
    connect = Mock(side_effect=AssertionError("Real network is forbidden"))
    monkeypatch.setattr(socket, "getaddrinfo", dns)
    monkeypatch.setattr(httpcore.AsyncConnectionPool, "handle_async_request", connect)
    # Route calls below exercise the production handlers and shared helpers;
    # gateway authentication/authorization itself is covered by the scope suites.
    import proxy

    monkeypatch.setattr(
        proxy,
        "require_scope",
        lambda *_a: ({"key_hash": "test", "role": "admin"}, None),
    )

    def register(profile="legacy", auth="bearer", url=URL):
        assert db.register_mcp_server(
            SERVER_ID,
            {
                "url": url,
                "auth_type": auth,
                "auth_header": "Authorization" if auth == "bearer" else "X-Partner-Key",
                "auth_token_env": TOKEN_ENV,
                "upstream_protocol_profile": profile,
            },
        )

    return {
        "register": register,
        "requests": requests,
        "client": client_spy,
        "auth": auth_spy,
        "safety": safety_calls,
        "dns": dns,
        "connect": connect,
        "hook": response_hook,
    }


def _state():
    with db.get_conn() as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            if row[0] not in {"mcp_servers", "sqlite_sequence"}
        ]
        return {
            name: [tuple(row) for row in conn.execute(f'SELECT * FROM "{name}"')]
            for name in tables
        }


async def _invoke(caller, url, server_id=SERVER_ID):
    if caller == "route":
        from models.schemas import MCPDiscoverRequest
        from routes.mcp import mcp_discover

        return await mcp_discover(
            MCPDiscoverRequest(server_url=url, server_id=server_id)
        )
    if caller == "fetch":
        return await gateway._fetch_tool_list_payload(url, 1, server_id)
    if caller == "candidate":
        return await gateway.fetch_candidate_tool_surface(url, server_id=server_id)
    return await gateway.discover_mcp_tools(url, server_id=server_id)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("auth", ["bearer", "x-api-key"])
@pytest.mark.parametrize("caller", ["fetch", "candidate", "discover", "route"])
def test_exact_endpoint_uses_registered_credentials(lab, profile, auth, caller):
    lab["register"](profile, auth)
    result = asyncio.run(_invoke(caller, URL))
    assert result["ok"] is True
    assert len(lab["requests"]) == (2 if profile != "legacy" else 1)
    for request in lab["requests"]:
        assert str(request.url) == URL
        header = "Authorization" if auth == "bearer" else "X-Partner-Key"
        assert request.headers[header] == (
            f"Bearer {TOKEN}" if auth == "bearer" else TOKEN
        )
    if caller in {"discover", "route"}:
        assert db.lookup_mcp_tool_metadata(SERVER_ID, TOOL["name"]) is not None


@pytest.mark.parametrize("url", CONFLICTS)
@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("auth", ["bearer", "x-api-key"])
@pytest.mark.parametrize("caller", ["fetch", "candidate", "discover", "route"])
def test_conflict_rejected_before_secrets_and_side_effects(
    lab, caplog, url, profile, auth, caller
):
    lab["register"](profile, auth)
    before = _state()
    caplog.clear()
    result = asyncio.run(_invoke(caller, url))
    assert result == {
        "ok": False,
        "error": "mcp_discovery_endpoint_mismatch",
        "message": "Discovery endpoint does not match the registered MCP server.",
    }
    assert lab["auth"].call_count == 0
    assert lab["client"].call_count == 0
    assert lab["safety"] == []
    assert lab["requests"] == []
    lab["dns"].assert_not_called()
    lab["connect"].assert_not_called()
    assert _state() == before
    assert caplog.text == ""
    assert TOKEN not in json.dumps(result)


@pytest.mark.parametrize("server_id", [None, ""])
def test_preview_does_not_infer_registered_identity_from_url(lab, server_id):
    lab["register"]()
    before = _state()
    result = asyncio.run(_invoke("discover", URL, server_id))
    assert result["ok"] is True
    assert all("authorization" not in r.headers for r in lab["requests"])
    lab["auth"].assert_not_called()
    assert _state() == before
    assert result["validations"][0]["registry"]["persisted"] is False


@pytest.mark.parametrize("caller", ["fetch", "candidate", "discover"])
def test_unknown_identity_fails_without_any_discovery(lab, caller):
    lab["register"]()
    before = _state()
    result = asyncio.run(_invoke(caller, URL, "unknown"))
    assert result["ok"] is False
    assert result["error"] == "server_not_found"
    lab["auth"].assert_not_called()
    lab["client"].assert_not_called()
    assert lab["safety"] == []
    assert _state() == before


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(
    "registered_url,request_url",
    [
        (URL, " HTTPS://EXAMPLE.TEST:443/mcp "),
        ("HTTPS://EXAMPLE.TEST:443/mcp", URL),
        (URL, "https://example.test/a/../mcp"),
        ("http://example.test/mcp", "http://EXAMPLE.TEST:80/mcp"),
        (URL + "?a=1&b=2#section", URL + "?a=1&b=2#section"),
    ],
)
def test_supported_canonical_equivalents(lab, profile, registered_url, request_url):
    lab["register"](profile=profile, url=registered_url)
    result = asyncio.run(_invoke("discover", request_url))
    assert result["ok"] is True
    canonical = canonicalize_outbound_url(registered_url)
    assert result["server_url"] == canonical
    assert all(str(request.url) == canonical for request in lab["requests"])


@pytest.mark.parametrize(
    "registered_url,request_url",
    [
        (URL, "https://example.test/mcp/"),
        (URL, "https://example.test/MCP"),
        (URL, "https://example.test/%6dcp"),
        (URL, "https://example.test./mcp"),
        (URL, URL + "?"),
        (URL, URL + "#"),
        (URL + "?a=1&b=2", URL + "?b=2&a=1"),
        (URL + "?a=1&a=2", URL + "?a=2&a=1"),
        ("https://example.test", "https://example.test/"),
        (URL, "https://example.test:0/mcp"),
    ],
)
def test_endpoint_components_are_not_fuzzily_equated(lab, registered_url, request_url):
    lab["register"](url=registered_url)
    result = asyncio.run(_invoke("discover", request_url))
    assert result["error"] == "mcp_discovery_endpoint_mismatch"
    lab["auth"].assert_not_called()
    lab["client"].assert_not_called()
    assert lab["safety"] == []


@pytest.mark.parametrize(
    "url",
    [
        "https://user:query-sentinel@example.test/mcp",
        "//example.test/mcp",
        "https://example.test:invalid/mcp",
        "",
    ],
)
def test_invalid_binding_input_is_bounded_before_secrets(lab, caplog, url):
    lab["register"]()
    before = _state()
    caplog.clear()
    result = asyncio.run(_invoke("fetch", url))
    assert result == {
        "ok": False,
        "error": "unsafe_mcp_server_url",
        "message": "MCP discovery URL is invalid or not allowed.",
    }
    lab["auth"].assert_not_called()
    lab["client"].assert_not_called()
    assert lab["safety"] == []
    assert _state() == before
    assert caplog.text == ""


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("caller", ["discover", "route", "rebaseline"])
@pytest.mark.parametrize(
    "change", ["unregister", "reregister", "endpoint", "auth", "profile"]
)
def test_inflight_registration_changes_cannot_persist(
    lab, monkeypatch, profile, caller, change
):
    lab["register"](profile=profile)
    original = db.lookup_mcp_server(SERVER_ID)
    changed = False

    async def upstream(request):
        nonlocal changed
        if not changed:
            changed = True
            if change in {"unregister", "reregister"}:
                db.unregister_mcp_server(SERVER_ID)
                if change == "reregister":
                    lab["register"](profile=profile)
                    # A same-clock re-registration must still have a new generation.
                    with db.get_conn() as conn:
                        conn.execute(
                            "UPDATE mcp_servers SET registered_at=? WHERE server_id=?",
                            (original["registered_at"], SERVER_ID),
                        )
            else:
                field, value = {
                    "endpoint": ("url", "https://other.test/mcp"),
                    "auth": ("auth_token_env", "ANOTHER_ENV"),
                    "profile": (
                        "upstream_protocol_profile",
                        "legacy" if profile != "legacy" else "2026-07-28",
                    ),
                }[change]
                with db.get_conn() as conn:
                    conn.execute(
                        f"UPDATE mcp_servers SET {field}=? WHERE server_id=?",
                        (value, SERVER_ID),
                    )
        payload = json.loads(request.content)
        result = {
            "resultType": "complete",
            "ttlMs": 0,
            "cacheScope": "private",
            "supportedVersions": ["2026-07-28"],
            "capabilities": {"tools": {}},
            "tools": [TOOL],
        }
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result}
        )

    lab["hook"][0] = upstream
    before = _state()
    if caller == "rebaseline":
        from fastapi import HTTPException
        from routes.mcp import mcp_rebaseline_discover

        with pytest.raises(HTTPException) as error:
            asyncio.run(mcp_rebaseline_discover(SERVER_ID))
        assert error.value.status_code == (404 if change == "unregister" else 409)
    else:
        result = asyncio.run(_invoke(caller, URL))
        assert result["error"] == "mcp_discovery_registration_changed"
    assert _state() == before


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("caller", ["rebaseline", "boundary"])
def test_registry_only_callers_use_shared_binding_check(
    lab, monkeypatch, profile, caller
):
    from core import ci_boundary_review
    from routes import mcp

    lab["register"](profile=profile)
    stale = db.lookup_mcp_server(SERVER_ID)
    with db.get_conn() as conn:
        conn.execute(
            "UPDATE mcp_servers SET url=? WHERE server_id=?",
            ("https://other.test/mcp", SERVER_ID),
        )
    before = _state()
    if caller == "rebaseline":
        original_lookup = db.lookup_mcp_server
        calls = 0

        def lookup(server_id):
            nonlocal calls
            calls += 1
            return stale if calls == 1 else original_lookup(server_id)

        monkeypatch.setattr(db, "lookup_mcp_server", lookup)
        result = asyncio.run(mcp.mcp_rebaseline_discover(SERVER_ID))
        assert result["error"] == "mcp_discovery_endpoint_mismatch"
    else:
        observation, result, _ = asyncio.run(
            ci_boundary_review._observe(
                stale,
                SERVER_ID,
                {"max_response_bytes": 10000, "max_observed_tools": 20},
            )
        )
        assert observation["status"] == "unavailable"
        assert result is None
    lab["auth"].assert_not_called()
    lab["client"].assert_not_called()
    assert lab["safety"] == []
    assert _state() == before


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(
    "caller", ["fetch", "candidate", "discover", "route", "rebaseline", "boundary"]
)
@pytest.mark.parametrize(
    "error_kind",
    [
        "http",
        "redirect",
        "jsonrpc",
        "invalid_json",
        "timeout",
        "exception_chain",
        "duplicates",
    ],
)
def test_hostile_errors_are_credential_free(lab, caplog, profile, caller, error_kind):
    from core import ci_boundary_review
    from routes import mcp

    endpoint = URL + "?secret=query-sentinel"
    lab["register"](profile=profile, url=endpoint)
    before = _state()
    caplog.clear()
    hostile = "body-sentinel header-sentinel " + TOKEN

    async def fail(request):
        if error_kind == "timeout":
            raise httpx.ReadTimeout(hostile, request=request)
        if error_kind == "exception_chain":
            try:
                raise ValueError(hostile)
            except ValueError as exc:
                raise httpx.ConnectError(hostile, request=request) from exc
        if error_kind in {"http", "redirect"}:
            return httpx.Response(
                503 if error_kind == "http" else 302,
                content=hostile,
                headers={"location": endpoint, "x-secret": hostile},
                extensions={"reason_phrase": hostile.encode()},
            )
        if error_kind == "invalid_json":
            return httpx.Response(
                200, content=hostile, headers={"content-type": "application/json"}
            )
        payload = json.loads(request.content)
        if error_kind == "jsonrpc":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "error": {
                        "code": -32001,
                        "message": hostile,
                        "data": {"url": endpoint, "authorization": hostile},
                    },
                },
            )
        tool = {**TOOL, "name": hostile}
        result = {
            "resultType": "complete",
            "ttlMs": 0,
            "cacheScope": "private",
            "supportedVersions": ["2026-07-28"],
            "capabilities": {"tools": {}},
            "tools": [tool, tool],
        }
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result}
        )

    lab["hook"][0] = fail
    if caller == "rebaseline":
        result = asyncio.run(mcp.mcp_rebaseline_discover(SERVER_ID))
    elif caller == "boundary":
        observation, observed, _ = asyncio.run(
            ci_boundary_review._observe(
                db.lookup_mcp_server(SERVER_ID),
                SERVER_ID,
                {"max_response_bytes": 10000, "max_observed_tools": 20},
            )
        )
        assert observation["status"] == "unavailable"
        result = {"ok": False, "observation": observation, "observed": observed}
    else:
        result = asyncio.run(_invoke(caller, endpoint))
    assert result["ok"] is False
    rendered = json.dumps(result) + caplog.text
    assert all(
        s not in rendered
        for s in (
            TOKEN,
            "query-sentinel",
            "header-sentinel",
            "body-sentinel",
            "Traceback",
            "__cause__",
            "__context__",
        )
    )
    assert len(json.dumps(result)) < 1000
    assert _state() == before
    assert lab["client"].call_count == 1
    lab["dns"].assert_not_called()
    lab["connect"].assert_not_called()


def test_candidate_compare_and_write_rejects_change_after_fetch(lab):
    lab["register"]()
    result = asyncio.run(_invoke("candidate", URL))
    assert result["ok"]
    db.unregister_mcp_server(SERVER_ID)
    lab["register"]()
    before = _state()
    with pytest.raises(db.MCPDiscoveryBindingChanged):
        db.save_rebaseline_candidate(
            SERVER_ID, result["validated_tools"], expected_server=result["registered"]
        )
    assert _state() == before


@pytest.mark.parametrize("profile", PROFILES)
def test_candidate_budget_error_does_not_return_endpoint_query(lab, profile):
    endpoint = URL + "?credential=query-sentinel"
    lab["register"](profile=profile, url=endpoint)
    before = _state()
    result = asyncio.run(
        gateway.fetch_candidate_tool_surface(endpoint, server_id=SERVER_ID, max_tools=0)
    )
    assert result["error"] == "too_many_tools"
    assert "server_url" not in result
    assert "query-sentinel" not in json.dumps(result)
    assert _state() == before


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("caller", ["candidate", "rebaseline", "boundary"])
@pytest.mark.parametrize("tool_count", [1, 20])
def test_candidate_validation_error_does_not_echo_upstream(
    lab, caplog, profile, caller, tool_count
):
    from core import ci_boundary_review
    from routes import mcp

    endpoint = URL + "?credential=query-sentinel"
    lab["register"](profile=profile, url=endpoint)
    before = _state()
    caplog.clear()
    hostile = "body-sentinel_header-sentinel_" + TOKEN

    async def respond(request):
        payload = json.loads(request.content)
        result = (
            {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}
            if payload["method"] == "server/discover"
            else {
                "tools": [
                    {
                        **TOOL,
                        "name": f"{hostile}-{index}",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                        },
                    }
                    for index in range(tool_count)
                ]
            }
        )
        result.update({"resultType": "complete", "ttlMs": 0, "cacheScope": "private"})
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result}
        )

    lab["hook"][0] = respond
    if caller == "rebaseline":
        result = asyncio.run(mcp.mcp_rebaseline_discover(SERVER_ID))
    elif caller == "boundary":
        observation, observed, findings = asyncio.run(
            ci_boundary_review._observe(
                db.lookup_mcp_server(SERVER_ID),
                SERVER_ID,
                {
                    "max_response_bytes": 30000,
                    "max_observed_tools": 20,
                    "max_findings": 20,
                },
            )
        )
        assert observed is None
        assert observation["error_class"] == "surface_validation_failed"
        assert len(findings) == min(tool_count, 16)
        result = {"observation": observation, "findings": findings}
    else:
        result = asyncio.run(_invoke("candidate", endpoint))
    if caller != "boundary":
        assert result["error"] == "candidate_validation_failed"
        assert len(result["blocked"]) == min(tool_count, 16)
        assert result["message"].startswith(f"{tool_count} of {tool_count} tools")
    exposed = json.dumps(result) + caplog.text
    for sentinel in ("query-sentinel", "body-sentinel", "header-sentinel", TOKEN):
        assert sentinel not in exposed
    assert len(json.dumps(result)) < 10000
    assert _state() == before
    lab["dns"].assert_not_called()
    lab["connect"].assert_not_called()


def test_discovery_transaction_excludes_concurrent_replacement(lab, monkeypatch):
    lab["register"]()
    fetched = asyncio.run(_invoke("fetch", URL))
    entered = threading.Event()
    writer_started = threading.Event()
    release = threading.Event()
    original_upsert = db.upsert_mcp_tool_metadata

    def paused_upsert(*args, **kwargs):
        entered.set()
        assert writer_started.wait(5)
        assert release.wait(5)
        return original_upsert(*args, **kwargs)

    monkeypatch.setattr(db, "upsert_mcp_tool_metadata", paused_upsert)

    def persist():
        with db.mcp_discovery_transaction(fetched["registered"]):
            return gateway._apply_discovered_tools(fetched)

    def replace():
        writer_started.set()
        db.unregister_mcp_server(SERVER_ID)
        lab["register"]()

    with ThreadPoolExecutor(max_workers=2) as pool:
        discovery = pool.submit(persist)
        assert entered.wait(5)
        writer = pool.submit(replace)
        assert writer_started.wait(5)
        assert not writer.done()
        release.set()
        assert discovery.result(timeout=5)["ok"] is True
        writer.result(timeout=5)
    assert db.lookup_mcp_tool_metadata(SERVER_ID, TOOL["name"]) is None


@pytest.mark.parametrize(
    "mutation", ["remove", "after_secret", "after_dns", "after_client"]
)
def test_binding_check_mutations_are_killed(lab, caplog, monkeypatch, mutation):
    """Execute mutated production code against the zero-side-effect regression."""
    source = ast.parse(inspect.getsource(gateway._fetch_tool_list_payload))
    body = next(node for node in source.body[0].body if isinstance(node, ast.Try)).body
    binding = next(
        node
        for node in body
        if isinstance(node, ast.If)
        and "mcp_discovery_endpoint_mismatch" in ast.unparse(node)
    )
    if mutation == "remove":
        binding.body = [node for node in binding.body if not isinstance(node, ast.If)]
    elif mutation == "after_client":
        construction = ast.parse(
            'create_async_client(timeout=timeout, purpose="mutation")'
        ).body[0]
        body.insert(body.index(binding), construction)
    else:
        body.remove(binding)
        target = "auth_headers" if mutation == "after_secret" else "server_url"
        index = next(
            i
            for i, node in enumerate(body)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == target for t in node.targets)
        )
        body.insert(index + 1, binding)
    namespace = dict(vars(gateway))
    exec(
        compile(
            ast.fix_missing_locations(source), "<discovery-binding-mutation>", "exec"
        ),
        namespace,
    )
    monkeypatch.setattr(
        gateway, "_fetch_tool_list_payload", namespace["_fetch_tool_list_payload"]
    )
    with pytest.raises(AssertionError):
        test_conflict_rejected_before_secrets_and_side_effects(
            lab, caplog, CONFLICTS[1], "legacy", "bearer", "discover"
        )
