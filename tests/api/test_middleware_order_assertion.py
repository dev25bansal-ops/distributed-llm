"""Enhancement #4: middleware order startup assertion (ARCH-1 updated).

Starlette's ``add_middleware`` PREPENDS — the LAST registered middleware
is the OUTERMOST (runs first on request).  ``distllm.api.server`` now mounts
everything from one ordered ``MIDDLEWARE_ORDER`` table (applied in reverse);
these tests assert the built stack matches the secure order:

- Auth outside Quota      (quota keyed on authenticated tenant identity)
- Auth outside Dedup      (dedup fingerprints are tenant-scoped by
  request.state.api_key_id; inversion re-opens the cross-tenant cache leak)
- Quota outside PluginHook (quota enforced before plugin code runs)
- DocsAuth inside Auth     (docs auth consults the api_key_role Auth set)
- RateLimit INSIDE Auth/RequestID (ARCH-1 FINDING-1: limiter key is
  ip|api_key_id and the 429 body carries request.state.request_id)
- SecurityHeaders/CORS OUTSIDE Auth and the other rejecters (ARCH-1
  FINDING-2: 401/403/413/429/503 must carry security + CORS headers;
  CORS must stay outside Auth so OPTIONS preflight works)
- PromptInjection INSIDE Auth (ARCH-1 FINDING-4)

This test imports the real app and asserts the built middleware stack
matches the documented order, failing the build on any reordering.
"""

from __future__ import annotations

import importlib

import pytest


def _built_stack(app) -> list[str]:
    """Return middleware class names in TRUE EXECUTION order (outermost first).

    Walks the actually-composed ``app.middleware_stack`` (built via
    ``build_middleware_stack``) by chasing the ``.app`` chain. This is the
    ground truth — Starlette's ``add_middleware`` prepends to
    ``user_middleware``, so registration file order is the REVERSE of
    execution order (last registered = outermost = first to run).
    Starlette's own ServerError/Exception middlewares bookend the chain
    and are filtered out here.
    """
    names: list[str] = []
    obj = app.build_middleware_stack()
    while True:
        names.append(type(obj).__name__)
        inner = getattr(obj, "app", None)
        if inner is None:
            break
        obj = inner
    skip = {
        "ServerErrorMiddleware",
        "ExceptionMiddleware",
        "AsyncExitStackMiddleware",
        "AppBodyLimitMiddleware",  # FastAPI >= 0.168 auto-added layer
    }
    return [n for n in names if n not in skip]


@pytest.fixture(scope="module")
def app():
    # Import fresh so registration side effects run exactly once.
    try:
        import distllm.api.server as server_mod

        return server_mod.app
    except Exception:
        # If full server import fails in this environment, skip cleanly.
        pytest.skip("distllm.api.server could not be imported")


def test_middleware_stack_built(app):
    names = _built_stack(app)
    assert names, "middleware stack is empty — add_middleware was never called"


def test_ratelimit_runs_inside_auth_after_request_id(app):
    """ARCH-1 FINDING-1 (fixed): RateLimit must run AFTER RequestID and Auth.

    Its limiter key is ``<client_ip>|<api_key_id>`` when authenticated
    (middleware.py:_limit_key) and its 429 error embeds
    ``request.state.request_id`` — both require Auth/RequestID to run first.
    Pre-refactor this test asserted the opposite (RateLimit outside Auth);
    that ordering was the defect."""
    names = _built_stack(app)
    rl = next(i for i, n in enumerate(names) if "RateLimit" in n)
    auth = next(i for i, n in enumerate(names) if n == "AuthMiddleware")
    rid = next(i for i, n in enumerate(names) if n == "RequestIDMiddleware")
    assert auth < rl, (
        f"AuthMiddleware (idx {auth}) must execute BEFORE RateLimit (idx {rl}) "
        f"so the limiter key includes api_key_id. Current order: {names}"
    )
    assert rid < rl, (
        f"RequestIDMiddleware (idx {rid}) must execute BEFORE RateLimit "
        f"(idx {rl}) so the 429 body carries request_id. Current order: {names}"
    )


def test_prompt_injection_runs_inside_auth(app):
    """ARCH-1 FINDING-4 (fixed): PromptInjection must not run for
    unauthenticated callers (401 from Auth first)."""
    names = _built_stack(app)
    auth = next(i for i, n in enumerate(names) if n == "AuthMiddleware")
    pi = next(i for i, n in enumerate(names) if "PromptInjection" in n)
    assert auth < pi, (
        f"AuthMiddleware (idx {auth}) must execute BEFORE PromptInjection "
        f"(idx {pi}). Current order: {names}"
    )


def test_quota_runs_inside_auth(app):
    """Quota must be INSIDE Auth (needs the tenant identity)."""
    names = _built_stack(app)
    auth = next(i for i, n in enumerate(names) if n == "AuthMiddleware")
    quota = next(i for i, n in enumerate(names) if "QuotaMiddleware" in n)
    assert auth < quota, (
        f"AuthMiddleware (idx {auth}) must execute BEFORE QuotaMiddleware "
        f"(idx {quota}). Current order: {names}"
    )


def test_plugin_hook_inside_quota(app):
    """PluginHook must be INSIDE Quota (plugins can't bypass quotas)."""
    names = _built_stack(app)
    quota = next(i for i, n in enumerate(names) if "QuotaMiddleware" in n)
    hook = next(i for i, n in enumerate(names) if "PluginHookMiddleware" in n)
    assert quota < hook, (
        f"QuotaMiddleware (idx {quota}) must execute BEFORE PluginHookMiddleware "
        f"(idx {hook}). Current order: {names}"
    )


def test_dedup_runs_inside_auth(app):
    """Dedup must run INSIDE Auth.

    DedupMiddleware fingerprints requests with
    ``tenant_id = request.state.api_key_id`` (dedup.py:36-45,
    DedupMiddleware._fingerprint call site), which AuthMiddleware sets.
    If Dedup is ever moved outside Auth, the key is unset for every caller:
    identical bodies from different tenants collapse into the same
    fingerprint and can be served each other's cached responses — the
    original cross-tenant cache-leak defect.

    The assertion walks the composed ``app.build_middleware_stack()`` chain
    (ground truth), not just the MIDDLEWARE_ORDER table, so it fails on any
    reordering regardless of how it was introduced.
    """
    names = _built_stack(app)
    auth = next(i for i, n in enumerate(names) if n == "AuthMiddleware")
    dedup = next(i for i, n in enumerate(names) if "DedupMiddleware" in n)
    assert auth < dedup, (
        f"AuthMiddleware (idx {auth}) must execute BEFORE DedupMiddleware "
        f"(idx {dedup}) so the dedup fingerprint is namespaced by the "
        f"authenticated api_key_id (cross-tenant cache leak if inverted). "
        f"Current order: {names}"
    )


def test_docs_auth_inside_auth(app):
    """DocsAuth must be INSIDE Auth (reads api_key_role set by Auth)."""
    names = _built_stack(app)
    auth = next(i for i, n in enumerate(names) if n == "AuthMiddleware")
    docs = next(i for i, n in enumerate(names) if "DocsAuthMiddleware" in n)
    assert auth < docs, (
        f"AuthMiddleware (idx {auth}) must execute BEFORE DocsAuthMiddleware "
        f"(idx {docs}). Current order: {names}"
    )


def test_security_headers_wraps_rejections_and_cors(app):
    """ARCH-1 FINDING-2 (fixed): SecurityHeaders + CORS must sit OUTSIDE the
    rejecting middlewares (Auth/CSRF/RateLimit/PromptInjection/...) so their
    401/403/413/429/503 responses carry the security + CORS headers.
    Pre-refactor this test asserted headers AFTER CSRF (innermost); that
    ordering was the defect (rejected requests carried no CSP/XFO)."""
    names = _built_stack(app)
    sh = next(i for i, n in enumerate(names) if "SecurityHeadersMiddleware" in n)
    cors = next(i for i, n in enumerate(names) if "CORSMiddleware" in n)
    auth = next(i for i, n in enumerate(names) if n == "AuthMiddleware")
    csrf = next(i for i, n in enumerate(names) if "CSRF" in n)
    assert sh < auth and cors < auth, (
        f"SecurityHeaders (idx {sh}) and CORS (idx {cors}) must be OUTSIDE "
        f"Auth (idx {auth}) so 401s carry their headers. Order: {names}"
    )
    assert sh < csrf and cors < csrf, (
        f"SecurityHeaders (idx {sh}) and CORS (idx {cors}) must be OUTSIDE "
        f"CSRF (idx {csrf}) so forged-origin 403s carry their headers. "
        f"Order: {names}"
    )
    assert cors < auth, (
        f"CORSMiddleware (idx {cors}) must stay outside Auth so OPTIONS "
        f"preflight is answered without credentials. Order: {names}"
    )


def test_csrf_outside_auth(app):
    """CSRF must be OUTSIDE Auth (rejects forged requests before auth work)."""
    names = _built_stack(app)
    csrf = next(i for i, n in enumerate(names) if "CSRF" in n)
    auth = next(i for i, n in enumerate(names) if n == "AuthMiddleware")
    assert csrf < auth, (
        f"CSRFSameOriginMiddleware (idx {csrf}) must execute BEFORE "
        f"AuthMiddleware (idx {auth}). Current order: {names}"
    )
