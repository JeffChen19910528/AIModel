"""Request hardening: rate limiting, cross-site POST blocking, response headers."""
import threading
import time
from collections import OrderedDict
from urllib.parse import urlsplit

from flask import abort, request

SECURITY_HEADERS = {
    'Content-Security-Policy': ("default-src 'none'; img-src 'self'; form-action 'self'; "
                                "base-uri 'none'; frame-ancestors 'none'"),
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'DENY',
    # Not "no-referrer": that makes browsers send `Origin: null` on our own form.
    'Referrer-Policy': 'same-origin',
    'Cross-Origin-Resource-Policy': 'same-origin',
}


class RateLimiter:
    """Per-client token bucket; O(1) per check and bounded in memory."""

    def __init__(self, rate, burst, max_clients=10_000, clock=time.monotonic):
        self._rate = rate
        self._burst = burst
        self._max_clients = max_clients
        self._clock = clock
        self._buckets = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, client):
        if self._rate <= 0:  # disabled
            return True
        with self._lock:
            now = self._clock()
            tokens, last = self._buckets.pop(client, (self._burst, now))
            tokens = min(self._burst, tokens + (now - last) * self._rate)
            allowed = tokens >= 1
            self._buckets[client] = (tokens - 1 if allowed else tokens, now)
            if len(self._buckets) > self._max_clients:
                self._buckets.popitem(last=False)
            return allowed


def is_cross_site(req):
    """True if a browser says this request was initiated by another site."""
    fetch_site = req.headers.get('Sec-Fetch-Site')
    if fetch_site is not None:
        return fetch_site not in ('same-origin', 'none')
    origin = req.headers.get('Origin')
    return origin is not None and urlsplit(origin).netloc != req.host


def init_security(app):
    limiter = RateLimiter(app.config['RATE_LIMIT_PER_SECOND'], app.config['RATE_LIMIT_BURST'])

    @app.before_request
    def guard_writes():
        # Runs before the body is parsed, so rejected requests stay cheap.
        if request.method == 'POST':
            if is_cross_site(request):
                abort(403)
            if not limiter.allow(request.remote_addr):
                abort(429)

    @app.after_request
    def add_headers(response):
        response.headers.update(SECURITY_HEADERS)
        return response
