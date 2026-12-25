"""Launch-link session: keeps other local accounts out of the loopback API.

Loopback TCP is open to every account on the machine, so the Host and Origin
checks only stop browsers on other sites. The browser instead proves it was
given the launch link printed in the server's terminal, as Jupyter does. The
link carries the token in its fragment, which never reaches the server or its
log, and the page keeps it in its own origin's storage. A cookie would not do:
browsers send cookies to every port on a host, including a listener another
account starts there.

The page never sends the token itself. While the council is stopped, another
account can listen on its port, and an open council tab would send it its next
request. So for each request the page asks for a challenge, which only a server
that knows the token can answer, and then signs that one request with an HMAC
of the token (see `Challenges`). Scripts may still send the token as a bearer
header.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import struct
import time
from pathlib import Path
from urllib.parse import urlsplit

from app.config import DATA_DIR

LAUNCH_REQUIRED = (
    "Open the launch link printed in the terminal where the council is running."
)
TOKEN_FILE = "launch.token"
# secrets.token_urlsafe(32): 32 random bytes as 43 URL-safe characters.
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")


def _read_token(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    token = raw.strip().decode("ascii", errors="replace")
    return token if _TOKEN_PATTERN.fullmatch(token) else None


def load_or_create_launch_token(path: Path | None = None) -> str:
    """Reuse the saved token so the browser's saved session survives restarts.

    A missing, empty or malformed file gets a new token; deleting the file and
    restarting rotates it.
    """
    path = path or DATA_DIR / TOKEN_FILE
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent == DATA_DIR:
        path.parent.chmod(0o700)
    token = _read_token(path)
    if token:
        path.chmod(0o600)
        return token
    token = secrets.token_urlsafe(32)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as token_file:
            os.fchmod(token_file.fileno(), 0o600)
            token_file.write(token + "\n")
            token_file.flush()
            os.fsync(token_file.fileno())
        try:
            # A link publishes the complete file only if it is still missing,
            # so two servers starting together agree on one token.
            os.link(temp_path, path)
        except FileExistsError:
            existing = _read_token(path)
            if existing:
                return existing
            os.replace(temp_path, path)  # replace an empty or corrupt file
        except OSError:
            # The filesystem has no hard links: publish by renaming instead.
            os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return token


def token_matches(candidate: str | None, token: str) -> bool:
    # Constant time, so response timing cannot reveal a partly correct guess.
    return bool(candidate) and hmac.compare_digest(
        candidate.encode("utf-8"), token.encode("utf-8")
    )


def bearer_token(authorization: str | None) -> str | None:
    """The token from an `Authorization: Bearer <token>` header, if any."""
    scheme, _, credentials = (authorization or "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    return credentials.strip() or None


def origin(host: str, port: int) -> str:
    host = f"[{host}]" if ":" in host else host
    return f"http://{host}:{port}"


def launch_url(host: str, port: int, token: str) -> str:
    return f"{origin(host, port)}/#token={token}"


# The page's signed requests: `Authorization: Council <nonce>.<proof>`.
CHALLENGE_SCHEME = "council"
CHALLENGE_PATH = "/auth/challenge"
CHALLENGE_TTL_SECONDS = 60.0
CHALLENGE_STALE = (
    "The council's challenge for this request expired or was already used. Try again."
)
# The page's own nonce for a challenge: 32 random bytes, base64url.
CLIENT_NONCE_PATTERN = r"^[A-Za-z0-9_-]{43}$"
# A server nonce: 16 random bytes, an 8-byte expiry and a 16-byte tag.
_NONCE_BYTES = 40
_BODY_BYTES = 24


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes | None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", text):
        return None
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except ValueError:
        return None


def _mac(token: str, *parts: str) -> str:
    # Every part is base64url, a method, a request target or a Host header, none
    # of which can hold a newline, so the joined message is unambiguous.
    message = "\n".join(parts).encode("utf-8")
    return _b64(hmac.new(token.encode("utf-8"), message, hashlib.sha256).digest())


def server_proof(token: str, client_nonce: str, nonce: str, host: str) -> str:
    """What the challenge returns: proof that this server knows the token."""
    return _mac(token, "council-server", client_nonce, nonce, host)


def request_proof(token: str, nonce: str, method: str, target: str, host: str) -> str:
    """What the page sends: proof of the token for exactly one request."""
    return _mac(token, "council-request", nonce, method.upper(), target, host)


def challenge_credentials(authorization: str | None) -> str | None:
    """The `<nonce>.<proof>` of an `Authorization: Council ...` header, if any."""
    scheme, _, credentials = (authorization or "").partition(" ")
    if scheme.lower() != CHALLENGE_SCHEME:
        return None
    return credentials.strip() or None


def request_target(scope) -> str:
    """The path and query the client sent, as the page signs them."""
    raw = scope.get("raw_path") or scope.get("path", "").encode("utf-8")
    path = raw.split(b"?", 1)[0].decode("latin-1")
    query = scope.get("query_string", b"").decode("latin-1")
    return f"{path}?{query}" if query else path


# What `localhost` means to a browser.
_LOCALHOST = frozenset(map(ipaddress.ip_address, ("127.0.0.1", "::1")))


def _reached(hostname: str | None, address: str) -> bool:
    """Whether a connection to `hostname` arrives at the listening `address`."""
    try:
        listening = ipaddress.ip_address(address)
        if hostname == "localhost":
            return listening in _LOCALHOST
        return ipaddress.ip_address(hostname or "") == listening
    except ValueError:
        # An in-process client has a name in place of a listening address.
        return hostname == address


def served_host(request) -> str | None:
    """The Host header, if it names the address and port this connection reached.

    The page signs the host it was loaded from. A listener on another port or
    loopback address that relayed the page's challenge or request here would
    have to name its own, which is not the council's, so its relayed proofs are
    refused. `localhost` names both loopback addresses, so it counts only when
    the council holds both; otherwise another account may listen on the other.
    """
    host = request.headers.get("host", "")
    server = request.scope.get("server")
    try:
        parts = urlsplit("http://" + host)
        port = parts.port or 80
    except ValueError:
        return None
    if not host or not server or server[1] != port:
        return None
    if parts.hostname == "localhost" and not request.app.state.holds_localhost:
        return None
    return host if _reached(parts.hostname, server[0]) else None


class Challenges:
    """Single-use challenges that let the page prove it holds the token.

    The page sends its own random nonce; the server answers with a nonce of its
    own and an HMAC proving it knows the token, so a page whose server cannot
    answer sends nothing more. The page then signs one request (the nonce,
    method, path, query and host) with the token. Another account listening on
    the port while the council is stopped therefore receives no token and no
    request body, and any proof it collects is useless: the server accepts only
    nonces that it issued itself, tagged with a key that exists only in this
    process, each once and within a minute.

    Issuing a nonce keeps no state, so other accounts cannot fill memory by
    asking for challenges; only nonces of correctly signed requests are kept,
    until they expire.
    """

    OK, STALE, INVALID = "ok", "stale", "invalid"

    def __init__(self, ttl: float = CHALLENGE_TTL_SECONDS) -> None:
        self._key = secrets.token_bytes(32)
        self._ttl = ttl
        self._used: dict[bytes, float] = {}
        self.clock = time.monotonic

    def _tag(self, body: bytes) -> bytes:
        return hmac.new(self._key, body, hashlib.sha256).digest()[:16]

    def issue(self, token: str, client_nonce: str, host: str) -> dict[str, str]:
        body = secrets.token_bytes(16) + struct.pack(">d", self.clock() + self._ttl)
        nonce = _b64(body + self._tag(body))
        return {"nonce": nonce, "proof": server_proof(token, client_nonce, nonce, host)}

    def check(
        self, token: str, credentials: str, method: str, target: str, host: str
    ) -> str:
        """OK; STALE for a correct proof whose nonce expired, was used or came
        from another server process (the page then asks again); else INVALID."""
        nonce, dot, proof = credentials.partition(".")
        raw = _unb64(nonce)
        if not dot or raw is None or len(raw) != _NONCE_BYTES:
            return self.INVALID
        expected = request_proof(token, nonce, method, target, host)
        if not hmac.compare_digest(proof.encode("utf-8"), expected.encode("utf-8")):
            return self.INVALID
        body, tag = raw[:_BODY_BYTES], raw[_BODY_BYTES:]
        if not hmac.compare_digest(tag, self._tag(body)):
            return self.STALE
        now = self.clock()
        self._used = {seen: until for seen, until in self._used.items() if until > now}
        (expires,) = struct.unpack(">d", body[16:])
        # Keyed by the decoded bytes: base64 can spell one nonce several ways.
        if expires <= now or raw in self._used:
            return self.STALE
        self._used[raw] = expires
        return self.OK
