"""Moving CoT bytes: UDP (multicast or unicast) and TCP to a TAK server.

Everything above this file talks to the small `Transport` protocol, so tests swap in a fake.
IPv4 only. Nothing here is encrypted or authenticated (see docs/day-09.md, Security).
"""

from __future__ import annotations

import ipaddress
import select
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol
from urllib.parse import urlsplit

from sortie.adapters.cot.decode import MAX_EVENT_BYTES
from sortie.adapters.cot.framing import split_events

Scheme = Literal["udp", "tcp"]
SCHEMES: tuple[Scheme, ...] = ("udp", "tcp")
DEFAULT_PORTS: dict[Scheme, int] = {"udp": 6969, "tcp": 8087}  # SA multicast; TAK plain TCP
DEFAULT_URL = "udp://239.2.3.1:6969"  # the standard TAK situational-awareness multicast group
MAX_PORT = 65535
# Multicast hop limit 1: packets stay on the local network segment and are never routed on.
MULTICAST_TTL = 1
MAX_DATAGRAM_BYTES = 65535
MAX_DATAGRAMS_PER_RECEIVE = 1000  # one receive() call never loops forever under a flood
CONNECT_TIMEOUT_SEC = 2.0
SEND_TIMEOUT_SEC = 2.0
RECONNECT_AFTER_SEC = 5.0
TCP_READ_BYTES = 65536
ANY_INTERFACE = "0.0.0.0"


class CotTransportError(Exception):
    """Sending failed (network down, TAK server unreachable). The message is user-readable."""


class Transport(Protocol):
    def send(self, payload: bytes) -> None:
        """Send one event. Raises CotTransportError."""
        ...

    def receive(self) -> tuple[bytes, ...]:
        """Every complete event waiting right now; never blocks."""
        ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class CotEndpoint:
    scheme: Scheme
    host: str
    port: int

    @property
    def is_multicast(self) -> bool:
        try:
            return ipaddress.ip_address(self.host).is_multicast
        except ValueError:  # a host name, not an address
            return False

    @property
    def url(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}"


def parse_cot_url(url: str) -> CotEndpoint:
    """`udp://239.2.3.1:6969` or `tcp://takserver.local:8087` -> CotEndpoint. Raises ValueError."""
    parts = urlsplit(url.strip())
    if parts.scheme not in SCHEMES:
        raise ValueError(f"CoT URL must start with udp:// or tcp://, got {url!r}")
    if parts.path not in ("", "/") or parts.query or parts.fragment or parts.username:
        raise ValueError(f"CoT URL must be just scheme://host:port, got {url!r}")
    try:
        port = parts.port
    except ValueError as error:  # non-numeric or out of range
        raise ValueError(f"CoT URL has an invalid port: {url!r}") from error
    if not parts.hostname:
        raise ValueError(f"CoT URL needs a host: {url!r}")
    scheme: Scheme = "udp" if parts.scheme == "udp" else "tcp"
    resolved_port = DEFAULT_PORTS[scheme] if port is None else port
    if not 0 < resolved_port <= MAX_PORT:
        raise ValueError(f"CoT URL port must be 1 to {MAX_PORT}: {url!r}")
    return CotEndpoint(scheme=scheme, host=parts.hostname, port=resolved_port)


class UdpTransport:
    """Sends datagrams to the endpoint. With `listen`, also receives on the endpoint's port:
    joining the group for a multicast address, or binding to the address for unicast."""

    def __init__(self, endpoint: CotEndpoint, listen: bool = False) -> None:
        self._endpoint = endpoint
        self._sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if endpoint.is_multicast:
            self._sender.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, MULTICAST_TTL)
        self._listener = _udp_listener(endpoint) if listen else None

    def send(self, payload: bytes) -> None:
        try:
            self._sender.sendto(payload, (self._endpoint.host, self._endpoint.port))
        except OSError as error:
            message = f"Could not send CoT to {self._endpoint.url}: {error}"
            raise CotTransportError(message) from error

    def receive(self) -> tuple[bytes, ...]:
        if self._listener is None:
            return ()
        datagrams: tuple[bytes, ...] = ()
        while len(datagrams) < MAX_DATAGRAMS_PER_RECEIVE:
            try:
                data, _sender = self._listener.recvfrom(MAX_DATAGRAM_BYTES)
            except BlockingIOError:
                break
            datagrams = (*datagrams, data)
        return datagrams

    def close(self) -> None:
        self._sender.close()
        if self._listener is not None:
            self._listener.close()


def _udp_listener(endpoint: CotEndpoint) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):  # lets ATAK-style tools share the SA port on one host
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    if endpoint.is_multicast:
        sock.bind(("", endpoint.port))
        group = socket.inet_aton(endpoint.host) + socket.inet_aton(ANY_INTERFACE)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, group)
    else:
        sock.bind((endpoint.host, endpoint.port))
    sock.setblocking(False)
    return sock


Connect = Callable[[tuple[str, int], float], socket.socket]


class TcpTransport:
    """A plain TCP stream to a TAK server (port 8087). Connects on first use; after a failure it
    waits RECONNECT_AFTER_SEC before trying again, so a dead server doesn't stall every frame."""

    def __init__(
        self,
        endpoint: CotEndpoint,
        clock: Callable[[], float] = time.monotonic,
        connect: Connect = socket.create_connection,
    ) -> None:
        self._endpoint = endpoint
        self._clock = clock
        self._connect = connect
        self._sock: socket.socket | None = None
        self._retry_at = 0.0
        self._buffer = b""

    def send(self, payload: bytes) -> None:
        sock = self._ensure_connected()
        try:
            sock.sendall(payload)
        except OSError as error:
            self._drop_connection()
            message = f"Lost the TAK server at {self._endpoint.url}: {error}"
            raise CotTransportError(message) from error

    def receive(self) -> tuple[bytes, ...]:
        sock = self._sock
        if sock is None:
            return ()
        try:
            readable, _, _ = select.select([sock], [], [], 0)
            chunk = sock.recv(TCP_READ_BYTES) if readable else None
        except OSError:
            self._drop_connection()
            return ()
        if chunk == b"":  # the server closed the connection
            self._drop_connection()
            return ()
        split = split_events(self._buffer + (chunk or b""), MAX_EVENT_BYTES)
        self._buffer = split.rest
        return split.events

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def _ensure_connected(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        if self._clock() < self._retry_at:
            raise CotTransportError(f"TAK server at {self._endpoint.url} is unreachable; retrying")
        try:
            sock = self._connect((self._endpoint.host, self._endpoint.port), CONNECT_TIMEOUT_SEC)
        except OSError as error:
            self._retry_at = self._clock() + RECONNECT_AFTER_SEC
            raise CotTransportError(
                f"Could not connect to the TAK server at {self._endpoint.url}: {error}"
            ) from error
        sock.settimeout(SEND_TIMEOUT_SEC)
        self._sock = sock
        self._buffer = b""
        return sock

    def _drop_connection(self) -> None:
        self.close()
        self._buffer = b""
        self._retry_at = self._clock() + RECONNECT_AFTER_SEC


def open_transport(endpoint: CotEndpoint, listen: bool = False) -> Transport:
    """The real transport for an endpoint. TCP always listens on its one connection."""
    if endpoint.scheme == "udp":
        return UdpTransport(endpoint, listen=listen)
    return TcpTransport(endpoint)
