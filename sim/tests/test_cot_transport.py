"""CoT transports: URL parsing, TCP framing, and real loopback UDP/TCP (127.0.0.1 only)."""

import socket
import threading
import time

import pytest
from cot_fixtures import event_xml

from sortie.adapters.cot import CotTransportError, parse_cot_url
from sortie.adapters.cot.framing import split_events
from sortie.adapters.cot.transport import (
    RECONNECT_AFTER_SEC,
    CotEndpoint,
    TcpTransport,
    UdpTransport,
    open_transport,
)

LOOPBACK = "127.0.0.1"
WAIT_SEC = 2.0


def _free_port(kind: int) -> int:
    with socket.socket(socket.AF_INET, kind) as probe:
        probe.bind((LOOPBACK, 0))
        return probe.getsockname()[1]


def _receive_until(transport, count: int, wait_sec: float = WAIT_SEC) -> tuple[bytes, ...]:
    received: tuple[bytes, ...] = ()
    deadline = time.monotonic() + wait_sec
    while len(received) < count and time.monotonic() < deadline:
        received = received + transport.receive()
        time.sleep(0.01)
    return received


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("udp://239.2.3.1:6969", CotEndpoint("udp", "239.2.3.1", 6969)),
        ("udp://239.2.3.1", CotEndpoint("udp", "239.2.3.1", 6969)),
        ("tcp://takserver.local:8087", CotEndpoint("tcp", "takserver.local", 8087)),
        ("tcp://10.0.0.5", CotEndpoint("tcp", "10.0.0.5", 8087)),
        (" udp://127.0.0.1:4242/ ", CotEndpoint("udp", "127.0.0.1", 4242)),
    ],
)
def test_parse_cot_url(url, expected):
    assert parse_cot_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "http://239.2.3.1:6969",
        "udp239.2.3.1",
        "udp://:6969",
        "udp://host:notaport",
        "udp://host:70000",
        "tcp://host:0",
        "tcp://user:pw@host:8087",
        "tcp://host:8087/path",
        "tcp://host:8087?x=1",
    ],
)
def test_parse_cot_url_refuses_anything_else(url):
    with pytest.raises(ValueError, match="CoT URL"):
        parse_cot_url(url)


def test_endpoint_knows_multicast_and_url():
    assert CotEndpoint("udp", "239.2.3.1", 6969).is_multicast
    assert not CotEndpoint("udp", "127.0.0.1", 6969).is_multicast
    assert not CotEndpoint("tcp", "takserver.local", 8087).is_multicast
    assert CotEndpoint("tcp", "h", 1).url == "tcp://h:1"


def test_split_events_handles_partial_and_back_to_back_events():
    one, two = event_xml(uid="a").encode(), event_xml(uid="b").encode()
    split = split_events(one + b"\n" + two[:40], 1000)
    assert split.events == (one,) and split.rest == b"\n" + two[:40]
    split = split_events(split.rest + two[40:], 1000)
    assert split.events == (two,) and split.rest == b""


def test_split_events_drops_an_event_that_never_ends():
    split = split_events(b"<event " + b"x" * 100, 50)
    assert split.events == () and split.rest == b"" and split.overflowed


def test_udp_loopback_send_and_receive():
    endpoint = CotEndpoint("udp", LOOPBACK, _free_port(socket.SOCK_DGRAM))
    listener = UdpTransport(endpoint, listen=True)
    sender = UdpTransport(endpoint)
    try:
        payloads = (event_xml(uid="a").encode(), event_xml(uid="b").encode())
        for payload in payloads:
            sender.send(payload)
        assert _receive_until(listener, 2) == payloads
        assert sender.receive() == ()  # a send-only transport hears nothing
    finally:
        sender.close()
        listener.close()


def test_udp_send_failure_becomes_transport_error():
    sender = UdpTransport(CotEndpoint("udp", LOOPBACK, 9))
    sender.close()  # sending on a closed socket fails
    with pytest.raises(CotTransportError, match="Could not send CoT"):
        sender.send(b"<event/>")


def test_multicast_transport_sets_up_without_sending():
    transport = open_transport(CotEndpoint("udp", "239.2.3.1", _free_port(socket.SOCK_DGRAM)))
    assert isinstance(transport, UdpTransport)
    transport.close()


class _TakServer:
    """A one-connection TCP server on loopback: records bytes in, can push bytes out."""

    def __init__(self) -> None:
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind((LOOPBACK, 0))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        self.received = b""
        self.conn: socket.socket | None = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        self.conn, _ = self.server.accept()
        self.ready.set()
        try:
            while chunk := self.conn.recv(65536):
                self.received += chunk
        except OSError:  # closed by the test
            return

    def close(self) -> None:
        if self.conn:
            # shutdown sends FIN now; on Linux a bare close() waits for the recv() thread.
            self.conn.shutdown(socket.SHUT_RDWR)
            self.conn.close()
        self.server.close()


def test_tcp_loopback_send_and_framed_receive():
    tak = _TakServer()
    transport = TcpTransport(CotEndpoint("tcp", LOOPBACK, tak.port))
    try:
        transport.send(event_xml(uid="out").encode())
        assert tak.ready.wait(WAIT_SEC)
        one, two = event_xml(uid="in-1").encode(), event_xml(uid="in-2").encode()
        tak.conn.sendall(one + two[:30])
        first = _receive_until(transport, 1)
        tak.conn.sendall(two[30:])
        assert first + _receive_until(transport, 1) == (one, two)
        deadline = time.monotonic() + WAIT_SEC
        while b"out" not in tak.received and time.monotonic() < deadline:
            time.sleep(0.01)
        assert b'uid="out"' in tak.received
    finally:
        transport.close()
        tak.close()


def test_tcp_server_hangup_drops_the_connection():
    tak = _TakServer()
    transport = TcpTransport(CotEndpoint("tcp", LOOPBACK, tak.port))
    transport.send(b"<event/>")
    assert tak.ready.wait(WAIT_SEC)
    tak.close()
    assert _receive_until(transport, 1, wait_sec=0.3) == ()
    with pytest.raises(CotTransportError, match="retrying"):  # it noticed, and backs off
        transport.send(b"x")
    transport.close()


def test_tcp_unreachable_server_backs_off_before_retrying():
    now = [100.0]
    attempts = []

    def refuse(address, timeout):
        attempts.append(address)
        raise ConnectionRefusedError("refused")

    transport = TcpTransport(CotEndpoint("tcp", "tak", 8087), clock=lambda: now[0], connect=refuse)
    with pytest.raises(CotTransportError, match="Could not connect"):
        transport.send(b"x")
    with pytest.raises(CotTransportError, match="unreachable; retrying"):
        transport.send(b"x")
    now[0] += RECONNECT_AFTER_SEC
    with pytest.raises(CotTransportError, match="Could not connect"):
        transport.send(b"x")
    assert attempts == [("tak", 8087), ("tak", 8087)]
    assert transport.receive() == ()


def test_tcp_send_failure_drops_connection():
    class Broken:
        def settimeout(self, _):
            pass

        def sendall(self, _):
            raise BrokenPipeError("pipe")

        def close(self):
            pass

    transport = TcpTransport(CotEndpoint("tcp", "tak", 8087), connect=lambda a, t: Broken())
    with pytest.raises(CotTransportError, match="Lost the TAK server"):
        transport.send(b"x")
    with pytest.raises(CotTransportError, match="retrying"):
        transport.send(b"x")


def test_open_transport_picks_tcp():
    assert isinstance(open_transport(CotEndpoint("tcp", "tak", 8087)), TcpTransport)
