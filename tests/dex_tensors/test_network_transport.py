"""Round trips of ``network_transport`` over real loopback TCP sockets, in both bind directions."""

import io
import re
import threading
import time
from collections.abc import Iterator

import pytest
import torch
import zmq
from dex_tensors.network_transport import (
    DTYPE_TO_ENUM,
    NetworkTensorBuffer,
    ZeroMQPubSender,
    ZeroMQPullReceiver,
    ZeroMQPushSender,
    ZeroMQSubReceiver,
    ZeroMQTransport,
    deserialize_tensor,
    serialize_dict,
    serialize_tensor,
)

from tests.ports import bindable, free_ports

HOST = "127.0.0.1"
DEADLINE_S = 10.0
# far beyond a bounded read, far below a CI job timeout
PRODUCER_DEADLINE_S = 3.0
# the scalar mode flag, a palm pose, a hand target and a collision frame
SHAPES = [(), (1, 6), (1, 16), (37, 10)]
# fresh streams whose consumer binds; a bound conflated SUB lost about one in a hundred
FRESH_STREAMS = 400
FRESH_DEADLINE_S = 0.5
FRESH_POLL_S = 0.002


def _sample(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, generator=generator).bool()
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, generator=generator, dtype=dtype)
    if dtype.is_floating_point:
        return torch.randn(shape, generator=generator, dtype=dtype)
    return torch.randint(-(2**30), 2**30, shape, generator=generator, dtype=dtype)


@pytest.fixture
def buffers() -> Iterator[list[NetworkTensorBuffer]]:
    """Buffers a test opens; closed after it."""
    opened: list[NetworkTensorBuffer] = []
    yield opened
    for buffer in opened:
        buffer.close()


def _pair(
    opened: list[NetworkTensorBuffer],
    sent: tuple[tuple[int, ...], torch.dtype],
    declared: tuple[tuple[int, ...], torch.dtype],
    *,
    producer_binds: bool,
) -> tuple[NetworkTensorBuffer, NetworkTensorBuffer]:
    """A producer of ``sent`` (shape, dtype) and a consumer declaring ``declared``."""
    (port,) = free_ports(1)
    producer = NetworkTensorBuffer(
        "stream", *sent, is_producer=True, bind=producer_binds, host=HOST, port=port
    )
    consumer = NetworkTensorBuffer(
        "stream", *declared, is_producer=False, bind=not producer_binds, host=HOST, port=port
    )
    opened += [producer, consumer]
    return producer, consumer


def _deliver(
    producer: NetworkTensorBuffer,
    consumer: NetworkTensorBuffer,
    value: torch.Tensor | dict[str, torch.Tensor],
) -> torch.Tensor:
    """Publish ``value`` until a tensor consumer reads a message: a sender drops what it sends
    before its receiver has joined. A dict ``value`` is only ever refused on its way in."""
    return _deliver_within(producer, consumer, value, DEADLINE_S, poll_s=0.02)


def _deliver_within(
    producer: NetworkTensorBuffer,
    consumer: NetworkTensorBuffer,
    value: torch.Tensor | dict[str, torch.Tensor],
    deadline_s: float,
    *,
    poll_s: float,
) -> torch.Tensor:
    """``_deliver`` with its own deadline, waiting ``poll_s`` for each publish to arrive."""
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        producer.publish(value, time.time())
        _, data, _ = consumer.consumer_acquire(timeout=poll_s)
        if data is not None:
            return data.clone()
    raise AssertionError("the stream delivered nothing")


@pytest.mark.parametrize("producer_binds", [True, False], ids=["producer-binds", "consumer-binds"])
@pytest.mark.parametrize("dtype", list(DTYPE_TO_ENUM), ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_buffer_round_trip(
    buffers: list[NetworkTensorBuffer],
    shape: tuple[int, ...],
    dtype: torch.dtype,
    producer_binds: bool,
) -> None:
    spec = (shape, dtype)
    producer, consumer = _pair(buffers, spec, spec, producer_binds=producer_binds)
    value = _sample(shape, dtype)
    received = _deliver(producer, consumer, value)
    assert received.dtype == dtype
    assert torch.equal(received, value)


def test_a_bound_consumer_hears_every_fresh_producer() -> None:
    """Each of many fresh streams delivers once its consumer has bound, as the robot binds its
    command streams before a client connects."""
    spec = ((1, 6), torch.float32)
    silent = []
    for stream in range(FRESH_STREAMS):
        opened: list[NetworkTensorBuffer] = []
        try:
            producer, consumer = _pair(opened, spec, spec, producer_binds=False)
            consumer.open()
            try:
                _deliver_within(
                    producer, consumer, torch.ones(spec[0]), FRESH_DEADLINE_S, poll_s=FRESH_POLL_S
                )
            except AssertionError:
                silent.append(stream)
        finally:
            for buffer in opened:
                buffer.close()
    assert silent == []


def test_a_message_sent_before_the_consumer_binds_never_arrives(
    buffers: list[NetworkTensorBuffer],
) -> None:
    """A connecting producer drops what it sends while nothing is bound, so a late consumer
    never reads a value from before it joined."""
    spec = ((1, 6), torch.float32)
    producer, consumer = _pair(buffers, spec, spec, producer_binds=False)
    producer.publish(torch.zeros(spec[0]), time.time())
    consumer.open()
    # well past ZeroMQ's 100 ms reconnect interval: a queued message would have arrived
    time.sleep(0.5)
    assert consumer.consumer_acquire(timeout=0.2) == (None, None, None)
    assert torch.all(_deliver(producer, consumer, torch.ones(spec[0])) == 1.0)


@pytest.mark.parametrize("producer_binds", [True, False], ids=["producer-binds", "consumer-binds"])
def test_paused_consumer_reads_the_newest_message(
    buffers: list[NetworkTensorBuffer], producer_binds: bool
) -> None:
    """A backlog larger than the socket buffers builds up while the consumer is away; the
    message published after it is the one the consumer reads, not the oldest one it missed."""
    spec = ((512, 1024), torch.float32)
    producer, consumer = _pair(buffers, spec, spec, producer_binds=producer_binds)
    _deliver(producer, consumer, torch.zeros(spec[0]))
    for step in range(1, 21):
        producer.publish(torch.full(spec[0], float(step)), time.time())
    time.sleep(0.2)
    producer.publish(torch.full(spec[0], 100.0), time.time())
    time.sleep(0.2)
    _, data, _ = consumer.consumer_acquire(timeout=1.0)
    assert data is not None and torch.all(data == 100.0)


@pytest.mark.parametrize("producer_binds", [True, False], ids=["producer-binds", "consumer-binds"])
def test_consumer_returns_under_a_continuous_producer(
    buffers: list[NetworkTensorBuffer], producer_binds: bool
) -> None:
    """A producer that never pauses cannot hold a read open, and reads never go back in time.

    The producer stops at its own deadline, so a read that drains until the stream pauses
    returns late and fails instead of hanging the run."""
    spec = ((1, 6), torch.float32)
    producer, consumer = _pair(buffers, spec, spec, producer_binds=producer_binds)
    _deliver(producer, consumer, torch.zeros(1, 6))
    stop = threading.Event()
    deadline = time.monotonic() + PRODUCER_DEADLINE_S

    def publish_until_stopped() -> None:
        step = 0
        while not stop.is_set() and time.monotonic() < deadline:
            step += 1
            producer.publish(torch.full((1, 6), float(step)), time.time())

    publisher = threading.Thread(target=publish_until_stopped)
    publisher.start()
    try:
        last = 0.0
        for _ in range(20):
            began = time.monotonic()
            _, data, _ = consumer.consumer_acquire(timeout=1.0)
            assert time.monotonic() - began < 0.5
            assert data is not None and data[0, 0].item() >= last
            last = data[0, 0].item()
    finally:
        stop.set()
        publisher.join()


@pytest.mark.parametrize(
    ("sent", "declared"),
    [
        (((1, 5), torch.float32), ((1, 6), torch.float32)),
        # copy_ would broadcast this one
        (((1,), torch.float32), ((1, 6), torch.float32)),
        # and cast this one
        (((1, 6), torch.float64), ((1, 6), torch.float32)),
    ],
    ids=["shape", "broadcastable-shape", "dtype"],
)
def test_consumer_refuses_a_message_unlike_its_declaration(
    buffers: list[NetworkTensorBuffer],
    sent: tuple[tuple[int, ...], torch.dtype],
    declared: tuple[tuple[int, ...], torch.dtype],
) -> None:
    (sent_shape, sent_dtype), (declared_shape, declared_dtype) = sent, declared
    producer, consumer = _pair(buffers, sent, declared, producer_binds=True)
    with pytest.raises(ValueError) as refusal:
        _deliver(producer, consumer, torch.ones(sent_shape, dtype=sent_dtype))
    message = str(refusal.value)
    assert str(sent_shape) in message and str(declared_shape) in message
    assert str(sent_dtype) in message and str(declared_dtype) in message


def test_open_binds_in_the_calling_process(buffers: list[NetworkTensorBuffer]) -> None:
    """A port taken by another buffer fails at ``open``, not at the first message."""
    (port,) = free_ports(1)
    first = NetworkTensorBuffer(
        "first", (1,), torch.float32, is_producer=False, bind=True, host=HOST, port=port
    )
    second = NetworkTensorBuffer(
        "second", (1,), torch.float32, is_producer=True, bind=True, host=HOST, port=port
    )
    buffers += [first, second]
    first.open()
    with pytest.raises(zmq.ZMQError) as refusal:
        second.open()
    assert refusal.value.errno == zmq.EADDRINUSE


@pytest.mark.parametrize("is_producer", [True, False], ids=["pub", "pull"])
def test_a_failed_open_leaves_the_buffer_closed_for_a_retry(
    buffers: list[NetworkTensorBuffer], is_producer: bool
) -> None:
    """A bind refused at ``open`` binds on the next ``open`` once the port is free."""
    (port,) = free_ports(1)
    taken = NetworkTensorBuffer(
        "taken", (1,), torch.float32, is_producer=False, bind=True, host=HOST, port=port
    )
    retried = NetworkTensorBuffer(
        "retried", (1,), torch.float32, is_producer=is_producer, bind=True, host=HOST, port=port
    )
    buffers += [taken, retried]
    taken.open()
    with pytest.raises(zmq.ZMQError):
        retried.open()
    taken.close()
    retried.open()
    assert not bindable([port], HOST)


@pytest.mark.parametrize("endpoint", [ZeroMQPubSender, ZeroMQPullReceiver], ids=["pub", "pull"])
def test_a_failed_bind_leaves_the_endpoint_closed_for_a_retry(
    buffers: list[NetworkTensorBuffer], endpoint: type[ZeroMQPubSender | ZeroMQPullReceiver]
) -> None:
    (port,) = free_ports(1)
    taken = NetworkTensorBuffer(
        "taken", (1,), torch.float32, is_producer=False, bind=True, host=HOST, port=port
    )
    buffers.append(taken)
    taken.open()
    transport = ZeroMQTransport()
    retried = endpoint(HOST, port, transport.context)
    try:
        with pytest.raises(zmq.ZMQError):
            retried.open()
        assert retried.socket is None
        taken.close()
        retried.open()
        assert not bindable([port], HOST)
    finally:
        retried.close()
        transport.close()


def _raw_refusal(buffers: list[NetworkTensorBuffer], data: bytes) -> ValueError:
    """The refusal a ``(1, 6)`` float32 consumer raises for raw ``data``, sent until it lands."""
    (port,) = free_ports(1)
    consumer = NetworkTensorBuffer(
        "stream", (1, 6), torch.float32, is_producer=False, bind=False, host=HOST, port=port
    )
    buffers.append(consumer)
    transport = ZeroMQTransport()
    sender = ZeroMQPubSender(HOST, port, transport.context)
    try:
        deadline = time.monotonic() + DEADLINE_S
        while time.monotonic() < deadline:
            sender.send(data)
            try:
                consumer.consumer_acquire(timeout=0.02)
            except ValueError as refusal:
                return refusal
    finally:
        sender.close()
        transport.close()
    raise AssertionError("the consumer refused nothing")


def test_tensor_buffer_refuses_a_dict_message(buffers: list[NetworkTensorBuffer]) -> None:
    refusal = _raw_refusal(buffers, serialize_dict({"a": torch.ones(1)}, 0.0))
    assert str(refusal) == "'stream' is a tensor buffer; received dict"


def test_buffer_refuses_a_torch_save_message(buffers: list[NetworkTensorBuffer]) -> None:
    """A message in the retired ``torch.save`` format fails loud instead of being dropped."""
    saved = io.BytesIO()
    torch.save(torch.ones(1, 6), saved)
    assert "Unknown message marker 0x50" in str(_raw_refusal(buffers, saved.getvalue()))


def _dict_buffer(
    spec: dict[str, tuple[tuple[int, ...], torch.dtype]], is_producer: bool, port: int
) -> NetworkTensorBuffer:
    return NetworkTensorBuffer(
        "frame",
        (1,),
        torch.float32,
        is_producer=is_producer,
        bind=is_producer,
        host=HOST,
        port=port,
        is_dict=True,
        dict_spec=spec,
    )


DICT_SPEC = {"q": ((1, 6), torch.float32), "flag": ((1,), torch.bool)}


def test_dict_buffer_refuses_an_entry_unlike_its_spec(buffers: list[NetworkTensorBuffer]) -> None:
    (port,) = free_ports(1)
    sent_spec = {**DICT_SPEC, "q": ((1, 7), torch.float32)}
    producer = _dict_buffer(sent_spec, True, port)
    consumer = _dict_buffer(DICT_SPEC, False, port)
    buffers += [producer, consumer]
    frame = {"q": torch.ones(1, 7), "flag": torch.ones(1, dtype=torch.bool)}
    with pytest.raises(ValueError, match=r"'frame\['q'\]' received shape \(1, 7\)"):
        _deliver(producer, consumer, frame)


def test_dict_buffer_refuses_a_frame_missing_a_declared_entry(
    buffers: list[NetworkTensorBuffer],
) -> None:
    (port,) = free_ports(1)
    sent_spec = {"q": DICT_SPEC["q"]}
    producer = _dict_buffer(sent_spec, True, port)
    consumer = _dict_buffer(DICT_SPEC, False, port)
    buffers += [producer, consumer]
    frame = {"q": torch.ones(1, 6)}
    with pytest.raises(
        ValueError,
        match=re.escape("'frame' received entries ['q']; it lacks declared ['flag']"),
    ):
        _deliver(producer, consumer, frame)


def test_dict_buffer_takes_an_undeclared_entry_as_it_arrives(
    buffers: list[NetworkTensorBuffer],
) -> None:
    """A consumer declares what every frame carries; an entry only some producers send arrives
    on top of it."""
    (port,) = free_ports(1)
    sent_spec = {**DICT_SPEC, "extra": ((1, 3), torch.float32)}
    producer = _dict_buffer(sent_spec, True, port)
    consumer = _dict_buffer(DICT_SPEC, False, port)
    buffers += [producer, consumer]
    frame = {key: torch.ones(shape, dtype=dtype) for key, (shape, dtype) in sent_spec.items()}
    deadline = time.monotonic() + DEADLINE_S
    received = None
    while received is None and time.monotonic() < deadline:
        producer.publish(frame, time.time())
        _, received, _ = consumer.consumer_acquire(timeout=0.02)
    assert received is not None, "the stream delivered nothing"
    assert set(received) == set(sent_spec)
    torch.testing.assert_close(received["extra"], frame["extra"])


def test_producer_publishes_a_tensor_that_requires_grad(
    buffers: list[NetworkTensorBuffer],
) -> None:
    spec = ((1, 6), torch.float32)
    producer, consumer = _pair(buffers, spec, spec, producer_binds=True)
    value = torch.ones(1, 6, requires_grad=True)
    torch.testing.assert_close(_deliver(producer, consumer, value), value.detach())


@pytest.mark.parametrize(
    "value",
    [
        torch.ones(1, 5),
        # copy_ would broadcast this one
        torch.ones(1),
        # and cast this one
        torch.ones(1, 6, dtype=torch.float64),
    ],
    ids=["shape", "broadcastable-shape", "dtype"],
)
def test_producer_refuses_a_tensor_unlike_its_declaration(
    buffers: list[NetworkTensorBuffer], value: torch.Tensor
) -> None:
    """A refused publish raises naming both specs and sends nothing."""
    spec = ((1, 6), torch.float32)
    producer, consumer = _pair(buffers, spec, spec, producer_binds=True)
    _deliver(producer, consumer, torch.zeros(1, 6))
    with pytest.raises(ValueError) as refusal:
        producer.publish(value, time.time())
    assert str(refusal.value) == (
        f"'stream' publishes shape {tuple(value.shape)} and dtype {value.dtype}; "
        "it is declared shape (1, 6) and dtype torch.float32"
    )
    assert consumer.consumer_acquire(timeout=0.2) == (None, None, None)


@pytest.mark.parametrize(
    ("value", "refusal"),
    [
        (
            {"q": torch.ones(1, 6)},
            r"'frame' publishes entries \['q'\]; it declares \['flag', 'q'\]",
        ),
        (
            {"q": torch.ones(1, 6), "flag": torch.ones(1)},
            r"'frame\['flag'\]' publishes shape \(1,\) and dtype torch.float32; "
            r"it is declared shape \(1,\) and dtype torch.bool",
        ),
        (torch.ones(1, 6), "'frame' is a dict buffer; publishing Tensor"),
    ],
    ids=["missing-entry", "entry-dtype", "tensor-for-dict"],
)
def test_dict_producer_refuses_a_frame_unlike_its_spec(
    buffers: list[NetworkTensorBuffer],
    value: torch.Tensor | dict[str, torch.Tensor],
    refusal: str,
) -> None:
    (port,) = free_ports(1)
    producer = _dict_buffer(DICT_SPEC, True, port)
    buffers.append(producer)
    with pytest.raises(ValueError, match=refusal):
        producer.publish(value, time.time())


def test_tensor_producer_refuses_a_dict(buffers: list[NetworkTensorBuffer]) -> None:
    spec = ((1, 6), torch.float32)
    producer, _ = _pair(buffers, spec, spec, producer_binds=True)
    with pytest.raises(ValueError, match="'stream' is a tensor buffer; publishing dict"):
        producer.publish({"q": torch.ones(1, 6)}, time.time())


@pytest.mark.parametrize(
    ("sender_type", "receiver_type"),
    [(ZeroMQPubSender, ZeroMQSubReceiver), (ZeroMQPushSender, ZeroMQPullReceiver)],
    ids=["pub-sub", "push-pull"],
)
def test_socket_pair_carries_a_self_describing_tensor(
    sender_type: type[ZeroMQPubSender | ZeroMQPushSender],
    receiver_type: type[ZeroMQSubReceiver | ZeroMQPullReceiver],
) -> None:
    """The raw message path: the receiver learns shape and dtype from the message."""
    (port,) = free_ports(1)
    transport = ZeroMQTransport()
    sender = sender_type(HOST, port, transport.context)
    receiver = receiver_type(HOST, port, transport.context)
    value = _sample((37, 10), torch.float32)
    try:
        deadline = time.monotonic() + DEADLINE_S
        data = None
        while data is None:
            assert time.monotonic() < deadline, "the socket pair delivered nothing"
            sender.send(serialize_tensor(value, 1.5))
            data = receiver.receive(timeout_ms=20)
        received, timestamp = deserialize_tensor(data)
        assert torch.equal(received, value)
        assert timestamp == 1.5
    finally:
        sender.close()
        receiver.close()
        transport.close()
