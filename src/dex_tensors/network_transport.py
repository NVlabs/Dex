"""Network transport for cross-process tensor passing over ZeroMQ, latest value wins."""

import numpy as np
import struct
import time
import torch
from abc import ABC, abstractmethod
from typing import Optional, Tuple
from enum import IntEnum

try:
    import zmq
except ImportError:
    zmq = None


class TensorDtype(IntEnum):
    """Enum for tensor dtypes (for serialization)."""

    FLOAT32 = 0
    FLOAT64 = 1
    INT32 = 2
    INT64 = 3
    UINT8 = 4
    BOOL = 5


# Mapping between torch dtypes and our enum
DTYPE_TO_ENUM = {
    torch.float32: TensorDtype.FLOAT32,
    torch.float64: TensorDtype.FLOAT64,
    torch.int32: TensorDtype.INT32,
    torch.int64: TensorDtype.INT64,
    torch.uint8: TensorDtype.UINT8,
    torch.bool: TensorDtype.BOOL,
}

ENUM_TO_DTYPE = {v: k for k, v in DTYPE_TO_ENUM.items()}

# Mapping to numpy dtypes for serialization
TORCH_TO_NUMPY = {
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.uint8: np.uint8,
    torch.bool: np.bool_,
}


# Marker bytes to distinguish plain tensor vs dict messages
_TENSOR_MARKER = 0x00
_DICT_MARKER = 0x01


def serialize_tensor(tensor: torch.Tensor, timestamp: float) -> bytes:
    """Serialize a torch tensor to raw bytes.

    Format: [1 byte: marker=0x00][1 byte: dtype][1 byte: ndim][ndim*4 bytes: shape][8 bytes: timestamp][N bytes: data]

    Args:
        tensor: Torch tensor to serialize
        timestamp: Timestamp to embed in serialized data

    Returns:
        Serialized bytes
    """
    # Convert to numpy for zero-copy serialization
    np_array = tensor.detach().cpu().numpy()

    # Get dtype enum
    dtype_enum = DTYPE_TO_ENUM.get(tensor.dtype)
    if dtype_enum is None:
        raise ValueError(f"Unsupported dtype: {tensor.dtype}")

    # Build header (with tensor marker)
    ndim = np_array.ndim
    shape_bytes = struct.pack(f"{ndim}I", *np_array.shape)
    header = (
        struct.pack("BBB", _TENSOR_MARKER, dtype_enum, ndim)
        + shape_bytes
        + struct.pack("d", timestamp)
    )

    # Combine header and data
    data_bytes = np_array.tobytes()
    return header + data_bytes


def serialize_dict(tensor_dict: dict, timestamp: float) -> bytes:
    """Serialize a Dict[str, Tensor] to raw bytes.

    Format:
        [1 byte: marker=0x01]
        [4 bytes: num_entries]
        [8 bytes: timestamp]
        For each entry:
            [4 bytes: key_length][key_bytes]
            [1 byte: dtype][1 byte: ndim][ndim*4 bytes: shape][N bytes: tensor_data]

    Args:
        tensor_dict: Dict mapping string keys to torch tensors
        timestamp: Timestamp to embed in serialized data

    Returns:
        Serialized bytes
    """
    parts = []
    # Header: marker + num_entries + timestamp
    parts.append(struct.pack("B", _DICT_MARKER))
    parts.append(struct.pack("I", len(tensor_dict)))
    parts.append(struct.pack("d", timestamp))

    # Entries in sorted key order for deterministic serialization
    for key in sorted(tensor_dict.keys()):
        tensor = tensor_dict[key]
        np_array = tensor.detach().cpu().numpy()

        dtype_enum = DTYPE_TO_ENUM.get(tensor.dtype)
        if dtype_enum is None:
            raise ValueError(f"Unsupported dtype for dict entry '{key}': {tensor.dtype}")

        # Key
        key_bytes = key.encode("utf-8")
        parts.append(struct.pack("I", len(key_bytes)))
        parts.append(key_bytes)

        # Tensor: dtype + ndim + shape + data
        ndim = np_array.ndim
        shape_bytes = struct.pack(f"{ndim}I", *np_array.shape)
        parts.append(struct.pack("BB", dtype_enum, ndim))
        parts.append(shape_bytes)
        parts.append(np_array.tobytes())

    return b"".join(parts)


def deserialize_tensor(data: bytes) -> Tuple[torch.Tensor, float]:
    """Deserialize raw bytes to a torch tensor.

    Args:
        data: Serialized bytes (must start with _TENSOR_MARKER)

    Returns:
        (tensor, timestamp) tuple
    """
    marker = data[0]
    if marker == _TENSOR_MARKER:
        return _deserialize_tensor_from(data, offset=1)
    elif marker == _DICT_MARKER:
        raise ValueError(
            "Data contains a serialized dict, not a tensor. Use deserialize_message() instead."
        )
    else:
        raise ValueError(f"Unknown message marker 0x{marker:02x}")


def deserialize_dict(data: bytes) -> Tuple[dict, float]:
    """Deserialize raw bytes to a Dict[str, Tensor].

    Args:
        data: Serialized bytes (must start with _DICT_MARKER)

    Returns:
        (dict, timestamp) tuple
    """
    offset = 0
    marker = data[offset]
    offset += 1
    if marker != _DICT_MARKER:
        raise ValueError(f"Expected dict marker 0x{_DICT_MARKER:02x}, got 0x{marker:02x}")

    num_entries = struct.unpack("I", data[offset : offset + 4])[0]
    offset += 4
    timestamp = struct.unpack("d", data[offset : offset + 8])[0]
    offset += 8

    result = {}
    for _ in range(num_entries):
        # Key
        key_length = struct.unpack("I", data[offset : offset + 4])[0]
        offset += 4
        key = data[offset : offset + key_length].decode("utf-8")
        offset += key_length

        # Tensor: dtype + ndim + shape + data
        dtype_enum = data[offset]
        ndim = data[offset + 1]
        offset += 2

        shape = struct.unpack(f"{ndim}I", data[offset : offset + ndim * 4])
        offset += ndim * 4

        torch_dtype = ENUM_TO_DTYPE[dtype_enum]
        numpy_dtype = TORCH_TO_NUMPY[torch_dtype]

        # Calculate data size
        num_elements = 1
        for s in shape:
            num_elements *= s
        element_size = np.dtype(numpy_dtype).itemsize
        data_size = num_elements * element_size

        np_array = np.frombuffer(data[offset : offset + data_size], dtype=numpy_dtype).reshape(
            shape
        )
        result[key] = torch.from_numpy(np_array.copy())
        offset += data_size

    return result, timestamp


def deserialize_message(data: bytes):
    """Deserialize a message that could be either a tensor or a dict.

    Args:
        data: Serialized bytes

    Returns:
        (value, timestamp) where value is either a Tensor or Dict[str, Tensor]
    """
    marker = data[0]
    if marker == _DICT_MARKER:
        return deserialize_dict(data)
    elif marker == _TENSOR_MARKER:
        return _deserialize_tensor_from(data, offset=1)
    else:
        raise ValueError(f"Unknown message marker 0x{marker:02x}")


def _deserialize_tensor_from(data: bytes, offset: int) -> Tuple[torch.Tensor, float]:
    """Internal: deserialize a tensor starting at the given offset.

    Args:
        data: Raw bytes
        offset: Starting offset (after the marker byte)

    Returns:
        (tensor, timestamp) tuple
    """
    dtype_enum = data[offset]
    ndim = data[offset + 1]
    offset += 2

    shape = struct.unpack(f"{ndim}I", data[offset : offset + ndim * 4])
    offset += ndim * 4

    timestamp = struct.unpack("d", data[offset : offset + 8])[0]
    offset += 8

    torch_dtype = ENUM_TO_DTYPE[dtype_enum]
    numpy_dtype = TORCH_TO_NUMPY[torch_dtype]

    np_array = np.frombuffer(data[offset:], dtype=numpy_dtype).reshape(shape)
    tensor = torch.from_numpy(np_array.copy())

    return tensor, timestamp


class NetworkSender(ABC):
    """Abstract base class for network senders."""

    @abstractmethod
    def send(self, data: bytes) -> bool:
        """Send data over the network.

        Args:
            data: Bytes to send

        Returns:
            True if send succeeded, False otherwise
        """
        pass

    @abstractmethod
    def close(self):
        """Close the sender."""
        pass


class NetworkReceiver(ABC):
    """Abstract base class for network receivers."""

    @abstractmethod
    def receive(self, timeout_ms: int = 1000) -> Optional[bytes]:
        """Receive data from the network.

        Args:
            timeout_ms: Timeout in milliseconds

        Returns:
            Received bytes, or None if timeout
        """
        pass

    @abstractmethod
    def close(self):
        """Close the receiver."""
        pass


class _ZeroMQEndpoint:
    """One socket; ``open`` creates it and binds or connects it."""

    def __init__(self, host: str, port: int, context: "zmq.Context"):
        if zmq is None:
            raise ImportError("pyzmq is required for ZeroMQ transport.")
        self.host = host
        self.port = port
        self.context = context
        self.socket = None

    @abstractmethod
    def _new_socket(self) -> "zmq.Socket":
        """A socket of this endpoint's type."""

    @abstractmethod
    def _attach(self, socket: "zmq.Socket") -> None:
        """Set ``socket``'s options and bind or connect it."""

    def open(self) -> None:
        """Create the socket and bind or connect it; a no-op once open. A failed bind or
        connect closes the socket, so the endpoint stays closed and a later ``open`` retries."""
        if self.socket is not None:
            return
        socket = self._new_socket()
        try:
            self._attach(socket)
        except BaseException:
            socket.close(linger=0)
            raise
        self.socket = socket

    def close(self):
        if self.socket is not None:
            self.socket.close()
            self.socket = None


class _ZeroMQSender(_ZeroMQEndpoint, NetworkSender):
    """A fire-and-forget sender on one socket."""

    def send(self, data: bytes) -> bool:
        self.open()
        try:
            self.socket.send(data, flags=zmq.DONTWAIT)
            return True
        except zmq.Again:
            return False


class ZeroMQPubSender(_ZeroMQSender):
    """ZeroMQ PUB socket sender: binds ``host:port``; any number of SUB receivers connect."""

    def _new_socket(self) -> "zmq.Socket":
        return self.context.socket(zmq.PUB)

    def _attach(self, socket: "zmq.Socket") -> None:
        socket.setsockopt(zmq.SNDHWM, 1)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(f"tcp://{self.host}:{self.port}")
        time.sleep(0.01)


class ZeroMQPushSender(_ZeroMQSender):
    """ZeroMQ PUSH socket sender: connects to the PULL receiver bound at ``host:port``."""

    def _new_socket(self) -> "zmq.Socket":
        return self.context.socket(zmq.PUSH)

    def _attach(self, socket: "zmq.Socket") -> None:
        socket.setsockopt(zmq.SNDHWM, 1)
        socket.setsockopt(zmq.LINGER, 0)
        # Queue only to a completed connection, so a message sent before the receiver
        # is up is dropped, as a PUB drops it, instead of arriving late.
        socket.setsockopt(zmq.IMMEDIATE, 1)
        socket.connect(f"tcp://{self.host}:{self.port}")


class _ZeroMQReceiver(_ZeroMQEndpoint, NetworkReceiver):
    """A conflated receiver on one socket.

    CONFLATE keeps only the newest single-frame message of each connected peer; a
    one-message RCVHWM would instead hold the oldest and drop what arrives while the reader
    is away. It must be set before bind/connect.
    """

    def receive(self, timeout_ms: int = 1000) -> Optional[bytes]:
        """Receive the newest message, or None if none arrives within ``timeout_ms``."""
        self.open()
        if not self.socket.poll(timeout_ms):
            return None
        return self.socket.recv()


class ZeroMQSubReceiver(_ZeroMQReceiver):
    """ZeroMQ SUB socket receiver (subscribes to all): connects to the PUB bound at ``host:port``.

    A SUB never binds: a bound conflated SUB loses its subscription on about one connection
    in a hundred (libzmq 4.3.5), and its stream then never delivers.
    """

    def _new_socket(self) -> "zmq.Socket":
        return self.context.socket(zmq.SUB)

    def _attach(self, socket: "zmq.Socket") -> None:
        socket.setsockopt(zmq.CONFLATE, 1)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")  # subscribe to all
        socket.connect(f"tcp://{self.host}:{self.port}")


class ZeroMQPullReceiver(_ZeroMQReceiver):
    """ZeroMQ PULL socket receiver: binds ``host:port``; PUSH senders connect.

    CONFLATE is per connected sender, and PULL queues fairly across senders, so the newest
    message is the stream's only while one sender connects.
    """

    def _new_socket(self) -> "zmq.Socket":
        return self.context.socket(zmq.PULL)

    def _attach(self, socket: "zmq.Socket") -> None:
        socket.setsockopt(zmq.CONFLATE, 1)
        socket.bind(f"tcp://{self.host}:{self.port}")


class ZeroMQTransport:
    """ZeroMQ context owner for the sockets of one buffer."""

    def __init__(self):
        """Create a ZeroMQ transport."""
        if zmq is None:
            raise ImportError(
                "pyzmq is required for ZeroMQ transport. Install with: pip install pyzmq"
            )
        self.context = zmq.Context()

    def close(self):
        """Close the ZeroMQ context."""
        if self.context is not None:
            self.context.term()


class NetworkTensorBuffer:
    """Latest-value tensor buffer between processes over ZeroMQ.

    Exactly one end of a stream binds ``host:port`` and the other connects to it. A producer
    that binds fans out over PUB/SUB to any number of consumers; a consumer that binds hears
    its one producer over PUSH/PULL. Delivery is fire-and-forget, so a consumer that misses
    messages reads the newest one next.

    Supports both plain tensor and dict-of-tensors outputs. For dict outputs,
    the shape/dtype parameters are ignored; instead, the dict structure is
    serialized/deserialized using the framed dict protocol.
    """

    def __init__(
        self,
        tensor_name: str,
        shape: tuple,
        dtype: torch.dtype,
        *,
        is_producer: bool,
        bind: bool,
        host: str,
        port: int,
        is_dict: bool = False,
        dict_spec: Optional[dict] = None,
    ):
        """Create a network tensor buffer.

        Args:
            tensor_name: Name of the tensor (for debugging)
            shape: Shape of the tensor (ignored for dict outputs)
            dtype: Data type of the tensor (ignored for dict outputs)
            is_producer: True if this is the producer side, False for consumer
            bind: True if this side binds ``host:port``, False if it connects to it; the
                other side of the stream states the opposite.
            host: Network address this side binds or connects to.
            port: Network port
            is_dict: True if this carries a dict-of-tensors output
            dict_spec: For dict outputs, maps entry keys to (shape, dtype) tuples. A producer
                      publishes exactly these entries. A consumer requires them in every
                      message and pre-allocates them; an entry only some producers send is
                      left out and arrives on top of them.
        """
        self.tensor_name = tensor_name
        self.shape = shape
        self.dtype = dtype
        self.is_producer = is_producer
        self.bind = bind
        self.host = host
        self.port = port
        self.is_dict = is_dict
        self.dict_spec = dict_spec or {}

        # Pre-allocate buffers
        if is_dict and dict_spec:
            self._recv_dict_buffer = {
                k: torch.zeros(spec[0], dtype=spec[1]) for k, spec in dict_spec.items()
            }
            self._recv_buffer = None
        else:
            self._recv_buffer = torch.zeros(shape, dtype=dtype)
            self._recv_dict_buffer = None
        self._last_timestamp = 0.0

        # Network connection (lazy initialized per process)
        self._transport = None
        self._sender = None
        self._receiver = None

    def open(self) -> None:
        """Open this end's socket in the calling process, where a bind conflict raises; a no-op
        once open. The first publish or acquire opens it otherwise."""
        if self._transport is None:
            self._transport = ZeroMQTransport()

        context = self._transport.context
        # an endpoint is kept only once open, so a failed open leaves the buffer closed
        if self.is_producer and self._sender is None:
            if self.bind:
                sender = ZeroMQPubSender(self.host, self.port, context)
            else:
                sender = ZeroMQPushSender(self.host, self.port, context)
            sender.open()
            self._sender = sender
        elif not self.is_producer and self._receiver is None:
            if self.bind:
                receiver = ZeroMQPullReceiver(self.host, self.port, context)
            else:
                receiver = ZeroMQSubReceiver(self.host, self.port, context)
            receiver.open()
            self._receiver = receiver

    def publish(self, value: torch.Tensor | dict[str, torch.Tensor], timestamp: float) -> None:
        """Send ``value`` as this stream's newest message, stamped ``timestamp``.

        Every tensor is checked before anything is sent, so a refused message sends nothing.

        Raises:
            ValueError: ``value`` is not this buffer's kind (tensor or dict), a dict's keys
                differ from ``dict_spec``, or a tensor's shape or dtype differs from its
                declaration; both are named.
        """
        self.open()
        if isinstance(value, dict) != self.is_dict:
            kind = "dict" if self.is_dict else "tensor"
            raise ValueError(
                f"'{self.tensor_name}' is a {kind} buffer; publishing {type(value).__name__}"
            )
        if isinstance(value, dict):
            if value.keys() != self.dict_spec.keys():
                raise ValueError(
                    f"'{self.tensor_name}' publishes entries {sorted(value)}; "
                    f"it declares {sorted(self.dict_spec)}"
                )
            for key, tensor in value.items():
                shape, dtype = self.dict_spec[key]
                self._check_spec(f"{self.tensor_name}[{key!r}]", "publishes", tensor, shape, dtype)
            data = serialize_dict(value, timestamp)
        else:
            self._check_spec(self.tensor_name, "publishes", value, self.shape, self.dtype)
            data = serialize_tensor(value, timestamp)
        self._sender.send(data)

    def consumer_acquire(self, timeout: float = 1.0):
        """Get latest ready buffer. Blocks until available.

        Args:
            timeout: Maximum time to wait for data

        Returns:
            For plain tensors: (index, buffer, timestamp) or (None, None, None)
            For dict outputs: (index, dict_buffer, timestamp) or (None, None, None)

        Raises:
            ValueError: the message is not this buffer's kind (tensor or dict), a dict lacks an
                entry of ``dict_spec``, or a tensor differs in shape or dtype from the buffer it
                lands in; both are named.
        """
        self.open()

        timeout_ms = int(timeout * 1000)
        data = self._receiver.receive(timeout_ms)

        if data is None:
            # missing messages are normal (fire-and-forget)
            return None, None, None

        value, timestamp = deserialize_message(data)
        if isinstance(value, dict) != self.is_dict:
            kind = "dict" if self.is_dict else "tensor"
            raise ValueError(
                f"'{self.tensor_name}' is a {kind} buffer; received {type(value).__name__}"
            )
        self._last_timestamp = timestamp

        if self.is_dict:
            # Dict output: copy into pre-allocated recv buffers
            if self._recv_dict_buffer is None:
                self._recv_dict_buffer = {k: v.clone() for k, v in value.items()}
            else:
                missing = self.dict_spec.keys() - value.keys()
                if missing:
                    raise ValueError(
                        f"'{self.tensor_name}' received entries {sorted(value)}; "
                        f"it lacks declared {sorted(missing)}"
                    )
                for k in value:
                    if k in self._recv_dict_buffer:
                        self._copy_checked(
                            f"{self.tensor_name}[{k!r}]", self._recv_dict_buffer[k], value[k]
                        )
                    else:
                        self._recv_dict_buffer[k] = value[k].clone()
            return 0, self._recv_dict_buffer, timestamp
        self._copy_checked(self.tensor_name, self._recv_buffer, value)
        return 0, self._recv_buffer, timestamp

    @classmethod
    def _copy_checked(cls, name: str, buffer: torch.Tensor, value: torch.Tensor) -> None:
        """Copy ``value`` into ``buffer``, refusing what ``copy_`` would broadcast or cast."""
        cls._check_spec(name, "received", value, buffer.shape, buffer.dtype)
        buffer.copy_(value)

    @staticmethod
    def _check_spec(
        name: str, action: str, value: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype
    ) -> None:
        if tuple(value.shape) != tuple(shape) or value.dtype != dtype:
            raise ValueError(
                f"'{name}' {action} shape {tuple(value.shape)} and dtype {value.dtype}; "
                f"it is declared shape {tuple(shape)} and dtype {dtype}"
            )

    def consumer_release(self):
        """Signal done reading. No-op but kept for API consistency."""
        pass

    def close(self):
        """Close network connections."""
        if self._sender is not None:
            self._sender.close()
        if self._receiver is not None:
            self._receiver.close()
        if self._transport is not None:
            self._transport.close()
