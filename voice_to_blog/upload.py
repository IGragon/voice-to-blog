"""Bounded, ordered audio transfer over the Streamlit session socket."""

import base64
from dataclasses import dataclass, field

from .pipeline import MAX_AUDIO

CHUNK = 3 * 1024**2


@dataclass
class Upload:
    transfer_id: str
    size: int
    buffer: bytearray = field(default_factory=bytearray, init=False)

    def __post_init__(self):
        if not isinstance(self.transfer_id, str) or not 1 <= len(self.transfer_id) <= 64:
            raise ValueError("Invalid transfer ID")
        if type(self.size) is not int or not 0 < self.size <= MAX_AUDIO:
            raise ValueError("Invalid file size")

    def append(self, transfer_id, offset, content):
        expected = min(CHUNK, self.size - len(self.buffer))
        if transfer_id != self.transfer_id or offset != len(self.buffer) or not expected:
            raise ValueError("Unexpected file part")
        if not isinstance(content, str) or len(content) > 4 * CHUNK // 3:
            raise ValueError("Invalid encoded size")
        block = base64.b64decode(content, validate=True)
        if len(block) != expected:
            raise ValueError("Incomplete file part")
        self.buffer.extend(block)

    @property
    def complete(self):
        return len(self.buffer) == self.size
