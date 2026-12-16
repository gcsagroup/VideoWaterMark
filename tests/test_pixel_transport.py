import unittest

import numpy as np

from Pipeline.core.engine import MASK, decode_window
from Pipeline.core.protocol import Protocol, reassemble


class PixelTransportTests(unittest.TestCase):
    def test_legacy_and_balanced_packets(self):
        protocol = Protocol()
        for text in ("短", "GCSA-2026" * 8):
            _, _, packets = protocol.pack(text=text)
            for balanced in (False, True):
                received = []
                for raw in packets:
                    data = np.frombuffer(raw, dtype=np.uint8).copy()
                    if balanced:
                        data ^= np.frombuffer(MASK, dtype=np.uint8)
                    data[0] ^= 1
                    logits = np.unpackbits(data).astype(np.float32) * 2 - 1
                    received.append(decode_window(protocol, logits))
                self.assertEqual(reassemble(received)["text"], text)

    def test_negative(self):
        with self.assertRaises(ValueError):
            decode_window(Protocol(), np.zeros(512))
