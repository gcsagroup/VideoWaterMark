"""Payload-only bit scoring; a failed packet does not erase model predictions."""
import numpy as np
from reedsolo import ReedSolomonError


def measure(logits, expected_bits, protocol):
    predicted = np.packbits(np.asarray(logits)>0).tobytes()
    data = predicted[6:44]
    ecc_applied = False
    try:
        corrected,_,_ = protocol.rs.decode(predicted)
        data = bytes(corrected)[6:44]
        ecc_applied = True
    except ReedSolomonError:
        pass
    received = np.unpackbits(np.frombuffer(data,dtype=np.uint8))[:len(expected_bits)]
    expected = np.fromiter((int(x) for x in expected_bits),dtype=np.uint8)
    errors = int(np.count_nonzero(received != expected))
    return {"payload_bits":len(expected_bits),"payload_bit_errors":errors,
            "payload_bit_accuracy":1-errors/len(expected_bits) if expected_bits else None,
            "ecc_applied":ecc_applied}


def combine(rows):
    count = sum(r.get("payload_bits",0) for r in rows)
    errors = sum(r.get("payload_bit_errors",0) for r in rows)
    return {"payload_bits":count,"payload_bit_errors":errors,
            "payload_bit_accuracy":1-errors/count if count else None}
