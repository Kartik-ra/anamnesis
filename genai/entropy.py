# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Integer arithmetic coder shared by the motion and voice layers (Witten, Neal and Cleary, 1987).

Everything is integer arithmetic, so a stream decodes to exactly the same symbols on any machine as long as both
sides build the same frequency tables."""

TOP, HALF, QUARTER = (1 << 32) - 1, 1 << 31, 1 << 30


class Encoder:
    def __init__(self):
        self.lo, self.hi, self.pending, self.bits = 0, TOP, 0, []

    def _emit(self, b):
        self.bits.append(b)
        if self.pending:
            self.bits.extend([1 - b] * self.pending)
            self.pending = 0

    def encode(self, start, freq, total):
        """Code a symbol that owns [start, start + freq) out of total."""
        assert 0 < freq and start + freq <= total < QUARTER
        span = self.hi - self.lo + 1
        self.hi = self.lo + span * (start + freq) // total - 1
        self.lo = self.lo + span * start // total
        while True:
            if self.hi < HALF:
                self._emit(0)
            elif self.lo >= HALF:
                self._emit(1)
                self.lo -= HALF
                self.hi -= HALF
            elif self.lo >= QUARTER and self.hi < 3 * QUARTER:
                self.pending += 1
                self.lo -= QUARTER
                self.hi -= QUARTER
            else:
                return
            self.lo, self.hi = self.lo * 2, self.hi * 2 + 1

    def uniform(self, value, n):
        self.encode(value, 1, n)

    def finish(self):
        self.pending += 1
        self._emit(0 if self.lo < QUARTER else 1)
        b = self.bits + [0] * (-len(self.bits) % 8)
        return bytes(int(''.join(map(str, b[i:i + 8])), 2) for i in range(0, len(b), 8))


class Decoder:
    def __init__(self, data):
        self.data, self.pos = data, 0
        self.lo, self.hi, self.code = 0, TOP, 0
        for _ in range(32):
            self.code = self.code * 2 + self._bit()

    def _bit(self):
        i, self.pos = self.pos, self.pos + 1
        if i >= 8 * len(self.data):
            if i > 8 * len(self.data) + 64:  # the coder never needs more than its 32-bit window past the end
                raise ValueError('compressed layer is truncated or damaged')
            return 0
        return (self.data[i >> 3] >> (7 - (i & 7))) & 1

    def target(self, total):
        return ((self.code - self.lo + 1) * total - 1) // (self.hi - self.lo + 1)

    def consume(self, start, freq, total):
        span = self.hi - self.lo + 1
        self.hi = self.lo + span * (start + freq) // total - 1
        self.lo = self.lo + span * start // total
        while True:
            if self.hi < HALF:
                pass
            elif self.lo >= HALF:
                self.lo -= HALF
                self.hi -= HALF
                self.code -= HALF
            elif self.lo >= QUARTER and self.hi < 3 * QUARTER:
                self.lo -= QUARTER
                self.hi -= QUARTER
                self.code -= QUARTER
            else:
                return
            self.lo, self.hi, self.code = self.lo * 2, self.hi * 2 + 1, self.code * 2 + self._bit()

    def uniform(self, n):
        v = self.target(n)
        self.consume(v, 1, n)
        return v
