"""Contracts between the native tape scheduler and its Python callbacks."""

import json
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from lddecode.utils import FieldInfo, JSONSnapshot
from vhsdecode._pipeline import TapePipeline
from vhsdecode.demodcache import DemodCacheTape


class Source:
    blocklen, blockcut, blockcut_end = 10, 2, 2
    freq_hz = 120
    options = SimpleNamespace(gnrc_afe=False)
    SysParams = {"FPS": 25}

    def __init__(self):
        self.loads = []
        self.calls = []
        self.closed = 0

    def __call__(self, infile, start, length):
        self.loads.append(start)
        return np.arange(start, min(start + length, 40))

    def _close(self):
        self.closed += 1

    def demodblock(self, data, **kwargs):
        self.calls.append(data[0])
        return {"video": np.rec.fromarrays([data[2:-2]], names=["demod"])}


@pytest.mark.parametrize("threads", [0, 1, 3])
def test_cache_overlap_boundary_flush_and_eof(threads):
    rf = Source()
    cache = DemodCacheTape(rf, None, rf, {}, cachesize=3, num_worker_threads=threads)
    try:
        # Exactly one stride includes both boundary blocks and prefetches one.
        result = cache.read(0, 6)
        np.testing.assert_array_equal(result["input"], np.arange(2, 14))
        np.testing.assert_array_equal(result["video"]["demod"], result["input"])
        assert result["audio"] is None
        assert rf.loads == [0, 6, 12]
        result = cache.read(7, 5)
        assert result["startloc"] == 6
        np.testing.assert_array_equal(result["video"]["demod"], np.arange(8, 20))
        cache.flush_demod()
        assert sorted(rf.calls) == [0, 6, 12, 18]
        assert rf.loads == [0, 6, 12, 18]
        cache.read(7, 5, forceredo=True)
        assert rf.loads == [0, 6, 12, 18]
        assert cache.read(36, 1) is None
    finally:
        cache.end()
        cache.end()
    assert rf.closed == 1
    assert sorted(rf.calls) == [0, 6, 6, 12, 12, 18, 18]
    with pytest.raises(RuntimeError, match="closed"):
        cache.read(0, 1)


def test_cache_returns_blocks_in_sample_order():
    rf = Source()
    later = Event()
    demod = rf.demodblock

    def reordered(data, **kwargs):
        if data[0] == 0:
            assert later.wait(5)
        else:
            later.set()
        return demod(data, **kwargs)

    rf.demodblock = reordered
    cache = DemodCacheTape(rf, None, rf, {}, cachesize=2, num_worker_threads=2)
    try:
        result = cache.read(0, 6)
        np.testing.assert_array_equal(result["video"]["demod"], np.arange(2, 14))
        np.testing.assert_array_equal(cache.read(4, 5, getraw=True), np.arange(4, 9))
    finally:
        cache.end()


@pytest.mark.parametrize("threads", [0, 3])
def test_worker_failure_is_not_eof(threads):
    rf = Source()

    def fail(**kwargs):
        raise LookupError("failed demodulation")

    rf.demodblock = fail
    cache = DemodCacheTape(rf, None, rf, {}, num_worker_threads=threads)
    try:
        with pytest.raises(LookupError, match="failed demodulation"):
            cache.read(0, 1)
    finally:
        cache.end()


class Decoder:
    """Small deterministic field source with the same callbacks as VHSDecode."""

    fname_out = "capture"
    lastFieldWritten = second_decode = None
    analog_audio = useAGC = False
    output_lines = 263
    mtf_level = 1

    def __init__(self, fields):
        self.fieldstack = [None, None]
        self.lastvalidfield = {False: None, True: None}
        self.rf = SimpleNamespace(chroma_afc=SimpleNamespace(latchChromaHet=self.latch))
        self.fields = fields
        self.fdoffset = 1
        self.fields_written = 0
        self.fieldinfo = FieldInfo()
        self.output = []
        self.events = []

    def latch(self):
        self.events.append("latch")

    def decodefield(self, start, mtf, previous, init, redo):
        self.events.append((start, redo))
        if start > len(self.fields):
            return None, None
        kind = self.fields[start - 1]
        if kind == "error":
            raise ValueError("field failed")
        return SimpleNamespace(
            valid=kind != "invalid",
            isFirstField=kind != "second",
            needrerun=kind == "retry",
            duplicate=kind == "duplicate",
            prevfield=previous,
            readloc=start,
            downscale=lambda **kwargs: (start, None, None),
        ), 1

    def computeMetrics(self, *args, **kwargs):
        pass

    def buildmetadata(self, field):
        return {"location": field.readloc}, field.duplicate, True

    def writeout(self, data):
        self.output.append(data[2])
        self.fieldinfo.append(data[1])
        self.fields_written += 1

    def build_json(self):
        if self.fields_written:
            return {"count": self.fields_written}


@pytest.mark.parametrize("threads", [0, 1, 3])
def test_bad_fields_retry_limit_duplicate_and_json(tmp_path, threads):
    decoder = Decoder(["invalid", "second", "retry", "second", "duplicate"])
    pipeline = TapePipeline(threads)
    path = tmp_path / "capture"
    checkpoints = []
    try:
        pipeline.run(
            decoder, 10, lambda: checkpoints.append(decoder.fields_written),
            JSONSnapshot(str(path), False),
        )
    finally:
        pipeline.close()
        pipeline.close()
    assert decoder.output == [3, 4, 4, 5]
    assert checkpoints == [0, 1, 2, 4, 4]
    assert decoder.events[::2] == ["latch"] * 8
    assert decoder.events[1::2] == [
        (1, False), (2, False), (3, False), (4, False),
        (3, True), (4, False), (5, False), (6, False),
    ]
    content = json.loads(path.with_suffix(".tbc.json").read_bytes())
    assert content == {"count": 4, "fields": [{"location": x} for x in decoder.output]}
    assert decoder.fieldstack[0] is None


@pytest.mark.parametrize("threads", [0, 3])
def test_frame_limit_does_not_commit_lookahead(threads):
    decoder = Decoder(["first", "second", "first"])
    pipeline = TapePipeline(threads)
    try:
        pipeline.run(decoder, 1)
    finally:
        pipeline.close()
    assert decoder.output == [1, 2]
    assert decoder.events[-1] == (3, False)


def test_worker_error_finalizes_partial_capture(tmp_path):
    decoder = Decoder(["first", "error"])
    pipeline = TapePipeline(3)
    path = tmp_path / "capture"
    try:
        with pytest.raises(ValueError, match="field failed"):
            pipeline.run(decoder, 4, write_snapshot=JSONSnapshot(str(path), False))
    finally:
        pipeline.close()
    assert json.loads(path.with_suffix(".tbc.json").read_bytes())["count"] == 1


def test_writer_error_reaches_caller():
    decoder = Decoder(["first", "second"])
    pipeline = TapePipeline(1)

    def fail(header, fields):
        raise OSError("disk full")

    try:
        with pytest.raises(OSError, match="disk full"):
            pipeline.run(decoder, 1, write_snapshot=fail)
    finally:
        pipeline.close()


@pytest.mark.parametrize("threads", [0, 3])
def test_batched_cache_overlap_and_partial_prefetch(threads):
    rf = Source()
    batches = []

    def process(blocks):
        batches.append(tuple(row[0] for row in blocks))
        return [rf.demodblock(row) for row in blocks]

    rf.vulkan_rf = SimpleNamespace(batch_size=2, process=process)
    cache = DemodCacheTape(rf, None, rf, {}, cachesize=6, num_worker_threads=threads)
    try:
        # Three requested blocks, followed by three prefetched blocks.
        first = cache.read(0, 12)
        second = cache.read(7, 24)
        np.testing.assert_array_equal(first["video"]["demod"], np.arange(2, 20))
        np.testing.assert_array_equal(second["video"]["demod"], np.arange(8, 38))
        assert sorted(batches) == [(0, 6), (12,), (18, 24), (30,)]
        assert cache.read(36, 1) is None
        cache.flush_demod()
        cache.read(0, 6)
        cache.flush_demod()
        assert len(batches) == 7
    finally:
        cache.end()
