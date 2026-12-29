"""Hi-Fi queue contracts without launching the DSP subprocesses."""

from multiprocessing import Value
from types import SimpleNamespace

import numpy as np
import pytest

from vhsdecode import _audio_pipeline


class Queue:
    def __init__(self, *items):
        self.items = list(items)

    def get(self):
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def put(self, item):
        self.items.append(item)

    send = put


def test_dispatch_follows_buffer_affinity_and_stops_after_tail():
    slots = Queue(InterruptedError(), ("a", 1), ("b", 0), ("c", 1))
    count = Value("d", 0)
    queues = [Queue(), Queue()]
    progress = []

    def read(name, node, number):
        return SimpleNamespace(
            name=name, numa_node=node, block_num=number, is_last_block=number == 1
        )

    assert _audio_pipeline.dispatch(
        slots, queues, count, read, lambda: progress.append(count.value)
    )
    assert [queue.get().name for queue in queues] == ["b", "a"]
    assert progress == [1, 2]
    assert slots.items == [("c", 1)]


def test_closed_input_queue_requests_stop():
    assert not _audio_pipeline.dispatch(Queue(EOFError()), [], None, None, None)


class Buffer:
    def __init__(self, value):
        self.left = np.full(4, value, dtype=np.float32)
        self.right = -self.left
        self.closed = False

    def get_pre_left(self):
        return self.left

    def get_pre_right(self):
        return self.right

    def close(self):
        self.closed = True


def state(number):
    return SimpleNamespace(
        block_num=number, name=str(number), numa_node=0, is_last_block=number == 2
    )


def test_ordering_copies_stereo_before_recycling():
    decoded = Queue(state(2), state(0), state(1))
    count = Value("d", 3)
    idle, left, right = Queue(), Queue(), Queue()
    destinations = {}

    def target(block):
        destinations[block.name] = Buffer(99)
        return destinations[block.name]

    _audio_pipeline.order_audio(
        decoded, idle, count, Queue(("a", 0), ("b", 0), ("c", 0)), left, right,
        lambda block: Buffer(block.block_num), target,
    )
    assert idle.items == [("2", 0), ("0", 0), ("1", 0)]
    assert count.value == 0
    for i, name in enumerate("abc"):
        assert [(pipe.items[i][0].block_num, pipe.items[i][1]) for pipe in (left, right)] == [
            (i, 0), (i, 1)
        ]
        dest = destinations[name]
        assert dest.closed
        np.testing.assert_array_equal(dest.left, i)
        np.testing.assert_array_equal(dest.right, -i)


def test_repeated_pending_block_rejected():
    with pytest.raises(ValueError, match="repeated"):
        _audio_pipeline.order_audio(
            Queue(state(1), state(1)), Queue(), Value("d", 2), None, None, None,
            lambda block: Buffer(1), None,
        )


def test_drain_reports_exited_worker():
    done = SimpleNamespace(wait=lambda timeout: False)
    output = SimpleNamespace(is_alive=lambda: True)
    failed = SimpleNamespace(is_alive=lambda: False)
    with pytest.raises(RuntimeError, match="decoder exited"):
        _audio_pipeline.drain(done, output, [failed])
