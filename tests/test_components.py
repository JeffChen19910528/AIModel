import threading

import numpy as np
import pytest

from cache import LRUCache
from inference import BUCKETS, MicroBatcher, Overloaded
from security import RateLimiter
from storage import UploadStore


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def tensor(value):
    return np.full((224, 224, 3), value, dtype=np.float32)


def test_batcher_returns_each_caller_its_own_result():
    sizes = []

    def loader():
        def predict(batch):
            sizes.append(len(batch))
            return [float(row[0, 0, 0]) for row in batch]
        return predict

    batcher = MicroBatcher(loader)
    results = {}
    threads = [threading.Thread(target=lambda i=i: results.update({i: batcher.predict(tensor(i))}))
               for i in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == {i: float(i) for i in range(40)}
    assert set(sizes) <= set(BUCKETS)


def test_batcher_never_runs_a_batch_of_one():
    sizes = []

    def loader():
        def predict(batch):
            sizes.append(len(batch))
            return list(range(len(batch)))
        return predict

    MicroBatcher(loader).predict(tensor(0))
    assert sizes == [2]


def test_batcher_survives_a_failed_batch():
    calls = []

    def loader():
        def predict(batch):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError('boom')
            return ['ok'] * len(batch)
        return predict

    batcher = MicroBatcher(loader)
    with pytest.raises(RuntimeError):
        batcher.predict(tensor(0))
    assert batcher.predict(tensor(0)) == 'ok'


def test_batcher_times_out():
    release = threading.Event()

    def loader():
        def predict(batch):
            release.wait(5)
            return [0] * len(batch)
        return predict

    with pytest.raises(Overloaded):
        MicroBatcher(loader, timeout=0.05).predict(tensor(0))
    release.set()


def test_lru_cache_evicts_least_recently_used():
    cache = LRUCache(2)
    cache.put('a', 1)
    cache.put('b', 2)
    cache.get('a')
    cache.put('c', 3)
    assert (cache.get('a'), cache.get('b'), cache.get('c')) == (1, None, 3)


def test_store_caps_file_count(tmp_path):
    store = UploadStore(str(tmp_path), max_files=3, ttl_seconds=100)
    names = [store.save(b'x') for _ in range(5)]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(names[-3:])


def test_store_expires_files_and_leaves_foreign_ones(tmp_path):
    (tmp_path / 'keep.txt').write_text('mine')
    clock = Clock()
    store = UploadStore(str(tmp_path), max_files=10, ttl_seconds=100, clock=clock)
    store.save(b'x')
    clock.now += 101
    store.evict()
    assert [p.name for p in tmp_path.iterdir()] == ['keep.txt']


def test_rate_limiter_refills_and_bounds_clients():
    clock = Clock()
    limiter = RateLimiter(rate=1, burst=1, max_clients=2, clock=clock)
    assert limiter.allow('a') and not limiter.allow('a')
    clock.now += 1
    assert limiter.allow('a')
    for client in 'bcd':
        limiter.allow(client)
    assert len(limiter._buckets) == 2
