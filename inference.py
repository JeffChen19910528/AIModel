"""Micro-batching: one inference thread serves all concurrent requests.

Requests queue up while the model is busy and are then predicted together, so
throughput grows with load without adding any waiting time when idle.
"""
import queue
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout

import numpy as np

# Batches are zero-padded up to one of these sizes. A fixed set of shapes keeps
# kernels warm, and size 1 is deliberately absent: with oneDNN enabled,
# TensorFlow can take tens of times longer for a batch of 1 than for 2.
BUCKETS = (2, 4, 8, 16)


class Overloaded(Exception):
    """The service cannot accept or finish this request in time."""


class MicroBatcher:
    def __init__(self, load_predictor, max_queue=64, timeout=30.0):
        """`load_predictor()` returns `predict(batch)`; it is called once, lazily."""
        self._load_predictor = load_predictor
        self._predict = None
        self._queue = queue.Queue(maxsize=max_queue)
        self._timeout = timeout
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._thread = None

    def _ensure_predictor(self):
        with self._load_lock:
            if self._predict is None:
                self._predict = self._load_predictor()
            return self._predict

    def warm_up(self):
        """Load the model and run every batch shape once, before serving."""
        predict = self._ensure_predictor()
        for size in BUCKETS:
            predict(np.zeros((size, 224, 224, 3), dtype=np.float32))

    def predict(self, x):
        """Predict one (224, 224, 3) input; blocks until its batch is done."""
        self._start()
        future = Future()
        try:
            self._queue.put_nowait((x, future))
        except queue.Full:
            raise Overloaded('inference queue is full') from None
        try:
            return future.result(timeout=self._timeout)
        except FutureTimeout:
            future.cancel()
            raise Overloaded('inference timed out') from None

    def _start(self):
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name='inference', daemon=True)
                self._thread.start()

    def _run(self):
        while True:
            items = [self._queue.get()]
            while len(items) < BUCKETS[-1]:
                try:
                    items.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            # Drop requests whose caller already gave up.
            items = [(x, f) for x, f in items if f.set_running_or_notify_cancel()]
            if items:
                self._process(items)

    def _process(self, items):
        try:
            size = next(b for b in BUCKETS if b >= len(items))
            batch = np.zeros((size, *items[0][0].shape), dtype=np.float32)
            for row, (x, _future) in enumerate(items):
                batch[row] = x
            results = self._ensure_predictor()(batch)
            for (_x, future), result in zip(items, results):
                future.set_result(result)
        except Exception as exc:  # the worker thread must survive any failure
            for _x, future in items:
                if not future.done():
                    future.set_exception(exc)
