"""The upload -> classify -> store pipeline, independent of the web layer."""
import hashlib
import threading
from contextlib import contextmanager

from cache import LRUCache
from images import process_image
from inference import Overloaded


class ClassificationService:
    def __init__(self, batcher, store, *, max_pixels, display_size,
                 max_inflight, decode_slots, large_pixels, large_decode_slots, cache_size):
        self._batcher = batcher
        self.store = store
        self._max_pixels = max_pixels
        self._display_size = display_size
        self._inflight = threading.BoundedSemaphore(max_inflight)
        # Bounds peak memory and CPU contention from concurrent decoding. Large
        # images get their own, much smaller pool so they cannot pile up.
        self._large_pixels = large_pixels
        self._decoding = threading.BoundedSemaphore(decode_slots)
        self._decoding_large = threading.BoundedSemaphore(large_decode_slots)
        self._cache = LRUCache(cache_size)

    @contextmanager
    def _admit(self):
        if not self._inflight.acquire(blocking=False):
            raise Overloaded('too many requests in progress')
        try:
            yield
        finally:
            self._inflight.release()

    def _decode_slot(self, pixels):
        return self._decoding_large if pixels > self._large_pixels else self._decoding

    def classify(self, data):
        """Return `(stored_filename, predictions)` for uploaded image bytes."""
        with self._admit():
            key = hashlib.sha256(data).digest()
            cached = self._cache.get(key)
            if cached is None:
                model_input, jpeg = process_image(data, self._max_pixels, self._display_size,
                                                  self._decode_slot)
                cached = (jpeg, self._batcher.predict(model_input))
                self._cache.put(key, cached)
            jpeg, predictions = cached
            return self.store.save(jpeg), predictions
