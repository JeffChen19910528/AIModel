"""Bounded, short-lived storage for uploaded images.

Names are random (unguessable, never collide). Files expire after a TTL and the
total count is capped; eviction is amortised O(1) because files are tracked in
creation order instead of rescanning the directory.
"""
import os
import re
import threading
import time
import uuid
from collections import deque

NAME_PATTERN = re.compile(r'[0-9a-f]{32}\.jpg')


class UploadStore:
    def __init__(self, folder, max_files, ttl_seconds, clock=time.time):
        self.folder = folder
        self._max_files = max_files
        self._ttl = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        os.makedirs(folder, exist_ok=True)
        # Adopt files left by a previous run; anything we did not name is ignored.
        found = [(e.stat().st_mtime, e.name) for e in os.scandir(folder)
                 if NAME_PATTERN.fullmatch(e.name)]
        self._files = deque(sorted(found))
        self.evict()

    def save(self, data):
        name = f'{uuid.uuid4().hex}.jpg'
        with open(os.path.join(self.folder, name), 'xb') as handle:
            handle.write(data)
        with self._lock:
            self._files.append((self._clock(), name))
        self.evict()
        return name

    def is_valid_name(self, name):
        return NAME_PATTERN.fullmatch(name) is not None

    def evict(self):
        """Delete expired files and the oldest ones beyond the count limit."""
        with self._lock:
            deadline = self._clock() - self._ttl
            busy = []
            while self._files and (len(self._files) > self._max_files or self._files[0][0] <= deadline):
                entry = self._files.popleft()
                try:
                    os.remove(os.path.join(self.folder, entry[1]))
                except FileNotFoundError:
                    pass
                except OSError:  # e.g. still being sent on Windows: retry later
                    busy.append(entry)
            self._files.extendleft(reversed(busy))
