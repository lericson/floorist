import random
import numpy as np
import numba as nb  # type: ignore


spec = [('length', nb.int64),
        ('keys',   nb.float64[:]),
        ('vals',   nb.int64[:, :])]

@nb.experimental.jitclass(spec)
class KVHeapQ:
    def __init__(self, keys, values):
        self.length = len(keys)
        self.keys   = keys
        self.vals   = values
        assert len(keys) == len(values)

    def __len__(self):
        return self.length

    @property
    def capacity(self):
        return len(self.keys)

    def reserve(self, rows):
        if rows < len(self.keys):
            return
        n, cols = self.vals.shape
        new_keys     = np.empty((rows,),      dtype=self.keys.dtype)
        new_vals     = np.empty((rows, cols), dtype=self.vals.dtype)
        new_keys[:n] = self.keys
        new_vals[:n] = self.vals
        self.keys = new_keys
        self.vals = new_vals

    def _auto_grow(self):
        self.reserve(7 + 2*len(self.vals))

    def _siftup(self, pos):
        startpos = pos
        new_key = self.keys[pos]
        new_val = self.vals[pos].copy()
        # Bubble up the smaller child until hitting a leaf.
        childpos = 2*pos + 1    # leftmost child position
        while childpos < self.length:
            # Set childpos to index of smaller child.
            rightpos = childpos + 1
            if rightpos < self.length and not self.keys[childpos] < self.keys[rightpos]:
                childpos = rightpos
            # Move the smaller child up.
            self.keys[pos] = self.keys[childpos]
            self.vals[pos] = self.vals[childpos]
            pos = childpos
            childpos = 2*pos + 1
        # The leaf at pos is empty now.  Put new KV pair there, and bubble it
        # up to its final resting place (by sifting its parents down).
        self.keys[pos] = new_key
        self.vals[pos] = new_val
        return self._siftdown(startpos, pos)

    def _siftdown(self, startpos, pos):
        new_key = self.keys[pos]
        new_val = self.vals[pos].copy()
        # Follow the path to the root, moving parents down until finding a
        # place new_key fits.
        while pos > startpos:
            parentpos = (pos - 1) >> 1
            parent_key = self.keys[parentpos]
            if new_key < parent_key:
                assert 0 <= pos < self.length
                self.keys[pos] = parent_key
                self.vals[pos] = self.vals[parentpos]
                pos = parentpos
                continue
            break
        self.keys[pos] = new_key
        self.vals[pos] = new_val

    def pop(self):
        """Pop the smallest item off the heap, maintaining the heap invariant."""
        i = self.length - 1
        if i < 0:
            raise IndexError
        pop_key = self.keys[i]
        pop_val = self.vals[i].copy()
        self.length -= 1
        if 0 < self.length:
            returnitem = self.keys[0], self.vals[0].copy()
            self.keys[0] = pop_key
            self.vals[0] = pop_val
            self._siftup(0)
        else:
            returnitem = pop_key, pop_val
        return returnitem

    def push(self, key, value):
        """Push item onto heap, maintaining the heap invariant."""
        i = self.length
        if self.capacity <= i:
            self._auto_grow()
        assert i <= self.capacity
        self.keys[i] = key
        self.vals[i] = value
        self.length = i + 1
        return self._siftdown(0, i)


# POST - Power-On Self-Test
@(lambda f: f())
def _post():
    numbers = [int(100*random.random()) for i in range(100)]
    qv, qij = np.empty((0,)), np.empty((0, 2), dtype=np.int64)
    h = KVHeapQ(qv, qij)
    for step, n in enumerate(numbers):
        #print()
        #print(step, n)
        h.push(n, np.r_[n, n])
        for v, (i, j) in zip(h.keys[:h.length], h.vals[:h.length]):
            #print(v, i, j)
            assert v == i == j, (v, i, j)

    sortnum = []
    while 0 < len(h):
        v, (i, j) = h.pop()
        #print(v, i, j)
        assert v == i == j, (v, i, j)
        sortnum.append(v)

    assert sorted(numbers) == sortnum
