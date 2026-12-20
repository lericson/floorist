import ctypes
from ctypes.util import find_library
from mmap import PAGESIZE
from os import strerror

import numpy as np


POSIX_MADV_NORMAL     =   0  # No further special treatment.
POSIX_MADV_RANDOM     =   1  # Expect random page references.
POSIX_MADV_SEQUENTIAL =   2  # Expect sequential page references.
POSIX_MADV_WILLNEED   =   3  # Will need these pages.
POSIX_MADV_DONTNEED   =   4  # Don't need these pages.

MADV_NORMAL           =   0  # No further special treatment.
MADV_RANDOM           =   1  # Expect random page references.
MADV_SEQUENTIAL       =   2  # Expect sequential page references.
MADV_WILLNEED         =   3  # Will need these pages.
MADV_DONTNEED         =   4  # Don't need these pages.
MADV_FREE             =   8  # Free pages only if memory pressure.
MADV_REMOVE           =   9  # Remove these pages and resources.
MADV_DONTFORK         =  10  # Do not inherit across fork.
MADV_DOFORK           =  11  # Do inherit across fork.
MADV_MERGEABLE        =  12  # KSM may merge identical pages.
MADV_UNMERGEABLE      =  13  # KSM may not merge identical pages.
MADV_HUGEPAGE         =  14  # Worth backing with hugepages.
MADV_NOHUGEPAGE       =  15  # Not worth backing with hugepages.
MADV_DONTDUMP         =  16  # Explicity exclude from the core dump, overrides the coredump filter bits.
MADV_DODUMP           =  17  # Clear the MADV_DONTDUMP flag.
MADV_WIPEONFORK       =  18  # Zero memory on fork, child only.
MADV_KEEPONFORK       =  19  # Undo MADV_WIPEONFORK.
MADV_COLD             =  20  # Deactivate these pages.
MADV_PAGEOUT          =  21  # Reclaim these pages.
MADV_POPULATE_READ    =  22  # Populate (prefault) page tables readable.
MADV_POPULATE_WRITE   =  23  # Populate (prefault) page tables writable.
MADV_DONTNEED_LOCKED  =  24  # Like MADV_DONTNEED, but drop locked pages too.
MADV_COLLAPSE         =  25  # Synchronous hugepage collapse.
MADV_HWPOISON         = 100  # Poison a page for testing.

libc_name = find_library('c')
libc = ctypes.CDLL(libc_name, use_errno=True)

# int posix_madvise(void *addr, size_t len, int advice)
posix_madvise          = libc.posix_madvise
posix_madvise.restype  = ctypes.c_int
posix_madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

# int madvise(void *addr, size_t len, int advice)
madvise          = libc.madvise
madvise.restype  = ctypes.c_int
madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


def _array_page_bounds(arr: np.ndarray) -> tuple[int, int]:
    start_addr, stop_addr = np.byte_bounds(arr)
    start_addr_page = int(np.floor(start_addr / PAGESIZE)) * PAGESIZE
    stop_addr_page  = int(np.ceil(stop_addr / PAGESIZE)) * PAGESIZE
    return start_addr_page, stop_addr_page - start_addr_page


def _madvise_array(arr: np.ndarray, advice: int) -> None:
    error = posix_madvise(*_array_page_bounds(arr), advice)
    if error:
        errno = ctypes.get_errno()
        raise OSError(errno, strerror(errno))


def _posix_madvise_array(arr: np.ndarray, advice: int) -> None:
    errno = posix_madvise(*_array_page_bounds(arr), advice)
    if errno:
        raise OSError(errno, strerror(errno))


def normal(arr: np.ndarray) -> None: _posix_madvise_array(arr, POSIX_MADV_NORMAL)
def random(arr: np.ndarray) -> None: _posix_madvise_array(arr, POSIX_MADV_RANDOM)
def sequential(arr: np.ndarray) -> None: _posix_madvise_array(arr, POSIX_MADV_SEQUENTIAL)
def willneed(arr: np.ndarray) -> None: _posix_madvise_array(arr, POSIX_MADV_WILLNEED)
def dontneed(arr: np.ndarray) -> None: _posix_madvise_array(arr, POSIX_MADV_DONTNEED)
def populate_read(arr: np.ndarray) -> None: _madvise_array(arr, MADV_POPULATE_READ)
def populate_write(arr: np.ndarray) -> None: _madvise_array(arr, MADV_POPULATE_WRITE)


def _test_populate():
    arr = np.empty(PAGESIZE)
    try:
        populate_read(arr)
    except OSError:
        return False
    else:
        return True


have_populate = _test_populate()


def prefault(arr: np.ndarray) -> None:
    [arr.flat[offset].item() for offset in range(0, arr.size, PAGESIZE)]


if __name__ == '__main__':
    arr = np.empty(PAGESIZE*10)
    normal(arr)
    random(arr)
    sequential(arr)
    willneed(arr)
    populate_read(arr)
    populate_write(arr)
    dontneed(arr)
