# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: initializedcheck=False, nonecheck=False
"""
High-performance min-heap implementation for k-NN search.
Uses Cython with OpenMP (prange) for parallel heap operations.
"""

cimport cython
from cython.parallel cimport prange
from libc.stdint cimport int64_t


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void select_top_k_parallel(
    const float* distances,
    size_t n_queries,
    size_t n_database,
    size_t k,
    float* out_distances,
    int64_t* out_indices
) noexcept nogil:
    """
    Select top-k from distance matrix in parallel.

    Uses min-heap for each query to find k largest distances.
    Parallelized with OpenMP (prange).
    """
    cdef Py_ssize_t i
    cdef size_t j
    cdef const float* dist_row
    cdef float* dist_out
    cdef int64_t* idx_out

    for i in prange(<Py_ssize_t>n_queries, schedule="static", nogil=True):
        dist_row = distances + <size_t>i * n_database
        dist_out = out_distances + <size_t>i * k
        idx_out = out_indices + <size_t>i * k

        for j in range(k):
            dist_out[j] = dist_row[j]
            idx_out[j] = j

        heapify(dist_out, idx_out, k)

        for j in range(k, n_database):
            heap_push(dist_out, idx_out, k, dist_row[j], j)

        heap_reorder(dist_out, idx_out, k)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void heap_init_parallel(
    size_t n_queries,
    size_t k,
    float* out_distances,
    int64_t* out_indices
) noexcept nogil:
    """
    Initialize heaps with -inf values for streaming top-k.
    """
    cdef Py_ssize_t i
    cdef size_t j
    cdef float* dist_out
    cdef int64_t* idx_out
    cdef float neg_inf = -1e30

    for i in prange(<Py_ssize_t>n_queries, schedule="static", nogil=True):
        dist_out = out_distances + <size_t>i * k
        idx_out = out_indices + <size_t>i * k

        for j in range(k):
            dist_out[j] = neg_inf
            idx_out[j] = -1


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void heap_update_batch_parallel(
    const float* distances,
    size_t n_queries,
    size_t chunk_size,
    size_t chunk_offset,
    size_t k,
    float* out_distances,
    int64_t* out_indices
) noexcept nogil:
    """
    Update running heaps with a batch of distances (streaming approach).
    """
    cdef Py_ssize_t i
    cdef size_t j
    cdef const float* dist_row
    cdef float* dist_out
    cdef int64_t* idx_out
    cdef int64_t global_idx

    for i in prange(<Py_ssize_t>n_queries, schedule="static", nogil=True):
        dist_row = distances + <size_t>i * chunk_size
        dist_out = out_distances + <size_t>i * k
        idx_out = out_indices + <size_t>i * k

        for j in range(chunk_size):
            global_idx = <int64_t>(chunk_offset + j)
            heap_push(dist_out, idx_out, k, dist_row[j], global_idx)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void heap_finalize_parallel(
    size_t n_queries,
    size_t k,
    float* out_distances,
    int64_t* out_indices
) noexcept nogil:
    """
    Finalize heaps by sorting in descending order.
    """
    cdef Py_ssize_t i
    cdef float* dist_out
    cdef int64_t* idx_out

    for i in prange(<Py_ssize_t>n_queries, schedule="static", nogil=True):
        dist_out = out_distances + <size_t>i * k
        idx_out = out_indices + <size_t>i * k
        heap_reorder(dist_out, idx_out, k)
