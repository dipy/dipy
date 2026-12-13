# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: initializedcheck=False, nonecheck=False
"""
High-performance k-NN search using FAISS-style streaming approach.

Based on FORCE vec_search implementation:
- FAISS SIMD (AVX2/FMA) for small batches
- SciPy BLAS (sgemm) for large batches
- Parallel heap for memory-efficient top-k selection

Memory usage: O(n_queries * chunk_size) instead of O(n_queries * n_database)
"""

import numpy as np
cimport numpy as cnp
cimport cython
from cython.parallel cimport prange
from libc.stdint cimport int32_t, int64_t, uint8_t
from libc.stdlib cimport calloc, free, malloc, realloc

# Import SciPy BLAS
from scipy.linalg.cython_blas cimport sgemm

# Import FAISS SIMD functions
cdef extern from "force_src/distances.h" namespace "faiss" nogil:
    float fvec_inner_product(const float* x, const float* y, size_t d)
    float fvec_L2sqr(const float* x, const float* y, size_t d)
    float fvec_norm_L2sqr(const float* x, size_t d)

# Import heap functions from local module
from dipy.reconst._force_heap cimport (
    heap_init_parallel,
    heap_update_batch_parallel,
    heap_finalize_parallel,
    heap_push_one,
    heap_sort_one
)


# Database chunk size for streaming (FAISS-style)
# This bounds memory to: n_queries * CHUNK_SIZE * 4 bytes
# With 2000 queries and 8192 chunk: ~64 MB per batch (vs 4GB for full matrix)
cdef size_t DB_CHUNK_SIZE = 8192

# Threshold for choosing between SIMD and BLAS for small operations
cdef size_t BLAS_THRESHOLD = 500

# Pruned search (see search_inner_product_pruned). The bound pass streams the
# library in PRUNE_CHUNK_SIZE rows for PRUNE_QUERY_BLOCK queries at a time so
# that the score buffer (1 MB) stays in L2.
cdef size_t PRUNE_CHUNK_SIZE = 1024

PRUNE_QUERY_BLOCK = 256
PRUNE_DIM = 16
PRUNE_MIN_LIBRARY = 16384
PRUNE_MIN_ENERGY = 0.99
PRUNE_MAX_ADMIT_FRACTION = 0.05
PRUNE_MIN_ADMIT_PER_K = 16
PRUNE_MAX_K_FRACTION = 1.0 / 32


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void compute_distances_simd(
    const float[:, ::1] queries,
    const float[:, ::1] database,
    float* distances
) noexcept nogil:
    """
    Compute all inner products using FAISS SIMD.
    Used for small batches where BLAS overhead is too high.
    """
    cdef size_t n_queries = queries.shape[0]
    cdef size_t n_database = database.shape[0]
    cdef size_t d = queries.shape[1]
    cdef Py_ssize_t i
    cdef size_t j

    # Parallel loop over queries
    for i in prange(<Py_ssize_t>n_queries, schedule="static", nogil=True):
        for j in range(n_database):
            distances[<size_t>i * n_database + j] = fvec_inner_product(
                &queries[i, 0],
                &database[j, 0],
                d
            )


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void compute_distances_blas(
    const float[:, ::1] queries,
    const float[:, ::1] database,
    float* distances_out
) noexcept nogil:
    """
    Compute all inner products using SciPy BLAS sgemm.

    Computes: distances_out[i, j] = queries[i, :] . database[j, :]
    """
    cdef int nd = <int>database.shape[0]
    cdef int nq = <int>queries.shape[0]
    cdef int d = <int>queries.shape[1]

    cdef float alpha = 1.0
    cdef float beta = 0.0
    cdef char trans_a = b"T"
    cdef char trans_b = b"N"

    cdef int m = nd
    cdef int n = nq
    cdef int kk = d
    cdef int lda = d
    cdef int ldb = d
    cdef int ldc = nd

    cdef float* db_ptr = <float*>&database[0, 0]
    cdef float* q_ptr = <float*>&queries[0, 0]

    sgemm(
        &trans_a,
        &trans_b,
        &m,
        &n,
        &kk,
        &alpha,
        db_ptr,
        &lda,
        q_ptr,
        &ldb,
        &beta,
        distances_out,
        &ldc
    )


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void knn_inner_product_streaming(
    const float[:, ::1] queries,
    const float[:, ::1] database,
    size_t k,
    float[:, ::1] distances_out,
    cnp.int64_t[:, ::1] indices_out
) noexcept nogil:
    """
    Streaming k-NN search.

    Memory-efficient approach:
    1. Initialize top-k heaps for all queries
    2. Process database in chunks of DB_CHUNK_SIZE
    3. For each chunk: compute distances, update heaps
    4. Finalize heaps (sort in descending order)
    """
    cdef size_t n_queries = queries.shape[0]
    cdef size_t n_database = database.shape[0]

    cdef size_t chunk_start, chunk_end, chunk_size
    cdef size_t batch_size
    cdef float* distances = NULL
    cdef bint use_simd

    # Step 1: Initialize heaps with -inf values
    heap_init_parallel(
        n_queries,
        k,
        &distances_out[0, 0],
        &indices_out[0, 0]
    )

    # Allocate buffer for one chunk worth of distances
    # This is the key memory optimization - only allocate for chunk, not full DB
    cdef size_t max_chunk = DB_CHUNK_SIZE
    if max_chunk > n_database:
        max_chunk = n_database

    distances = <float*>malloc(n_queries * max_chunk * sizeof(float))
    if distances == NULL:
        with gil:
            raise MemoryError("Cannot allocate chunk distance buffer")

    try:
        # Step 2: Process database in chunks
        chunk_start = 0
        while chunk_start < n_database:
            chunk_end = chunk_start + DB_CHUNK_SIZE
            if chunk_end > n_database:
                chunk_end = n_database
            chunk_size = chunk_end - chunk_start

            batch_size = n_queries * chunk_size
            use_simd = batch_size < BLAS_THRESHOLD

            # Compute distances for this chunk
            if use_simd:
                compute_distances_simd(
                    queries,
                    database[chunk_start:chunk_end],
                    distances
                )
            else:
                compute_distances_blas(
                    queries,
                    database[chunk_start:chunk_end],
                    distances
                )

            # Update heaps with this chunk's distances
            heap_update_batch_parallel(
                distances,
                n_queries,
                chunk_size,
                chunk_start,  # offset for global indices
                k,
                &distances_out[0, 0],
                &indices_out[0, 0]
            )

            chunk_start = chunk_end

        # Step 3: Finalize heaps (sort in descending order)
        heap_finalize_parallel(
            n_queries,
            k,
            &distances_out[0, 0],
            &indices_out[0, 0]
        )

    finally:
        if distances != NULL:
            free(distances)


@cython.boundscheck(False)
@cython.wraparound(False)
def search_inner_product(
    const float[:, ::1] queries not None,
    const float[:, ::1] database not None,
    int k
):
    """
    Search for k-nearest neighbors using inner product.

    Uses FAISS-style streaming approach:
    - FAISS SIMD (AVX2/FMA) for small batches
    - SciPy BLAS (sgemm) for large batches
    - Streaming heap updates for memory-efficient top-k

    Parameters
    ----------
    queries : float32 memoryview (n_queries, d)
        Query vectors (C-contiguous)
    database : float32 memoryview (n_database, d)
        Database vectors (C-contiguous)
    k : int
        Number of nearest neighbors

    Returns
    -------
    distances : float32 array (n_queries, k)
        Inner products (descending order)
    indices : int64 array (n_queries, k)
        Indices of nearest neighbors
    """
    cdef cnp.npy_intp n_queries = queries.shape[0]
    cdef cnp.npy_intp n_database = database.shape[0]

    if queries.shape[1] != database.shape[1]:
        raise ValueError(
            f"Dimension mismatch: queries {queries.shape[1]} != "
            f"database {database.shape[1]}"
        )

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    if k > n_database:
        raise ValueError(f"k ({k}) cannot be larger than database size ({n_database})")

    # Allocate output arrays (C-contiguous)
    cdef cnp.ndarray[cnp.float32_t, ndim=2, mode="c"] distances = \
        np.empty((n_queries, k), dtype=np.float32, order="C")
    cdef cnp.ndarray[cnp.int64_t, ndim=2, mode="c"] indices = \
        np.empty((n_queries, k), dtype=np.int64, order="C")

    # Get memoryviews
    cdef float[:, ::1] distances_view = distances
    cdef cnp.int64_t[:, ::1] indices_view = indices

    # Call streaming search
    with nogil:
        knn_inner_product_streaming(
            queries,
            database,
            k,
            distances_view,
            indices_view
        )

    return distances, indices


cdef struct Admitted:
    int32_t* idx
    float* val
    size_t size
    size_t capacity


cdef inline bint admit(Admitted* a, int32_t row, float up) noexcept nogil:
    """Append a row to a growable list; return False when out of memory."""
    cdef size_t new_capacity
    cdef int32_t* new_idx
    cdef float* new_val
    if a.size == a.capacity:
        new_capacity = 256 if a.capacity == 0 else 2 * a.capacity
        new_idx = <int32_t*>realloc(a.idx, new_capacity * sizeof(int32_t))
        if new_idx == NULL:
            return False
        a.idx = new_idx
        new_val = <float*>realloc(a.val, new_capacity * sizeof(float))
        if new_val == NULL:
            return False
        a.val = new_val
        a.capacity = new_capacity
    a.idx[a.size] = row
    a.val[a.size] = up
    a.size += 1
    return True


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void scan_bounds(
    const float* scores,
    const float* x_resid,
    size_t chunk_size,
    size_t chunk_offset,
    float q_resid,
    float q_eps,
    size_t k,
    size_t max_admit,
    float* lows,
    int64_t* lows_ids,
    float* threshold,
    Admitted* admitted,
    uint8_t* exhaustive
) noexcept nogil:
    """
    Admit the rows of a score chunk whose upper bound reaches the threshold.

    The exact score is within q_resid * x_resid + q_eps of the low-dimensional
    score. The threshold, the k-th best lower bound minus q_eps, never
    decreases, so every row kept by the final bound was admitted.
    """
    cdef size_t j0, jj
    cdef size_t n_full = chunk_size - chunk_size % 16
    cdef float limit = threshold[0]
    cdef float group_max, up, slack

    for j0 in range(0, n_full, 16):
        group_max = -1e38
        for jj in range(j0, j0 + 16):
            up = scores[jj] + q_resid * x_resid[jj]
            if up > group_max:
                group_max = up
        if group_max < limit:
            continue
        for jj in range(j0, j0 + 16):
            slack = q_resid * x_resid[jj]
            up = scores[jj] + slack
            if up >= limit:
                if admitted.size >= max_admit or not admit(
                    admitted, <int32_t>(chunk_offset + jj), up
                ):
                    exhaustive[0] = 1
                    threshold[0] = 1e38
                    return
                if scores[jj] - slack - q_eps > lows[0]:
                    heap_push_one(
                        lows, lows_ids, k, scores[jj] - slack - q_eps, 0
                    )
                    limit = lows[0] - q_eps
    for jj in range(n_full, chunk_size):
        slack = q_resid * x_resid[jj]
        up = scores[jj] + slack
        if up >= limit:
            if admitted.size >= max_admit or not admit(
                admitted, <int32_t>(chunk_offset + jj), up
            ):
                exhaustive[0] = 1
                threshold[0] = 1e38
                return
            if scores[jj] - slack - q_eps > lows[0]:
                heap_push_one(lows, lows_ids, k, scores[jj] - slack - q_eps, 0)
                limit = lows[0] - q_eps
    threshold[0] = limit


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void search_pruned_block(
    const float[:, ::1] queries,
    const float[:, ::1] q_proj,
    const float[::1] q_resid,
    const float[::1] q_eps,
    const float[:, ::1] database,
    const float[:, ::1] x_proj,
    const float[::1] x_resid,
    size_t k,
    size_t max_admit,
    float[:, ::1] distances_out,
    cnp.int64_t[:, ::1] indices_out,
    uint8_t[::1] exhaustive
) noexcept nogil:
    """
    Pruned k-NN search for one block of queries.

    Queries flagged in ``exhaustive``, on entry or because they admit more
    than ``max_admit`` rows, are left for the caller.
    """
    cdef size_t n_queries = queries.shape[0]
    cdef size_t n_database = database.shape[0]
    cdef size_t dim = queries.shape[1]
    cdef size_t d = q_proj.shape[1]
    cdef size_t chunk_start, chunk_size, row
    cdef Py_ssize_t i
    cdef size_t j
    cdef int m, n, kk, lda, ldb, ldc
    cdef float alpha = 1.0
    cdef float beta = 0.0
    cdef char trans_a = b"T"
    cdef char trans_b = b"N"
    cdef float margin
    cdef float* out_d
    cdef int64_t* out_i
    cdef Admitted* admitted = <Admitted*>calloc(n_queries, sizeof(Admitted))
    cdef float* scores = <float*>malloc(
        n_queries * PRUNE_CHUNK_SIZE * sizeof(float)
    )
    cdef float* lows = <float*>malloc(n_queries * k * sizeof(float))
    cdef int64_t* lows_ids = <int64_t*>calloc(n_queries * k, sizeof(int64_t))
    cdef float* threshold = <float*>malloc(n_queries * sizeof(float))

    if (
        admitted == NULL or scores == NULL or lows == NULL
        or lows_ids == NULL or threshold == NULL
    ):
        for i in range(<Py_ssize_t>n_queries):
            exhaustive[i] = 1
    else:
        for i in range(<Py_ssize_t>n_queries):
            threshold[i] = 1e38 if exhaustive[i] else -1e30
            for j in range(k):
                lows[<size_t>i * k + j] = -1e30

        chunk_start = 0
        while chunk_start < n_database:
            chunk_size = PRUNE_CHUNK_SIZE
            if chunk_start + chunk_size > n_database:
                chunk_size = n_database - chunk_start
            m = <int>chunk_size
            n = <int>n_queries
            kk = <int>d
            lda = <int>d
            ldb = <int>d
            ldc = <int>chunk_size
            sgemm(
                &trans_a, &trans_b, &m, &n, &kk, &alpha,
                <float*>&x_proj[chunk_start, 0], &lda,
                <float*>&q_proj[0, 0], &ldb,
                &beta, scores, &ldc
            )
            for i in prange(<Py_ssize_t>n_queries, schedule="static", nogil=True):
                if exhaustive[i] == 0:
                    scan_bounds(
                        scores + <size_t>i * chunk_size,
                        &x_resid[chunk_start],
                        chunk_size,
                        chunk_start,
                        q_resid[i],
                        q_eps[i],
                        k,
                        max_admit,
                        lows + <size_t>i * k,
                        lows_ids + <size_t>i * k,
                        &threshold[i],
                        &admitted[i],
                        &exhaustive[i]
                    )
            chunk_start += chunk_size

        for i in prange(<Py_ssize_t>n_queries, schedule="dynamic", nogil=True):
            if exhaustive[i] == 0:
                out_d = &distances_out[i, 0]
                out_i = &indices_out[i, 0]
                for j in range(k):
                    out_d[j] = -1e30
                    out_i[j] = -1
                margin = lows[<size_t>i * k] - q_eps[i]
                for j in range(admitted[i].size):
                    if admitted[i].val[j] >= margin:
                        row = <size_t>admitted[i].idx[j]
                        heap_push_one(
                            out_d, out_i, k,
                            fvec_inner_product(
                                &queries[i, 0], &database[row, 0], dim
                            ),
                            <int64_t>row
                        )
                heap_sort_one(out_d, out_i, k)

    if admitted != NULL:
        for i in range(<Py_ssize_t>n_queries):
            free(admitted[i].idx)
            free(admitted[i].val)
    free(admitted)
    free(scores)
    free(lows)
    free(lows_ids)
    free(threshold)


cdef project_rows(rows, basis):
    """Return float32 projections, float32 residual norms rounded up, and row norms."""
    cdef object proj = rows @ basis
    cdef object residual = rows - proj @ basis.T
    cdef object norms = np.linalg.norm(rows, axis=1)
    cdef object resid = (
        np.linalg.norm(residual, axis=1) * (1 + 1e-6) + 1e-9 * norms
    )
    cdef object resid32 = resid.astype(np.float32)
    resid32 = np.where(
        resid32 < resid, np.nextafter(resid32, np.float32(np.inf)), resid32
    )
    return proj.astype(np.float32), resid32, norms


def prepare_pruned_search(const float[:, ::1] database not None):
    """
    Precompute the low-dimensional bound data for pruned search.

    Parameters
    ----------
    database : float32 memoryview (n_database, dim)
        Library vectors (C-contiguous).

    Returns
    -------
    prune : tuple or None
        Opaque data for `search_inner_product_pruned`. None when exhaustive
        search is preferable: library under ``PRUNE_MIN_LIBRARY`` rows, fewer
        than 8 dimensions, non-finite values, or less than ``PRUNE_MIN_ENERGY``
        of the energy in the leading ``PRUNE_DIM`` axes.
    """
    cdef Py_ssize_t n_database = database.shape[0]
    cdef Py_ssize_t dim = database.shape[1]
    cdef Py_ssize_t d = min(PRUNE_DIM, dim // 2)
    cdef Py_ssize_t start
    cdef double norm_max = 0.0

    if n_database < PRUNE_MIN_LIBRARY or d < 4:
        return None

    library = np.asarray(database)
    gram = np.zeros((dim, dim))
    for start in range(0, n_database, 32768):
        rows = library[start:start + 32768].astype(np.float64)
        if not np.isfinite(rows).all():
            return None
        gram += rows.T @ rows
    eigvals, eigvecs = np.linalg.eigh(gram)
    if not (
        eigvals.sum() > 0
        and eigvals[-d:].sum() >= PRUNE_MIN_ENERGY * eigvals.sum()
    ):
        return None

    basis = np.ascontiguousarray(eigvecs[:, ::-1][:, :d])
    x_proj = np.empty((n_database, d), dtype=np.float32)
    x_resid = np.empty(n_database, dtype=np.float32)
    for start in range(0, n_database, 32768):
        rows = library[start:start + 32768].astype(np.float64)
        proj, resid, norms = project_rows(rows, basis)
        x_proj[start:start + len(rows)] = proj
        x_resid[start:start + len(rows)] = resid
        norm_max = max(norm_max, norms.max())
    return basis, x_proj, x_resid, norm_max


def search_inner_product_pruned(
    const float[:, ::1] queries not None,
    const float[:, ::1] database not None,
    prune,
    int k
):
    """
    Search for k-nearest neighbors by inner product with bound-based pruning.

    A low-rank bound discards rows that cannot reach the k-th best score; the
    rest are rescored with the SIMD dot product. Scores match the exhaustive
    search up to float32 rounding, and neighbors differ only among entries tied
    with the k-th score. Non-finite queries, queries that keep too many rows,
    and all queries when k is large use `search_inner_product`.

    Parameters
    ----------
    queries : float32 memoryview (n_queries, dim)
        Query vectors (C-contiguous).
    database : float32 memoryview (n_database, dim)
        Library vectors (C-contiguous).
    prune : tuple
        Output of `prepare_pruned_search` for ``database``.
    k : int
        Number of nearest neighbors.

    Returns
    -------
    distances : float32 array (n_queries, k)
        Inner products (descending order).
    indices : int64 array (n_queries, k)
        Indices of nearest neighbors.
    n_exhaustive : int
        Number of queries that used the exhaustive search.
    """
    cdef Py_ssize_t n_queries = queries.shape[0]
    cdef Py_ssize_t n_database = database.shape[0]
    cdef Py_ssize_t start, stop
    cdef size_t max_admit
    cdef const float[:, ::1] x_proj_view
    cdef const float[::1] x_resid_view
    cdef const float[:, ::1] block_view, q_proj_view
    cdef const float[::1] q_resid_view, q_eps_view
    cdef float[:, ::1] distances_view
    cdef cnp.int64_t[:, ::1] indices_view
    cdef uint8_t[::1] exhaustive_view

    if queries.shape[1] != database.shape[1]:
        raise ValueError(
            f"Dimension mismatch: queries {queries.shape[1]} != "
            f"database {database.shape[1]}"
        )
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if k > n_database:
        raise ValueError(f"k ({k}) cannot be larger than database size ({n_database})")

    basis, x_proj, x_resid, x_norm_max = prune
    x_proj_view = x_proj
    x_resid_view = x_resid
    if k > PRUNE_MAX_K_FRACTION * n_database:
        distances, indices = search_inner_product(queries, database, k)
        return distances, indices, n_queries

    dim = queries.shape[1]
    max_admit = max(
        int(PRUNE_MAX_ADMIT_FRACTION * n_database), PRUNE_MIN_ADMIT_PER_K * k
    )
    # Covers the float32 error of a length-dim dot product (gamma_dim), of the
    # low-dimensional product and of the bound arithmetic, in units of
    # |q| |x|_max; the first two are about 2e-5 for dim = 288.
    eps_rel = max(1e-4, 2.0 * (dim + basis.shape[1] + 8) * 2.0 ** -24)
    queries_array = np.asarray(queries)
    distances = np.empty((n_queries, k), dtype=np.float32)
    indices = np.empty((n_queries, k), dtype=np.int64)
    n_exhaustive = 0
    for start in range(0, n_queries, PRUNE_QUERY_BLOCK):
        stop = min(start + PRUNE_QUERY_BLOCK, n_queries)
        block = queries_array[start:stop]
        finite = np.isfinite(block).all(axis=1)
        rows = np.where(finite[:, None], block, 0).astype(np.float64)
        q_proj, q_resid, norms = project_rows(rows, basis)
        q_eps = (eps_rel * x_norm_max * norms).astype(np.float32)
        q_eps = np.where(
            q_eps < eps_rel * x_norm_max * norms,
            np.nextafter(q_eps, np.float32(np.inf)),
            q_eps,
        )
        exhaustive = (~finite).astype(np.uint8)
        block_d = distances[start:stop]
        block_i = indices[start:stop]
        block_view = block
        q_proj_view = q_proj
        q_resid_view = q_resid
        q_eps_view = q_eps
        distances_view = block_d
        indices_view = block_i
        exhaustive_view = exhaustive
        with nogil:
            search_pruned_block(
                block_view, q_proj_view, q_resid_view, q_eps_view, database,
                x_proj_view, x_resid_view, k, max_admit, distances_view,
                indices_view, exhaustive_view
            )
        flagged = np.flatnonzero(exhaustive)
        if len(flagged) > 0:
            block_d[flagged], block_i[flagged] = search_inner_product(
                np.ascontiguousarray(block[flagged]), database, k
            )
            n_exhaustive += len(flagged)
    return distances, indices, n_exhaustive


@cython.boundscheck(False)
@cython.wraparound(False)
def inner_product_single(
    float[::1] x not None,
    float[::1] y not None
):
    """
    Compute inner product between two vectors using FAISS SIMD.

    Uses AVX2/FMA instructions for 3-4x speedup over naive code.

    Parameters
    ----------
    x, y : float32 memoryviews (d,)
        Input vectors (C-contiguous)

    Returns
    -------
    float
        Inner product
    """
    cdef cnp.npy_intp d = x.shape[0]

    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Dimension mismatch: {x.shape[0]} != {y.shape[0]}")

    cdef float result
    with nogil:
        result = fvec_inner_product(&x[0], &y[0], d)

    return result


@cython.boundscheck(False)
@cython.wraparound(False)
def l2sqr_single(
    float[::1] x not None,
    float[::1] y not None
):
    """
    Compute squared L2 distance using FAISS SIMD.

    Parameters
    ----------
    x, y : float32 memoryviews (d,)
        Input vectors

    Returns
    -------
    float
        Squared L2 distance
    """
    cdef cnp.npy_intp d = x.shape[0]

    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Dimension mismatch: {x.shape[0]} != {y.shape[0]}")

    cdef float result
    with nogil:
        result = fvec_L2sqr(&x[0], &y[0], d)

    return result
