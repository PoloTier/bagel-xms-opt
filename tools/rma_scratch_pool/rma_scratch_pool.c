#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <mpi.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* BAGEL's real-space SMITH backend retains each window's local base until
 * MPI_Win_free. For single-process runs, back large windows with private
 * immediately-unlinked O_TMPFILE regions and optionally recycle freed regions
 * by exact size (BAGEL_RMA_SCRATCH_POOL=1) to eliminate thousands of
 * open/posix_fallocate/mmap/munmap cycles and keep pages warm. */
struct mapping {
    MPI_Win window;
    void *base;
    size_t size;
    struct mapping *next;
};

struct pool_entry {
    void *base;
    size_t size;
    struct pool_entry *next;
};

static struct mapping *head;
static struct pool_entry *pool_head;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static size_t current_bytes, peak_bytes, allocations, frees;
static size_t pooled_bytes, peak_pooled_bytes, peak_total_mapped_bytes, pool_hits, pool_evictions;
static size_t detail_alloc_calls, detail_win_create_calls, detail_munmap_calls;
static double detail_fallocate_mmap_ms, detail_win_create_ms, detail_munmap_ms;
static int pool_cfg_checked = 0;
static int pool_enabled = 0;
static int stats_detail = 0;
static size_t pool_max_bytes = 2048ull * 1024ull * 1024ull;

static double now_ms_pool(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void init_pool_cfg_locked(void) {
    if (pool_cfg_checked) return;
    pool_cfg_checked = 1;
    const char *env = getenv("BAGEL_RMA_SCRATCH_POOL");
    if (env && *env) {
        if (strcmp(env, "1") == 0) {
            pool_enabled = 1;
        } else if (strcmp(env, "0") == 0) {
            pool_enabled = 0;
        } else {
            fprintf(stderr, "BAGEL_RMA_SCRATCH error: BAGEL_RMA_SCRATCH_POOL must be 0 or 1\n");
            fflush(stderr);
            abort();
        }
    }
    const char *det = getenv("BAGEL_RMA_SCRATCH_STATS_DETAIL");
    if (det && strcmp(det, "1") == 0) {
        stats_detail = 1;
    }
    const char *cap = getenv("BAGEL_RMA_SCRATCH_POOL_MAX_MB");
    if (cap && *cap) {
        char *end = NULL;
        errno = 0;
        uintmax_t mb = strtoumax(cap, &end, 10);
        if (errno || *cap == '-' || end == cap || *end) {
            fprintf(stderr, "BAGEL_RMA_SCRATCH error: invalid BAGEL_RMA_SCRATCH_POOL_MAX_MB\n");
            fflush(stderr);
            abort();
        }
        pool_max_bytes = (size_t)mb * 1024ull * 1024ull;
    }
}

static int allocation_error(MPI_Comm comm, const char *what, int error) {
    fprintf(stderr, "BAGEL_RMA_SCRATCH error: %s: %s\n", what, strerror(error));
    fflush(stderr);
    PMPI_Comm_call_errhandler(comm, MPI_ERR_NO_MEM);
    return MPI_ERR_NO_MEM;
}

static void *pop_pooled_locked(size_t size) {
    struct pool_entry **link = &pool_head;
    while (*link) {
        if ((*link)->size == size) {
            struct pool_entry *e = *link;
            *link = e->next;
            pooled_bytes -= e->size;
            ++pool_hits;
            void *base = e->base;
            free(e);
            return base;
        }
        link = &(*link)->next;
    }
    return NULL;
}

int MPI_Win_allocate(MPI_Aint size, int disp_unit, MPI_Info info, MPI_Comm comm,
                     void *baseptr, MPI_Win *win) {
    const char *directory = getenv("BAGEL_RMA_SCRATCH_DIR");
    const char *threshold = getenv("BAGEL_RMA_SCRATCH_MIN_BYTES");
    uintmax_t minimum = 8u * 1024u * 1024u;
    if (directory && *directory && threshold) {
        char *end = NULL;
        errno = 0;
        minimum = strtoumax(threshold, &end, 10);
        if (errno || *threshold == '-' || end == threshold || *end || !minimum)
            return allocation_error(comm, "invalid BAGEL_RMA_SCRATCH_MIN_BYTES", EINVAL);
    }
    if (!directory || !*directory || info != MPI_INFO_NULL || size <= 0 ||
        (uintmax_t)size < minimum || disp_unit <= 0)
        return PMPI_Win_allocate(size, disp_unit, info, comm, baseptr, win);
    int nproc;
    int rc = PMPI_Comm_size(MPI_COMM_WORLD, &nproc);
    if (rc != MPI_SUCCESS) return rc;
    if (nproc != 1) return PMPI_Win_allocate(size, disp_unit, info, comm, baseptr, win);
    rc = PMPI_Comm_size(comm, &nproc);
    if (rc != MPI_SUCCESS) return rc;
    if (nproc != 1) return PMPI_Win_allocate(size, disp_unit, info, comm, baseptr, win);
    if ((uintmax_t)size > SIZE_MAX || (off_t)size != size)
        return allocation_error(comm, "window too large", EOVERFLOW);

    void *base = NULL;
    int reused = 0;
    pthread_mutex_lock(&mutex);
    init_pool_cfg_locked();
    if (pool_enabled) {
        base = pop_pooled_locked((size_t)size);
        reused = (base != NULL);
    }
    pthread_mutex_unlock(&mutex);

    if (!base) {
        double t0 = stats_detail ? now_ms_pool() : 0.0;
        int fd = open(directory, O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0) return allocation_error(comm, "open O_TMPFILE in scratch directory", errno);
        int error;
        do { error = posix_fallocate(fd, 0, (off_t)size); } while (error == EINTR);
        if (error) {
            close(fd);
            return allocation_error(comm, "reserve scratch disk", error);
        }
        base = mmap(NULL, (size_t)size, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
        error = errno;
        close(fd);
        if (base == MAP_FAILED) return allocation_error(comm, "mmap scratch window", error);
        if (stats_detail) {
            double dt = now_ms_pool() - t0;
            pthread_mutex_lock(&mutex);
            detail_fallocate_mmap_ms += dt;
            ++detail_alloc_calls;
            pthread_mutex_unlock(&mutex);
        }
    }

    struct mapping *item = malloc(sizeof(*item));
    if (!item) {
        munmap(base, (size_t)size);
        return allocation_error(comm, "allocate mapping metadata", ENOMEM);
    }
    double tw0 = stats_detail ? now_ms_pool() : 0.0;
    rc = PMPI_Win_create(base, size, disp_unit, info, comm, win);
    if (stats_detail) {
        double dtw = now_ms_pool() - tw0;
        pthread_mutex_lock(&mutex);
        detail_win_create_ms += dtw;
        ++detail_win_create_calls;
        pthread_mutex_unlock(&mutex);
    }
    if (rc != MPI_SUCCESS) {
        free(item);
        munmap(base, (size_t)size);
        return rc;
    }
    *(void **)baseptr = base;
    item->window = *win;
    item->base = base;
    item->size = (size_t)size;
    pthread_mutex_lock(&mutex);
    item->next = head;
    head = item;
    current_bytes += item->size;
    if (peak_bytes < current_bytes) peak_bytes = current_bytes;
    if (peak_total_mapped_bytes < current_bytes + pooled_bytes) {
        peak_total_mapped_bytes = current_bytes + pooled_bytes;
    }
    if (!reused) ++allocations;
    if (allocations + pool_hits == 1) {
        fprintf(stderr, "BAGEL_RMA_SCRATCH active minimum_bytes=%ju directory=%s pool=%d pool_max_mb=%zu\n",
                minimum, directory, pool_enabled, (size_t)(pool_max_bytes / (1024ull * 1024ull)));
        fflush(stderr);
    }
    pthread_mutex_unlock(&mutex);
    return MPI_SUCCESS;
}

int MPI_Win_free(MPI_Win *win) {
    pthread_mutex_lock(&mutex);
    struct mapping **link = &head;
    while (*link && (*link)->window != *win) link = &(*link)->next;
    struct mapping *item = *link;
    if (item) *link = item->next;
    pthread_mutex_unlock(&mutex);
    int rc = PMPI_Win_free(win);
    if (!item) return rc;
    if (rc != MPI_SUCCESS) {
        pthread_mutex_lock(&mutex);
        item->next = head;
        head = item;
        pthread_mutex_unlock(&mutex);
        return rc;
    }

    int kept = 0;
    pthread_mutex_lock(&mutex);
    init_pool_cfg_locked();
    current_bytes -= item->size;
    ++frees;
    if (pool_enabled && item->size <= pool_max_bytes) {
        /* Evict oldest (tail) or head? Keep LIFO head for hot reuse; evict if over cap. */
        while (pooled_bytes + item->size > pool_max_bytes && pool_head) {
            /* Evict tail (LRU) entry */
            struct pool_entry **tail = &pool_head;
            while ((*tail)->next) tail = &(*tail)->next;
            struct pool_entry *ev = *tail;
            *tail = NULL;
            pooled_bytes -= ev->size;
            ++pool_evictions;
            void *ebase = ev->base;
            size_t esize = ev->size;
            free(ev);
            pthread_mutex_unlock(&mutex);
            double tm0 = stats_detail ? now_ms_pool() : 0.0;
            if (munmap(ebase, esize)) {
                perror("BAGEL_RMA_SCRATCH munmap");
                abort();
            }
            pthread_mutex_lock(&mutex);
            if (stats_detail) {
                detail_munmap_ms += now_ms_pool() - tm0;
                ++detail_munmap_calls;
            }
        }
        if (pooled_bytes + item->size <= pool_max_bytes) {
            struct pool_entry *e = malloc(sizeof(*e));
            if (e) {
                e->base = item->base;
                e->size = item->size;
                e->next = pool_head;
                pool_head = e;
            pooled_bytes += e->size;
            if (peak_pooled_bytes < pooled_bytes) peak_pooled_bytes = pooled_bytes;
            if (peak_total_mapped_bytes < current_bytes + pooled_bytes) {
                peak_total_mapped_bytes = current_bytes + pooled_bytes;
            }
            kept = 1;
            }
        }
    }
    pthread_mutex_unlock(&mutex);

    if (!kept) {
        double tm0 = stats_detail ? now_ms_pool() : 0.0;
        if (munmap(item->base, item->size)) {
            perror("BAGEL_RMA_SCRATCH munmap");
            abort();
        }
        if (stats_detail) {
            double dtm = now_ms_pool() - tm0;
            pthread_mutex_lock(&mutex);
            detail_munmap_ms += dtm;
            ++detail_munmap_calls;
            pthread_mutex_unlock(&mutex);
        }
    }
    free(item);
    return MPI_SUCCESS;
}

int MPI_Finalize(void) {
    pthread_mutex_lock(&mutex);
    while (pool_head) {
        struct pool_entry *e = pool_head;
        pool_head = e->next;
        pooled_bytes -= e->size;
        double tm0 = stats_detail ? now_ms_pool() : 0.0;
        if (munmap(e->base, e->size)) {
            perror("BAGEL_RMA_SCRATCH munmap");
            abort();
        }
        if (stats_detail) {
            detail_munmap_ms += now_ms_pool() - tm0;
            ++detail_munmap_calls;
        }
        free(e);
    }
    if (allocations || pool_hits) {
        fprintf(stderr,
                "BAGEL_RMA_SCRATCH totals allocations=%zu frees=%zu pool_hits=%zu pool_evictions=%zu "
                "peak_bytes=%zu peak_pooled_bytes=%zu peak_total_mapped_bytes=%zu live_bytes=%zu\n",
                allocations, frees, pool_hits, pool_evictions, peak_bytes, peak_pooled_bytes, peak_total_mapped_bytes, current_bytes);
        if (stats_detail) {
            fprintf(stderr,
                    "BAGEL_RMA_SCRATCH_DETAIL alloc_calls=%zu fallocate_mmap_ms=%.2f win_calls=%zu win_create_ms=%.2f munmap_calls=%zu munmap_ms=%.2f\n",
                    detail_alloc_calls, detail_fallocate_mmap_ms,
                    detail_win_create_calls, detail_win_create_ms,
                    detail_munmap_calls, detail_munmap_ms);
        }
        fflush(stderr);
    }
    pthread_mutex_unlock(&mutex);
    return PMPI_Finalize();
}
