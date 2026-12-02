/* r4d_host_ngram.cpp -- host embed_lookup_q with per-row scales, row cache, and direct I/O.
 *
 * Pure host C++20 (no ROCm headers, no -luring dependency). Serves RAD_DOMAIN_HOST
 * embed_lookup_q for:
 *   - E4M3 codes with a single BF16/F32 table scale
 *   - E4M3 codes with per-row [n_vocab, 1] BF16 or F32 scales
 *   - Plain BF16 tables with no scale
 *
 * File-backed tables (located via /proc/self/maps) go through an 8-way CLOCK RowCache and
 * aligned O_DIRECT reads via raw Linux io_uring syscalls, falling back to pread when io_uring
 * is unavailable. Memory-backed tables and non-standard tensor layouts fall back cleanly.
 */
#include "r4d_host_ngram.h"

#include "rad_plugin.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

/* -------------------------------------------------------------------------- tensor helpers */

inline int64_t numel(const RadTensor* t) {
    if (!t || !t->data || t->rank == 0) return 0;
    int64_t n = 1;
    for (uint32_t i = 0; i < t->rank; ++i) n *= t->shape[i];
    return n;
}

inline int64_t laststride(const RadTensor* t) {
    return (t && t->rank > 0) ? t->stride[t->rank - 1] : 1;
}

inline int64_t offlin(const RadTensor* t, int64_t lin) {
    if (!t || t->rank == 0) return lin;
    if (rad_tensor_is_contiguous(t)) return lin;
    int64_t off = 0;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        const int64_t s = t->shape[i];
        if (s <= 0) return 0;
        off += (lin % s) * t->stride[i];
        lin /= s;
    }
    return off;
}

inline int64_t rowoff(const RadTensor* t, int64_t r, int64_t cols) {
    if (t->rank >= 2 && t->shape[t->rank - 1] == cols) {
        int64_t off = 0;
        for (int i = (int)t->rank - 2; i >= 0; --i) {
            const int64_t s = t->shape[i];
            if (s <= 0) return 0;
            off += (r % s) * t->stride[i];
            r /= s;
        }
        return off;
    }
    return r * cols;
}

inline const RadParam* p_find(const RadArgs* a, const char* k) {
    return a ? rad_param_find(a->p, a->n_p, k) : nullptr;
}

inline long long p_int(const RadArgs* a, const char* k, long long dflt) {
    const RadParam* p = p_find(a, k);
    if (!p) return dflt;
    if (p->kind == RAD_P_INT) return p->ival;
    if (p->kind == RAD_P_RANGE) return p->ihi;
    if (p->kind == RAD_P_STR && p->sval) return std::strtoll(p->sval, nullptr, 10);
    return dflt;
}

inline int64_t ld_int_dt(uint32_t dt, const void* p, int64_t i) {
    switch (dt) {
        case RAD_I32:  return (int64_t)((const int32_t*)p)[i];
        case RAD_U32:  return (int64_t)((const uint32_t*)p)[i];
        case RAD_I64:  return ((const int64_t*)p)[i];
        case RAD_I16:  return (int64_t)((const int16_t*)p)[i];
        case RAD_I8:   return (int64_t)((const int8_t*)p)[i];
        case RAD_U8:   return (int64_t)((const uint8_t*)p)[i];
        case RAD_BOOL: return ((const uint8_t*)p)[i] ? 1 : 0;
        case RAD_F32:  return (int64_t)((const float*)p)[i];
        default:       return 0;
    }
}

inline int64_t ldi(const RadTensor* t, int64_t off) {
    return ld_int_dt(t->dtype, t->data, off);
}

inline float ldt(const RadTensor* t, int64_t off) {
    return rad_load_f32(t->data, t->dtype, off);
}

inline const void* byte_at(const void* base, uint32_t dt, int64_t i) {
    const uint8_t* b = (const uint8_t*)base;
    const int bits = rad_dtype_bits(dt);
    if (bits == 4) return b + (i >> 1);
    if (bits == 2) return b + (i >> 2);
    return b + i * (size_t)(bits / 8);
}

/* -------------------------------------------------------------------------- row decode types */

struct RowScale {
    const int32_t*  ids    = nullptr;
    int64_t         voff   = 0;
    const uint16_t* out    = nullptr;
    int64_t         x_ld   = 0;
    const void*     scale  = nullptr;
    uint32_t        dtype  = 0;
    int64_t         stride = 1;
};

struct DecodeTab {
    uint16_t        lut[256]{};
    const RowScale* per_row = nullptr;
};

typedef void (*RowDecode)(const uint8_t* const* src, uint16_t* const* dst, int64_t count,
                          int64_t n, const DecodeTab* tab);

struct RowGather {
    const int32_t*  ids        = nullptr;
    int64_t         M          = 0;
    const uint8_t*  tab        = nullptr;
    int64_t         n_vocab    = 0;
    int64_t         n_embd     = 0;
    int64_t         voff       = 0;
    int64_t         row_bytes  = 0;
    float           scale      = 1.0f;
    uint16_t*       out        = nullptr;
    int64_t         x_ld       = 0;
    const int32_t*  ahead      = nullptr;
    int64_t         n_ahead    = 0;
    int             rank       = 0;
    int             world_size = 1;
    const RowScale* row_scale  = nullptr;
};

/* -------------------------------------------------------------------------- direct I/O + cache */

constexpr long long kPrefetchRows = 8;

struct SpanRead {
    long long m;
    uint64_t  key;
    int64_t   slot;
};

struct Gather {
    std::vector<int64_t>        slot;
    std::vector<uint8_t>        kind;
    std::vector<SpanRead>       reads;
    std::vector<long long>      waits;
    std::vector<long long>      later;
    std::vector<long long>      again;
    std::vector<const uint8_t*> src;
    std::vector<uint16_t*>      dst;
    std::vector<long long>      dm;
    std::vector<uint64_t>       dw;
    std::vector<const uint8_t*> bsrc;
    std::vector<uint16_t*>      bdst;
    uint8_t*                    bounce       = nullptr;
    size_t                      bounce_bytes = 0;
    size_t                      bounce_align = 0;

    enum : uint8_t { PAD = 16, DONE };

    uint8_t* bounce_for(size_t bytes, size_t align) {
        if (align < 4096) align = 4096;
        if (bytes == 0) bytes = align;
        if (bytes > bounce_bytes || align > bounce_align) {
            std::free(bounce);
            const size_t sz = (bytes + align - 1) & ~(align - 1);
            bounce = static_cast<uint8_t*>(std::aligned_alloc(align, sz));
            bounce_bytes = bounce ? sz : 0;
            bounce_align = bounce ? align : 0;
        }
        return bounce;
    }
    ~Gather() { std::free(bounce); }
};

inline Gather& gather_state() {
    static thread_local Gather g;
    return g;
}

#if defined(__linux__)

struct TableFile {
    const uint8_t* lo    = nullptr;
    const uint8_t* hi    = nullptr;
    int            fd    = -1;
    long long      off   = 0;
    long long      align = 0;
};

long long direct_granule(const TableFile& t, const uint8_t* p, long long n, unsigned long long ino,
                         const char* path, const char** why) {
    struct statx sx;
    std::memset(&sx, 0, sizeof sx);
    if (::statx(t.fd, "", AT_EMPTY_PATH, STATX_INO | STATX_DIOALIGN, &sx) != 0) {
        *why = std::strerror(errno);
        return 0;
    }
    if (!(sx.stx_mask & STATX_INO) || sx.stx_ino != ino) {
        *why = "the file opened is not the one mapped";
        return 0;
    }
    const bool reported = (sx.stx_mask & STATX_DIOALIGN) != 0;
    if (reported && sx.stx_dio_offset_align == 0) {
        *why = "the filesystem says this file has no direct I/O";
        return 0;
    }
    const long long a = !reported ? (long long)sx.stx_blksize
                      : sx.stx_dio_offset_align > sx.stx_dio_mem_align
                      ? (long long)sx.stx_dio_offset_align : (long long)sx.stx_dio_mem_align;
    if (a <= 0 || (a & (a - 1))) {
        *why = reported ? "the filesystem direct-I/O alignment is not a power of two"
                        : "the filesystem reports no direct-I/O alignment, and its block size is "
                          "not a power of two";
        return 0;
    }

    const long long tab_lo = t.off + (long long)(p - t.lo);
    long long o = (tab_lo + a - 1) & ~(a - 1);
    if ((o / a) % 2 == 0) o += a;
    if (o + a > tab_lo + n) {
        *why = "the table is smaller than one direct read";
        return 0;
    }
    uint8_t* buf = static_cast<uint8_t*>(std::aligned_alloc((size_t)(2 * a), (size_t)(2 * a)));
    if (!buf) {
        *why = "no memory for a read";
        return 0;
    }
    const ssize_t got = ::pread(t.fd, buf + a, (size_t)a, (off_t)o);
    const int e = errno;
    const bool same = got == a && std::memcmp(buf + a, t.lo + (o - t.off), (size_t)a) == 0;
    std::free(buf);
    if (!same) {
        *why = got < 0  ? std::strerror(e)
             : got != a ? "a read of one granule came back short"
                        : "a read returned other bytes than the mapping holds";
        return 0;
    }
    if (!reported)
        std::fprintf(stderr, "libr4d_hy4flash: %s: the filesystem reports no direct-I/O alignment, "
                     "so the n-gram table is read in spans of its block size, %lld bytes\n",
                     path, a);
    return a;
}

const TableFile* table_file(const uint8_t* p, long long n, int* err) {
    static std::mutex mu;
    static std::vector<std::unique_ptr<TableFile>> known;
    std::lock_guard<std::mutex> lk(mu);
    for (const auto& t : known)
        if (p >= t->lo && p + n <= t->hi) return t.get();

    auto t = std::make_unique<TableFile>();
    t->lo = p;
    t->hi = p + n;
    std::FILE* f = std::fopen("/proc/self/maps", "re");
    if (!f) { *err = RAD_E_IO; return nullptr; }
    char line[4352];
    bool found = false;
    uintptr_t end = 0;
    unsigned long long ino = 0, next_off = 0;
    std::string path;
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long lo = 0, hi = 0, off = 0, inode = 0;
        char perms[8];
        unsigned dmaj = 0, dmin = 0;
        int at = 0;
        if (std::sscanf(line, "%llx-%llx %7s %llx %x:%x %llu %n", &lo, &hi, perms, &off, &dmaj,
                        &dmin, &inode, &at) < 7)
            continue;
        std::string name(line + at);
        while (!name.empty() && (name.back() == '\n' || name.back() == ' ')) name.pop_back();
        if (!found) {
            if ((uintptr_t)p < lo || (uintptr_t)p >= hi) continue;
            if (inode == 0 || name.empty() || name[0] != '/') break;
            found = true;
            t->lo = (const uint8_t*)(uintptr_t)lo;
            t->off = (long long)off;
            end = (uintptr_t)hi;
            ino = inode;
            next_off = off + (hi - lo);
            path = name;
        } else if ((uintptr_t)lo == end && inode == ino && name == path && off == next_off) {
            end = (uintptr_t)hi;
            next_off = off + (hi - lo);
        } else {
            break;
        }
        if ((uintptr_t)(p + n) <= end) break;
    }
    std::fclose(f);
    if (found) {
        if ((uintptr_t)(p + n) > end) { *err = RAD_E_IO; return nullptr; }
        t->hi = (const uint8_t*)end;
        t->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        const char* why = t->fd < 0 ? std::strerror(errno) : nullptr;
        if (t->fd >= 0) t->align = direct_granule(*t, p, n, ino, path.c_str(), &why);
        if (t->align == 0) {
            std::fprintf(stderr, "libr4d_hy4flash: %s cannot be read with direct I/O (%s); "
                         "the n-gram table requires a local filesystem with direct I/O\n",
                         path.c_str(), why);
            if (t->fd >= 0) ::close(t->fd);
            *err = RAD_E_UNSUPPORTED;
            return nullptr;
        }
    }
    known.push_back(std::move(t));
    return known.back().get();
}

struct RowCache {
    static constexpr int      kWays = 8;
    static constexpr uint64_t kRows = 1ull << 19;
    enum : uint64_t { EMPTY = 0, LOADING = 1, READY = 2 };

    const TableFile*       tf       = nullptr;
    long long              n        = 0;
    uint64_t               set_mask = 0;
    std::atomic<uint64_t>* word     = nullptr;
    std::atomic<uint8_t>*  ref      = nullptr;
    std::atomic<uint8_t>*  hand     = nullptr;
    uint8_t*               data     = nullptr;
    std::atomic<uint32_t>  published{0};

    static uint64_t ready(uint64_t key) { return key << 10 | READY; }

    static uint64_t mix(uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27; x *= 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    const void* set_line(uint64_t key) const { return &word[(mix(key) & set_mask) * kWays]; }

    enum Found { HIT, CLAIMED, MINE, THEIRS, NONE };

    Found find_or_claim(uint64_t key, uint64_t me, int64_t* slot) {
        const uint64_t set = mix(key) & set_mask;
        const uint64_t s0  = set * kWays;
        for (;;) {
            int64_t  victim = -1;
            uint64_t vw     = 0;
            for (int w = 0; w < kWays; ++w) {
                const uint64_t x = word[s0 + w].load(std::memory_order_acquire);
                if (x != EMPTY && (x >> 10) == key) {
                    *slot = (int64_t)(s0 + w);
                    if ((x & 3) == READY) {
                        ref[s0 + w].store(1, std::memory_order_relaxed);
                        return HIT;
                    }
                    return ((x >> 2) & 255) == me ? MINE : THEIRS;
                }
                if (x == EMPTY && victim < 0) victim = (int64_t)(s0 + w);
            }
            for (int k = 0; victim < 0 && k < 2 * kWays; ++k) {
                const uint8_t  h = hand[set].load(std::memory_order_relaxed);
                hand[set].store((uint8_t)((h + 1) % kWays), std::memory_order_relaxed);
                const uint64_t s = s0 + h % kWays;
                const uint64_t x = word[s].load(std::memory_order_acquire);
                if ((x & 3) != READY) continue;
                if (ref[s].load(std::memory_order_relaxed)) {
                    ref[s].store(0, std::memory_order_relaxed);
                    continue;
                }
                victim = (int64_t)s;
                vw = x;
            }
            if (victim < 0) { *slot = -1; return NONE; }
            if (word[victim].compare_exchange_strong(vw, key << 10 | me << 2 | LOADING,
                                                     std::memory_order_acq_rel)) {
                std::atomic_thread_fence(std::memory_order_release);
                *slot = victim;
                return CLAIMED;
            }
        }
    }

    Found lookup(uint64_t key, int64_t* slot) const {
        const uint64_t set = mix(key) & set_mask;
        const uint64_t s0  = set * kWays;
        for (int w = 0; w < kWays; ++w) {
            const uint64_t x = word[s0 + w].load(std::memory_order_acquire);
            if (x != EMPTY && (x >> 10) == key) {
                *slot = (int64_t)(s0 + w);
                return (x & 3) == READY ? HIT : THEIRS;
            }
        }
        *slot = -1;
        return NONE;
    }
};

template <class T>
T* anon_array(size_t count) {
    void* p = mmap(nullptr, count * sizeof(T), PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? nullptr : static_cast<T*>(p);
}

RowCache* row_cache(const TableFile* tf, long long n) {
    static std::mutex mu;
    static std::vector<std::unique_ptr<RowCache>> caches;
    std::lock_guard<std::mutex> lk(mu);
    for (const auto& c : caches)
        if (c->tf == tf && c->n == n) return c.get();
    auto c = std::make_unique<RowCache>();
    c->tf       = tf;
    c->n        = n;
    c->set_mask = RowCache::kRows / RowCache::kWays - 1;
    c->word     = anon_array<std::atomic<uint64_t>>(RowCache::kRows);
    c->ref      = anon_array<std::atomic<uint8_t>>(RowCache::kRows);
    c->hand     = anon_array<std::atomic<uint8_t>>(RowCache::kRows / RowCache::kWays);
    c->data     = anon_array<uint8_t>(RowCache::kRows * (size_t)n);
    if (!c->word || !c->ref || !c->hand || !c->data) return nullptr;
    caches.push_back(std::move(c));
    return caches.back().get();
}

inline uint64_t owner_tag() {
    struct Pool {
        std::mutex mu;
        std::vector<uint32_t> free;
        uint32_t next = 0;
    };
    static Pool& pool = *new Pool;
    struct Tag {
        uint32_t v = 0;
        Tag() {
            std::lock_guard<std::mutex> lk(pool.mu);
            if (!pool.free.empty()) { v = pool.free.back(); pool.free.pop_back(); }
            else if (pool.next < 255) v = ++pool.next;
        }
        ~Tag() {
            if (!v) return;
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.free.push_back(v);
        }
    };
    static thread_local const Tag me;
    return me.v;
}

int ring_errno();

inline bool ring_sync_mode() {
    static const bool sync = ring_errno() != 0;
    return sync;
}

struct ReadRing {
    static constexpr unsigned kEntries = 4096;
    int           fd       = -1;
    unsigned      entries  = 0;
    unsigned     *sq_tail  = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    unsigned     *cq_head  = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_sqe *sqes     = nullptr;
    io_uring_cqe *cqes     = nullptr;
    void         *sq_ring  = nullptr, *cq_ring = nullptr;
    size_t        sq_sz = 0, cq_sz = 0, sqe_sz = 0;
    int           err      = 0;

    bool init() {
        io_uring_params p;
        std::memset(&p, 0, sizeof p);
        p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
        const long r = syscall(__NR_io_uring_setup, kEntries, &p);
        if (r < 0) { err = errno; entries = 1; return false; }
        fd      = (int)r;
        entries = p.sq_entries;
        sq_sz   = p.sq_off.array + (size_t)p.sq_entries * sizeof(unsigned);
        cq_sz   = p.cq_off.cqes  + (size_t)p.cq_entries * sizeof(io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
            cq_sz = sq_sz;
        }
        sq_ring = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                       fd, IORING_OFF_SQ_RING);
        if (sq_ring == MAP_FAILED) { err = errno; sq_ring = nullptr; shut(); return false; }
        cq_ring = (p.features & IORING_FEAT_SINGLE_MMAP)
                ? sq_ring
                : mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                       fd, IORING_OFF_CQ_RING);
        if (cq_ring == MAP_FAILED) { err = errno; cq_ring = nullptr; shut(); return false; }
        sqe_sz = (size_t)p.sq_entries * sizeof(io_uring_sqe);
        sqes   = (io_uring_sqe*)mmap(nullptr, sqe_sz, PROT_READ | PROT_WRITE,
                                     MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) { err = errno; sqes = nullptr; shut(); return false; }
        sq_tail  = (unsigned*)((char*)sq_ring + p.sq_off.tail);
        sq_mask  = (unsigned*)((char*)sq_ring + p.sq_off.ring_mask);
        sq_array = (unsigned*)((char*)sq_ring + p.sq_off.array);
        cq_head  = (unsigned*)((char*)cq_ring + p.cq_off.head);
        cq_tail  = (unsigned*)((char*)cq_ring + p.cq_off.tail);
        cq_mask  = (unsigned*)((char*)cq_ring + p.cq_off.ring_mask);
        cqes     = (io_uring_cqe*)((char*)cq_ring + p.cq_off.cqes);
        return true;
    }

    void shut() {
        if (sqes    && sqes    != MAP_FAILED) munmap(sqes, sqe_sz);
        if (cq_ring && cq_ring != sq_ring)    munmap(cq_ring, cq_sz);
        if (sq_ring)                          munmap(sq_ring, sq_sz);
        if (fd >= 0)                          ::close(fd);
        sqes = nullptr; sq_ring = cq_ring = nullptr; fd = -1;
    }
    ~ReadRing() { shut(); }

    int read_spans(const TableFile& tf, const SpanRead* r, unsigned count, long long n,
                   long long stride, uint8_t* bounce) {
        const long long A = tf.align;
        if (ring_sync_mode()) {
            for (unsigned i = 0; i < count; ++i) {
                const long long a   = (long long)r[i].key & ~(A - 1);
                const long long len = (((long long)r[i].key + n + A - 1) & ~(A - 1)) - a;
                uint8_t* dst = bounce + (size_t)i * stride;
                for (long long off = 0; off < len;) {
                    const ssize_t got = ::pread(tf.fd, dst + off, (size_t)(len - off),
                                                (off_t)(a + off));
                    if (got <= 0) return RAD_E_IO;
                    off += got;
                }
            }
            return RAD_OK;
        }
        unsigned tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        for (unsigned i = 0; i < count; ++i) {
            const long long a = (long long)r[i].key & ~(A - 1);
            const long long e = ((long long)r[i].key + n + A - 1) & ~(A - 1);
            const unsigned idx = tail & *sq_mask;
            io_uring_sqe* s = &sqes[idx];
            std::memset(s, 0, sizeof *s);
            s->opcode    = IORING_OP_READ;
            s->fd        = tf.fd;
            s->off       = (uint64_t)a;
            s->addr      = (uint64_t)(uintptr_t)(bounce + (size_t)i * stride);
            s->len       = (unsigned)(e - a);
            s->user_data = (uint64_t)(e - a);
            sq_array[idx] = idx;
            ++tail;
        }
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
        int status = RAD_OK;
        unsigned to_submit = count, got = 0;
        while (got < count) {
            const long rc = syscall(__NR_io_uring_enter, fd, to_submit, count - got,
                                    IORING_ENTER_GETEVENTS, nullptr, (size_t)0);
            if (rc < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) return RAD_E_IO;
            if (rc > 0) to_submit -= (unsigned)rc < to_submit ? (unsigned)rc : to_submit;
            unsigned h = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            const unsigned tl = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            for (; h != tl; ++h, ++got) {
                const io_uring_cqe& c = cqes[h & *cq_mask];
                if (c.res < 0 || (uint64_t)c.res != c.user_data) status = RAD_E_IO;
            }
            __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
        }
        return status;
    }
};

inline ReadRing* read_ring(int* why) {
    static thread_local bool tried = false;
    static thread_local int  err   = 0;
    static thread_local std::unique_ptr<ReadRing> r;
    if (!tried) {
        tried = true;
        std::unique_ptr<ReadRing> p(new ReadRing());
        if (p->init()) r = std::move(p);
        else {
            err = p->err ? p->err : EIO;
            if (ring_sync_mode()) r = std::move(p);
        }
    }
    if (!r && why) *why = err;
    return r.get();
}

std::string ring_refusal(int e) {
    std::string s = "libr4d_hy4flash: the n-gram table is read through io_uring, and this "
                    "process cannot make a ring (" + std::string(std::strerror(e)) + "). ";
    if (e == EPERM || e == EACCES)
        s += "Container seccomp or kernel.io_uring_disabled refuses io_uring.";
    else if (e == ENOSYS)
        s += "This kernel is built without io_uring.";
    else if (e == EINVAL)
        s += "The ring requires IORING_SETUP_SINGLE_ISSUER and IORING_SETUP_DEFER_TASKRUN.";
    else if (e == ENOMEM)
        s += "The kernel refused the ring memory against the locked-memory limit.";
    return s;
}

int ring_errno() {
    static const int e = [] {
        ReadRing r;
        return r.init() ? 0 : (r.err ? r.err : EIO);
    }();
    return e;
}

std::atomic<uint64_t> g_rows_read{0};

int read_and_publish(const TableFile& tf, RowCache& rc, ReadRing& rr, Gather& g,
                     const SpanRead* reads, size_t total, long long n, long long ne,
                     RowDecode decode, const DecodeTab* lut, uint16_t* out, long long x_ld) {
    const long long A      = tf.align;
    const long long stride = ((n + A - 1) / A + 1) * A;
    for (size_t b = 0; b < total;) {
        const unsigned cnt = (unsigned)(total - b < rr.entries ? total - b : rr.entries);
        uint8_t* bounce = g.bounce_for((size_t)cnt * (size_t)stride, (size_t)A);
        const int rs = bounce ? rr.read_spans(tf, &reads[b], cnt, n, stride, bounce) : RAD_E_NOMEM;
        if (rs != RAD_OK) {
            for (size_t i = b; i < total; ++i)
                if (reads[i].slot >= 0)
                    rc.word[reads[i].slot].store(RowCache::EMPTY, std::memory_order_release);
            rc.published.fetch_add(1, std::memory_order_release);
            rc.published.notify_all();
            return rs;
        }
        g_rows_read.fetch_add(cnt, std::memory_order_relaxed);
        g.bsrc.clear();
        g.bdst.clear();
        for (unsigned i = 0; i < cnt; ++i) {
            const SpanRead& r = reads[b + i];
            const uint8_t* row = bounce + (size_t)i * stride + (r.key & (uint64_t)(A - 1));
            if (r.slot < 0) {
                g.bsrc.push_back(row);
                g.bdst.push_back(out + r.m * x_ld);
                continue;
            }
            std::memcpy(rc.data + (size_t)r.slot * (size_t)n, row, (size_t)n);
            rc.ref[r.slot].store(1, std::memory_order_relaxed);
            rc.word[r.slot].store(RowCache::ready(r.key), std::memory_order_release);
        }
        rc.published.fetch_add(1, std::memory_order_release);
        rc.published.notify_all();
        if (!g.bsrc.empty()) decode(g.bsrc.data(), g.bdst.data(), (int64_t)g.bsrc.size(), ne, lut);
        b += cnt;
    }
    return RAD_OK;
}

constexpr long long kOnDemandMaxRows = 4096;

std::atomic<int>      g_urgent_reads{0};
std::atomic<uint64_t> g_reader_tag{0};

struct UrgentReads {
    UrgentReads() { g_urgent_reads.fetch_add(1, std::memory_order_acq_rel); }
    ~UrgentReads() {
        if (g_urgent_reads.fetch_sub(1, std::memory_order_acq_rel) == 1)
            g_urgent_reads.notify_all();
    }
};

int gather_ondemand(const TableFile& tf, RowCache& rc, ReadRing& rr, const RowGather& q,
                    RowDecode decode, const DecodeTab* lut) {
    Gather& g = gather_state();
    const uint64_t me = owner_tag();
    if (!me) return RAD_E_UNSUPPORTED;
    const long long M = q.M, n = q.row_bytes, ne = q.n_embd, x_ld = q.x_ld;
    const long long base = tf.off + (long long)(q.tab - tf.lo);
    auto row_of = [&](long long m) { return (long long)q.ids[m] - q.voff; };
    auto pad    = [&](long long id) { return id < 0 || id >= q.n_vocab; };
    auto key_of = [&](long long m) { return (uint64_t)(base + row_of(m) * n); };

    g.src.clear();
    g.dst.clear();
    g.dm.clear();
    g.dw.clear();
    g.slot.resize((size_t)M);
    g.reads.clear();
    g.again.clear();
    g.waits.clear();
    g.later.clear();
    const uint64_t reader = g_reader_tag.load(std::memory_order_acquire);
    auto hit = [&](long long m, int64_t s, uint64_t key) {
        g.src.push_back(rc.data + (size_t)s * (size_t)n);
        g.dst.push_back(q.out + m * x_ld);
        g.dm.push_back(m);
        g.dw.push_back(RowCache::ready(key));
    };
    auto theirs_waits = [&](int64_t s) {
        return s >= 0 && ((rc.word[s].load(std::memory_order_acquire) >> 2) & 255) != reader;
    };
    auto claim = [&](long long m) {
        const uint64_t key = key_of(m);
        int64_t s = -1;
        const RowCache::Found f = rc.find_or_claim(key, me, &s);
        g.slot[m] = s;
        if (f == RowCache::HIT) hit(m, s, key);
        else if (f == RowCache::THEIRS && theirs_waits(s)) g.waits.push_back(m);
        else g.reads.push_back({m, key, f == RowCache::CLAIMED ? s : -1});
    };

    const long long share = q.world_size > 1 ? q.world_size : 1;
    for (long long m = 0; m < M; ++m) {
        if (pad(row_of(m))) {
            std::memset(q.out + m * x_ld, 0, (size_t)ne * sizeof(uint16_t));
            continue;
        }
        if (m % share == q.rank % share) { claim(m); continue; }
        const uint64_t key = key_of(m);
        int64_t s = -1;
        const RowCache::Found f = rc.lookup(key, &s);
        g.slot[m] = s;
        if (f == RowCache::HIT) {
            rc.ref[s].store(1, std::memory_order_relaxed);
            hit(m, s, key);
        } else if (f == RowCache::THEIRS && theirs_waits(s)) {
            g.waits.push_back(m);
        } else {
            g.later.push_back(m);
        }
    }
    const UrgentReads urgent;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            g.reads.clear();
            for (long long m : g.later) claim(m);
        }
        if (g.reads.empty()) continue;
        const int rs = read_and_publish(tf, rc, rr, g, g.reads.data(), g.reads.size(), n, ne,
                                        decode, lut, q.out, x_ld);
        if (rs != RAD_OK) return rs;
        for (const SpanRead& r : g.reads) {
            if (r.slot < 0) continue;
            g.src.push_back(rc.data + (size_t)r.slot * (size_t)n);
            g.dst.push_back(q.out + r.m * x_ld);
            g.dm.push_back(r.m);
            g.dw.push_back(RowCache::ready(r.key));
        }
    }
    while (!g.waits.empty()) {
        const uint32_t e = rc.published.load(std::memory_order_acquire);
        size_t keep = 0;
        for (long long m : g.waits) {
            const uint64_t key = key_of(m);
            const uint64_t x   = rc.word[g.slot[m]].load(std::memory_order_acquire);
            if (x == RowCache::ready(key)) {
                g.src.push_back(rc.data + (size_t)g.slot[m] * (size_t)n);
                g.dst.push_back(q.out + m * x_ld);
                g.dm.push_back(m);
                g.dw.push_back(x);
                continue;
            }
            if ((x & 3) == RowCache::LOADING && (x >> 10) == key) { g.waits[keep++] = m; continue; }
            g.again.push_back(m);
        }
        g.waits.resize(keep);
        if (keep) rc.published.wait(e, std::memory_order_acquire);
    }
    if (!g.src.empty()) {
        decode(g.src.data(), g.dst.data(), (int64_t)g.src.size(), ne, lut);
        std::atomic_thread_fence(std::memory_order_acquire);
        for (size_t i = 0; i < g.dm.size(); ++i)
            if (rc.word[g.slot[g.dm[i]]].load(std::memory_order_relaxed) != g.dw[i])
                g.again.push_back(g.dm[i]);
    }
    if (g.again.empty()) return RAD_OK;
    g.reads.clear();
    for (long long m : g.again) g.reads.push_back({m, key_of(m), -1});
    return read_and_publish(tf, rc, rr, g, g.reads.data(), g.reads.size(), n, ne, decode, lut,
                            q.out, x_ld);
}

int gather_rows(const TableFile& tf, RowCache& rc, ReadRing& rr, const RowGather& q,
                long long first, RowDecode decode, const DecodeTab* lut) {
    if (q.M <= kOnDemandMaxRows) return gather_ondemand(tf, rc, rr, q, decode, lut);
    Gather& g = gather_state();
    const uint64_t me = owner_tag();
    if (!me) return RAD_E_UNSUPPORTED;
    const long long M = q.M, n = q.row_bytes, ne = q.n_embd, x_ld = q.x_ld;
    const long long base = tf.off + (long long)(q.tab - tf.lo);
    auto row_of = [&](long long m) { return (long long)q.ids[m] - q.voff; };
    auto pad    = [&](long long id) { return id < 0 || id >= q.n_vocab; };
    auto key_of = [&](long long m) { return (uint64_t)(base + row_of(m) * n); };
    auto at     = [&](long long j) { return first + j < M ? first + j : first + j - M; };

    g.slot.resize((size_t)M);
    g.kind.resize((size_t)M);
    g.reads.clear();
    g.waits.clear();
    g.again.clear();

    for (long long j = 0; j < M; ++j) {
        if (j + kPrefetchRows < M) {
            const long long mp = at(j + kPrefetchRows);
            if (!pad(row_of(mp))) __builtin_prefetch(rc.set_line(key_of(mp)));
        }
        const long long m = at(j);
        if (pad(row_of(m))) { g.kind[m] = Gather::PAD; continue; }
        const uint64_t key = key_of(m);
        int64_t s = -1;
        const RowCache::Found f = rc.find_or_claim(key, me, &s);
        g.slot[m] = s;
        g.kind[m] = (uint8_t)f;
        if (f == RowCache::CLAIMED)     g.reads.push_back({m, key, s});
        else if (f == RowCache::NONE) { g.reads.push_back({m, key, -1}); g.kind[m] = Gather::DONE; }
        else if (f == RowCache::THEIRS) g.waits.push_back(m);
    }

    const int rs = read_and_publish(tf, rc, rr, g, g.reads.data(), g.reads.size(), n, ne, decode,
                                    lut, q.out, x_ld);
    if (rs != RAD_OK) return rs;

    while (!g.waits.empty()) {
        const uint32_t e = rc.published.load(std::memory_order_acquire);
        size_t keep = 0;
        for (long long m : g.waits) {
            const uint64_t key = key_of(m);
            const uint64_t x   = rc.word[g.slot[m]].load(std::memory_order_acquire);
            if (x == RowCache::ready(key)) continue;
            if ((x & 3) == RowCache::LOADING && (x >> 10) == key) { g.waits[keep++] = m; continue; }
            g.again.push_back(m);
            g.kind[m] = Gather::DONE;
        }
        g.waits.resize(keep);
        if (keep) rc.published.wait(e, std::memory_order_acquire);
    }

    g.src.clear();
    g.dst.clear();
    g.dm.clear();
    g.dw.clear();
    for (long long m = 0; m < M; ++m) {
        uint16_t* dst = q.out + m * x_ld;
        const uint8_t k = g.kind[m];
        if (k == Gather::PAD)  { std::memset(dst, 0, (size_t)ne * sizeof(uint16_t)); continue; }
        if (k == Gather::DONE) continue;
        const int64_t  s  = g.slot[m];
        const uint64_t w1 = rc.word[s].load(std::memory_order_acquire);
        if (w1 != RowCache::ready(key_of(m))) { g.again.push_back(m); continue; }
        g.src.push_back(rc.data + (size_t)s * (size_t)n);
        g.dst.push_back(dst);
        g.dm.push_back(m);
        g.dw.push_back(w1);
    }
    if (!g.src.empty()) decode(g.src.data(), g.dst.data(), (int64_t)g.src.size(), ne, lut);
    std::atomic_thread_fence(std::memory_order_acquire);
    for (size_t i = 0; i < g.dm.size(); ++i)
        if (rc.word[g.slot[g.dm[i]]].load(std::memory_order_relaxed) != g.dw[i])
            g.again.push_back(g.dm[i]);

    if (g.again.empty()) return RAD_OK;
    g.reads.clear();
    for (long long m : g.again) g.reads.push_back({m, key_of(m), -1});
    return read_and_publish(tf, rc, rr, g, g.reads.data(), g.reads.size(), n, ne, decode, lut,
                            q.out, x_ld);
}

constexpr long long kAheadRows   = (long long)(RowCache::kRows / 4);
constexpr size_t    kJobRows     = 8192;
constexpr size_t    kReaderBatch = 128;

int stream_publish(const TableFile& tf, RowCache& rc, ReadRing& rr, Gather& g,
                   const SpanRead* reads, size_t total, long long n, size_t depth) {
    if (total == 0) return RAD_OK;
    const long long A      = tf.align;
    const long long stride = ((n + A - 1) / A + 1) * A;
    if (depth > rr.entries) depth = rr.entries;
    if (depth > 0xffff) depth = 0xffff;
    static thread_local std::vector<uint32_t> freebuf;
    static thread_local std::vector<uint8_t>  landed;
    landed.assign(total, 0);
    uint8_t* bounce = g.bounce_for(depth * (size_t)stride, (size_t)A);
    int status = bounce ? RAD_OK : RAD_E_NOMEM;
    freebuf.clear();
    if (status == RAD_OK && ring_sync_mode()) {
        for (size_t i = 0; i < total; ++i) {
            for (int u; (u = g_urgent_reads.load(std::memory_order_acquire)) > 0;)
                g_urgent_reads.wait(u, std::memory_order_acquire);
            const SpanRead& r = reads[i];
            const long long a   = (long long)r.key & ~(A - 1);
            const long long len = (((long long)r.key + n + A - 1) & ~(A - 1)) - a;
            bool ok = true;
            for (long long off = 0; off < len;) {
                const ssize_t got = ::pread(tf.fd, bounce + off, (size_t)(len - off),
                                            (off_t)(a + off));
                if (got <= 0) { ok = false; break; }
                off += got;
            }
            if (!ok) { status = RAD_E_IO; break; }
            const uint8_t* row = bounce + (r.key & (uint64_t)(A - 1));
            std::memcpy(rc.data + (size_t)r.slot * (size_t)n, row, (size_t)n);
            rc.ref[r.slot].store(1, std::memory_order_relaxed);
            rc.word[r.slot].store(RowCache::ready(r.key), std::memory_order_release);
            landed[i] = 1;
            g_rows_read.fetch_add(1, std::memory_order_relaxed);
            rc.published.fetch_add(1, std::memory_order_release);
            rc.published.notify_all();
        }
        if (status != RAD_OK) {
            for (size_t i = 0; i < total; ++i)
                if (!landed[i]) rc.word[reads[i].slot].store(RowCache::EMPTY,
                                                             std::memory_order_release);
            rc.published.fetch_add(1, std::memory_order_release);
            rc.published.notify_all();
        }
        return status;
    }
    if (status == RAD_OK) {
        for (size_t d = 0; d < depth; ++d) freebuf.push_back((uint32_t)(depth - 1 - d));
    }
    size_t next = 0, inflight = 0;
    unsigned pending = 0;
    while (status == RAD_OK && (next < total || inflight)) {
        if (inflight == 0 && pending == 0)
            for (int u; (u = g_urgent_reads.load(std::memory_order_acquire)) > 0;)
                g_urgent_reads.wait(u, std::memory_order_acquire);
        const bool may_start = g_urgent_reads.load(std::memory_order_acquire) == 0;
        unsigned tail = __atomic_load_n(rr.sq_tail, __ATOMIC_RELAXED);
        unsigned add = 0;
        while (may_start && next < total && !freebuf.empty()) {
            const uint32_t buf = freebuf.back();
            freebuf.pop_back();
            const SpanRead& r = reads[next];
            const long long a = (long long)r.key & ~(A - 1);
            const long long e = ((long long)r.key + n + A - 1) & ~(A - 1);
            const unsigned idx = tail & *rr.sq_mask;
            io_uring_sqe* s = &rr.sqes[idx];
            std::memset(s, 0, sizeof *s);
            s->opcode    = IORING_OP_READ;
            s->fd        = tf.fd;
            s->off       = (uint64_t)a;
            s->addr      = (uint64_t)(uintptr_t)(bounce + (size_t)buf * (size_t)stride);
            s->len       = (unsigned)(e - a);
            s->user_data = (uint64_t)next << 16 | buf;
            rr.sq_array[idx] = idx;
            ++tail; ++add; ++next; ++inflight;
        }
        if (add) __atomic_store_n(rr.sq_tail, tail, __ATOMIC_RELEASE);
        pending += add;
        if (!inflight) continue;
        const long rc_ = syscall(__NR_io_uring_enter, rr.fd, pending, 1u, IORING_ENTER_GETEVENTS,
                                 nullptr, (size_t)0);
        if (rc_ < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) {
            status = RAD_E_IO;
            break;
        }
        if (rc_ > 0) pending -= (unsigned)rc_ < pending ? (unsigned)rc_ : pending;
        unsigned h = __atomic_load_n(rr.cq_head, __ATOMIC_RELAXED);
        const unsigned tl = __atomic_load_n(rr.cq_tail, __ATOMIC_ACQUIRE);
        unsigned got = 0;
        for (; h != tl; ++h) {
            const io_uring_cqe& c = rr.cqes[h & *rr.cq_mask];
            const size_t   i   = (size_t)(c.user_data >> 16);
            const uint32_t buf = (uint32_t)(c.user_data & 0xffff);
            --inflight;
            freebuf.push_back(buf);
            const SpanRead& r = reads[i];
            const long long a = (long long)r.key & ~(A - 1);
            const long long e = ((long long)r.key + n + A - 1) & ~(A - 1);
            if (c.res < 0 || (long long)c.res != e - a) { status = RAD_E_IO; continue; }
            const uint8_t* row = bounce + (size_t)buf * (size_t)stride + (r.key & (uint64_t)(A - 1));
            std::memcpy(rc.data + (size_t)r.slot * (size_t)n, row, (size_t)n);
            rc.ref[r.slot].store(1, std::memory_order_relaxed);
            rc.word[r.slot].store(RowCache::ready(r.key), std::memory_order_release);
            landed[i] = 1;
            ++got;
        }
        __atomic_store_n(rr.cq_head, h, __ATOMIC_RELEASE);
        if (got) {
            g_rows_read.fetch_add(got, std::memory_order_relaxed);
            rc.published.fetch_add(1, std::memory_order_release);
            rc.published.notify_all();
        }
    }
    while (inflight) {
        const long rc_ = syscall(__NR_io_uring_enter, rr.fd, pending, 1u, IORING_ENTER_GETEVENTS,
                                 nullptr, (size_t)0);
        if (rc_ < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) break;
        if (rc_ > 0) pending -= (unsigned)rc_ < pending ? (unsigned)rc_ : pending;
        unsigned h = __atomic_load_n(rr.cq_head, __ATOMIC_RELAXED);
        const unsigned tl = __atomic_load_n(rr.cq_tail, __ATOMIC_ACQUIRE);
        for (; h != tl; ++h) --inflight;
        __atomic_store_n(rr.cq_head, h, __ATOMIC_RELEASE);
    }
    if (status != RAD_OK) {
        for (size_t i = 0; i < total; ++i)
            if (!landed[i]) rc.word[reads[i].slot].store(RowCache::EMPTY,
                                                         std::memory_order_release);
        rc.published.fetch_add(1, std::memory_order_release);
        rc.published.notify_all();
    }
    return status;
}

constexpr int kShiftTries = 64;

struct AheadStream {
    const RowCache*      rc   = nullptr;
    long long            base = 0;
    std::vector<int32_t> ids;
};

struct AheadJob {
    const TableFile*      tf     = nullptr;
    RowCache*             rc     = nullptr;
    long long             n      = 0;
    std::vector<uint64_t> keys;
    bool                  retry  = false;
    const AheadStream*    stream = nullptr;
};

struct AheadReader {
    std::mutex                              mu;
    std::condition_variable                 cv;
    std::condition_variable                 idle;
    std::deque<AheadJob>                    urgent;
    std::deque<AheadJob>                    q;
    std::vector<std::unique_ptr<AheadStream>> streams;
    bool                                    running = false;
    std::atomic<bool>                       ready{false};

    AheadStream* stream(const RowCache* rc, long long base) {
        for (const auto& st : streams)
            if (st->rc == rc && st->base == base) return st.get();
        streams.push_back(std::make_unique<AheadStream>());
        streams.back()->rc   = rc;
        streams.back()->base = base;
        return streams.back().get();
    }

    void drop(const AheadStream* st) {
        for (std::deque<AheadJob>* d : { &urgent, &q })
            for (auto it = d->begin(); it != d->end();)
                it = it->stream == st ? d->erase(it) : it + 1;
    }

    void run() {
        Gather&        g  = gather_state();
        ReadRing*      rr = read_ring(nullptr);
        const uint64_t me = owner_tag();
        g_reader_tag.store(me, std::memory_order_release);
        ready.store(true, std::memory_order_release);
        ready.notify_all();
        for (;;) {
            AheadJob j;
            {
                std::unique_lock<std::mutex> lk(mu);
                running = false;
                if (urgent.empty() && q.empty()) idle.notify_all();
                cv.wait(lk, [&] { return !urgent.empty() || !q.empty(); });
                if (!urgent.empty()) { j = std::move(urgent.front()); urgent.pop_front(); }
                else                 { j = std::move(q.front());      q.pop_front(); }
                running = true;
            }
            if (!rr || !me) continue;
            g.reads.clear();
            std::vector<uint64_t> retry;
            for (size_t i = 0; i < j.keys.size(); ++i) {
                if (i + kPrefetchRows < j.keys.size())
                    __builtin_prefetch(j.rc->set_line(j.keys[i + kPrefetchRows]));
                int64_t slot = -1;
                const auto f = j.rc->find_or_claim(j.keys[i], me, &slot);
                if (f == RowCache::CLAIMED)
                    g.reads.push_back({0, j.keys[i], slot});
                else if (f == RowCache::NONE && !j.retry)
                    retry.push_back(j.keys[i]);
            }
            if (!g.reads.empty())
                stream_publish(*j.tf, *j.rc, *rr, g, g.reads.data(), g.reads.size(), j.n,
                               kReaderBatch);
            if (!retry.empty()) {
                std::lock_guard<std::mutex> lk(mu);
                AheadJob r;
                r.tf = j.tf; r.rc = j.rc; r.n = j.n; r.keys = std::move(retry); r.retry = true;
                r.stream = j.stream;
                urgent.push_front(std::move(r));
                cv.notify_one();
            }
        }
    }
};

std::atomic<AheadReader*> g_reader{nullptr};

AheadReader* ahead_reader() {
    static AheadReader* const r = [] {
        AheadReader* a = new AheadReader();
        std::thread([a] { a->run(); }).detach();
        a->ready.wait(false, std::memory_order_acquire);
        g_reader.store(a, std::memory_order_release);
        return a;
    }();
    return r;
}

void read_ahead(const TableFile& tf, RowCache& rc, const RowGather& q) {
    const long long base = tf.off + (long long)(q.tab - tf.lo);
    const long long na   = q.n_ahead < kAheadRows ? q.n_ahead : kAheadRows;
    const int32_t*  w    = q.ahead;
    constexpr uint64_t kPad = ~0ull;
    std::vector<uint64_t> keys((size_t)na);
    for (long long m = 0; m < na; ++m) {
        const long long id = (long long)w[m] - q.voff;
        keys[(size_t)m] = id < 0 || id >= q.n_vocab ? kPad : (uint64_t)(base + id * q.row_bytes);
    }
    AheadReader* r = ahead_reader();
    std::lock_guard<std::mutex> lk(r->mu);
    AheadStream* st = r->stream(&rc, base);
    const std::vector<int32_t>& p = st->ids;
    const long long np = (long long)p.size();
    if (np == na && std::equal(w, w + na, p.data())) return;
    long long from = -1;
    for (long long s = 1, tries = 0; s < np && tries < kShiftTries; ++s) {
        if (p[(size_t)s] != w[0]) continue;
        ++tries;
        const long long k = std::min(np - s, na);
        if (std::equal(w, w + k, p.data() + s)) { from = k; break; }
    }
    if (from < 0) {
        r->drop(st);
        from = 0;
    }
    st->ids.assign(w, w + na);
    AheadJob j;
    j.tf = &tf;
    j.rc = &rc;
    j.n  = q.row_bytes;
    j.stream = st;
    j.keys.reserve(kJobRows);
    for (long long m = from; m < na; ++m) {
        if (keys[(size_t)m] == kPad) continue;
        j.keys.push_back(keys[(size_t)m]);
        if (j.keys.size() == kJobRows) {
            r->q.push_back(j);
            j.keys.clear();
        }
    }
    if (!j.keys.empty()) r->q.push_back(std::move(j));
    r->cv.notify_one();
}

#else   /* not Linux */
struct TableFile { int fd = -1; };
inline const TableFile* table_file(const uint8_t*, long long, int*) {
    static TableFile m;
    return &m;
}
#endif

/* -------------------------------------------------------------------------- row decoders */

void decode_e4m3_rows(const uint8_t* const* src, uint16_t* const* dst, int64_t count,
                      int64_t n, const DecodeTab* tab) {
    constexpr int64_t kAhead = 8;
    const uint16_t* lut = tab->lut;
    if (tab->per_row) {
        static const std::vector<float> flut = [] {
            std::vector<float> t(256);
            for (int b = 0; b < 256; ++b) t[(size_t)b] = rad_fp8e4m3_to_f32((uint8_t)b);
            return t;
        }();
        const RowScale& rs = *tab->per_row;
        for (int64_t r = 0; r < count; ++r) {
            const int64_t m  = (int64_t)(dst[r] - rs.out) / rs.x_ld;
            const int64_t id = (int64_t)rs.ids[m] - rs.voff;
            const float   sc = rad_load_f32(rs.scale, rs.dtype, id * rs.stride);
            const uint8_t* s = src[r];
            uint16_t*      d = dst[r];
            for (int64_t i = 0; i < n; ++i) d[i] = rad_f32_to_bf16(flut[s[i]] * sc);
        }
        return;
    }
    for (int64_t r = 0; r < count; ++r) {
        if (r + kAhead < count) {
            const uintptr_t p = (uintptr_t)src[r + kAhead];
            for (uintptr_t q = p & ~(uintptr_t)63; q < p + (uintptr_t)n; q += 64)
                __builtin_prefetch((const void*)q);
        }
        const uint8_t* s = src[r];
        uint16_t*      d = dst[r];
        for (int64_t i = 0; i < n; ++i) d[i] = lut[s[i]];
    }
}

void decode_bf16_rows(const uint8_t* const* src, uint16_t* const* dst, int64_t count,
                      int64_t n, const DecodeTab*) {
    for (int64_t r = 0; r < count; ++r) std::memcpy(dst[r], src[r], (size_t)n * sizeof(uint16_t));
}

int row_gather(const RowGather& q, RowDecode decode) {
    if (!decode || !q.ids || !q.tab || !q.out || q.M <= 0 || q.n_embd <= 0 || q.n_vocab <= 0 ||
        q.row_bytes < q.n_embd)
        return RAD_E_INVAL;

    DecodeTab tab;
    for (int b = 0; b < 256; ++b)
        tab.lut[b] = rad_f32_to_bf16(rad_fp8e4m3_to_f32((uint8_t)b) * q.scale);
    tab.per_row = q.row_scale;
    const DecodeTab* lut = &tab;

    int ferr = RAD_OK;
    const TableFile* tfile = table_file(q.tab, q.n_vocab * q.row_bytes, &ferr);
    if (!tfile) return ferr;
#if defined(__linux__)
    if (tfile->fd >= 0) {
        int why = 0;
        ReadRing* rr = read_ring(&why);
        if (!rr) {
            static std::once_flag said;
            std::call_once(said, [why] { std::fprintf(stderr, "%s\n", ring_refusal(why).c_str()); });
            return RAD_E_UNSUPPORTED;
        }
        RowCache* rc = row_cache(tfile, q.row_bytes);
        if (!rc) return RAD_E_NOMEM;
        if (q.ahead == q.ids && q.n_ahead == q.M) {
            const long long base = tfile->off + (long long)(q.tab - tfile->lo);
            const long long na   = q.n_ahead < kAheadRows ? q.n_ahead : kAheadRows;
            const int32_t*  w    = q.ahead;
            AheadReader*    r    = ahead_reader();
            std::lock_guard<std::mutex> lk(r->mu);
            AheadJob j;
            j.tf = tfile; j.rc = rc; j.n = q.row_bytes;
            j.keys.reserve(kJobRows);
            for (long long m = 0; m < na; ++m) {
                const long long id = (long long)w[m] - q.voff;
                if (id < 0 || id >= q.n_vocab) continue;
                j.keys.push_back((uint64_t)(base + id * q.row_bytes));
                if (j.keys.size() == kJobRows) { r->q.push_back(j); j.keys.clear(); }
            }
            if (!j.keys.empty()) r->q.push_back(std::move(j));
            r->cv.notify_one();
            return RAD_OK;
        }
        const long long ws    = q.world_size > 1 ? q.world_size : 1;
        const long long first = q.rank > 0 && q.rank < ws ? q.M * q.rank / ws : 0;
        const int rs = gather_rows(*tfile, *rc, *rr, q, first, decode, lut);
        if (rs != RAD_OK) return rs;
        if (q.ahead && q.n_ahead > 0) read_ahead(*tfile, *rc, q);
        return RAD_OK;
    }
#endif

    Gather& g = gather_state();
    g.src.clear();
    g.dst.clear();
    for (long long m = 0; m < q.M; ++m) {
        const long long id = (long long)q.ids[m] - q.voff;
        uint16_t* dst = q.out + m * q.x_ld;
        if (id < 0 || id >= q.n_vocab) {
            std::memset(dst, 0, (size_t)q.n_embd * sizeof(uint16_t));
            continue;
        }
        g.src.push_back(q.tab + id * q.row_bytes);
        g.dst.push_back(dst);
    }
    if (!g.src.empty()) decode(g.src.data(), g.dst.data(), (int64_t)g.src.size(), q.n_embd, lut);
    return RAD_OK;
}

/* Fallback for memory-backed non-contiguous tensors or non-BF16 output dtypes. */
int embed_impl_q(const RadArgs* a) {
    if (!rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 3)) return RAD_E_INVAL;
    const RadTensor* tok = &a->t[0];
    const RadTensor* wte = &a->t[1];
    const RadTensor* sc  = rad_arg_in(a, 2);
    const RadTensor* x   = &a->t[3];
    const int64_t n_embd  = p_int(a, "n_embd", wte->rank >= 2 ? wte->shape[wte->rank - 1] : 0);
    const int64_t n_vocab = p_int(a, "n_vocab", wte->rank >= 2 ? wte->shape[wte->rank - 2] : 0);
    const int64_t voff    = p_int(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0 || voff < 0) return RAD_E_SHAPE;
    const int64_t M = numel(x) / n_embd;
    if (M <= 0 || numel(tok) < M || numel(wte) < n_vocab * n_embd) return RAD_E_SHAPE;
    const float scale   = (sc && numel(sc) >= 1) ? ldt(sc, 0) : 1.0f;
    const bool  per_row = sc && n_vocab > 1 && numel(sc) == n_vocab;
    if (sc && numel(sc) > 1 && !per_row) return RAD_E_SHAPE;

    if (voff == 0 && a->world_size <= 1)
        for (int64_t m = 0; m < M; ++m)
            if (ldi(tok, offlin(tok, m)) >= n_vocab) return RAD_E_INVAL;

    const int64_t ws = wte->rank >= 2 ? wte->stride[wte->rank - 2] : n_embd;
    const int64_t wc = wte->rank >= 2 ? wte->stride[wte->rank - 1] : 1;
    const int64_t xc = laststride(x);
    const bool copy = !sc && wte->dtype == x->dtype && wc == 1 && xc == 1 &&
                      rad_dtype_bits(x->dtype) > 0 && rad_dtype_bits(x->dtype) % 8 == 0;
    const size_t rowb = copy ? (size_t)((rad_dtype_bits(x->dtype) * n_embd) / 8) : 0;

    for (int64_t m = 0; m < M; ++m) {
        const int64_t id       = ldi(tok, offlin(tok, m)) - voff;
        const int64_t xb       = rowoff(x, m, n_embd);
        const bool    have_row = id >= 0 && id < n_vocab;
        if (copy) {
            void* dst = (void*)byte_at(x->data, x->dtype, xb);
            if (have_row) std::memcpy(dst, byte_at(wte->data, wte->dtype, id * ws), rowb);
            else          std::memset(dst, 0, rowb);
            continue;
        }
        const float rscale = per_row && have_row ? ldt(sc, offlin(sc, id)) : scale;
        if (!have_row) {
            for (int64_t i = 0; i < n_embd; ++i) rad_store_f32(x->data, x->dtype, xb + i * xc, 0.0f);
        } else if (wc == 1) {
            const void* rowp = byte_at(wte->data, wte->dtype, id * ws);
            for (int64_t i = 0; i < n_embd; ++i) {
                float v = rad_load_f32(rowp, wte->dtype, i);
                if (rscale != 1.0f) v *= rscale;
                rad_store_f32(x->data, x->dtype, xb + i * xc, v);
            }
        } else {
            for (int64_t i = 0; i < n_embd; ++i) {
                const float v = rad_load_f32(wte->data, wte->dtype, id * ws + i * wc) * rscale;
                rad_store_f32(x->data, x->dtype, xb + i * xc, v);
            }
        }
    }
    return RAD_OK;
}

bool rows_form(const RadArgs* a, RowGather* g, RowScale* rs) {
    if (!rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 3)) return false;
    const RadTensor* tok = &a->t[0];
    const RadTensor* wte = &a->t[1];
    const RadTensor* sc  = rad_arg_in(a, 2);
    const RadTensor* x   = &a->t[3];
    if (tok->dtype != RAD_I32 || !rad_tensor_is_contiguous(tok)) return false;
    if (!rad_tensor_is_contiguous(wte)) return false;
    const bool e4m3 = wte->dtype == RAD_F8E4M3;
    if (!e4m3 && wte->dtype != RAD_BF16) return false;
    const bool scaled = sc && numel(sc) >= 1;
    if (x->dtype != RAD_BF16 || scaled != e4m3) return false;
    const int64_t n_embd  = p_int(a, "n_embd", wte->rank >= 2 ? wte->shape[wte->rank - 1] : 0);
    const int64_t n_vocab = p_int(a, "n_vocab", wte->rank >= 2 ? wte->shape[wte->rank - 2] : 0);
    if (n_embd <= 0 || n_vocab <= 0) return false;
    const bool per_row = scaled && n_vocab > 1 && numel(sc) == n_vocab;
    if (scaled && numel(sc) > 1 && (!per_row || !rad_tensor_is_contiguous(sc))) return false;
    int64_t ld = -1;
    if (rad_tensor_is_contiguous(x))                                      ld = n_embd;
    else if (x->rank == 2 && x->shape[1] == n_embd && x->stride[1] == 1) ld = x->stride[0];
    if (ld < n_embd) return false;

    g->ids        = (const int32_t*)tok->data;
    g->M          = numel(x) / n_embd;
    g->tab        = (const uint8_t*)wte->data;
    g->n_vocab    = n_vocab;
    g->n_embd     = n_embd;
    g->voff       = p_int(a, "vocab_offset", 0);
    g->scale      = e4m3 ? ldt(sc, 0) : 1.0f;
    g->row_bytes  = e4m3 ? n_embd : 2 * n_embd;
    g->out        = (uint16_t*)x->data;
    g->x_ld       = ld;
    const RadTensor* ahd = rad_arg_in(a, 4);
    const bool ahead = ahd && ahd->dtype == RAD_I32 && rad_tensor_is_contiguous(ahd) && numel(ahd);
    g->ahead      = ahead ? (const int32_t*)ahd->data : nullptr;
    g->n_ahead    = ahead ? numel(ahd) : 0;
    g->rank       = a->rank;
    g->world_size = a->world_size;
    g->row_scale  = nullptr;
    if (per_row) {
        rs->ids    = g->ids;
        rs->voff   = g->voff;
        rs->out    = g->out;
        rs->x_ld   = ld;
        rs->scale  = sc->data;
        rs->dtype  = sc->dtype;
        rs->stride = 1;
        g->row_scale = rs;
    }
    return true;
}

}  /* namespace */

extern "C" int hy4_rad_init_ngram(const RadParam* p, int n_p, int rank, int world_size,
                                  void** out) {
    (void)rank;
    (void)world_size;
    if (out) *out = nullptr;
#if defined(__linux__)
    const char* dt = rad_param_gets(p, n_p, "dtype", nullptr);
    if (!dt || std::strcmp(dt, "bf16") != 0) return RAD_OK;
    if (const int e = ring_errno()) {
        static std::once_flag said;
        std::call_once(said, [e] {
            std::fprintf(stderr, "%s Table reads fall back to synchronous pread.\n",
                         ring_refusal(e).c_str());
        });
    }
#else
    (void)p;
    (void)n_p;
#endif
    return RAD_OK;
}

extern "C" int hy4_rad_embed_lookup_q(const RadArgs* a, RadStream) {
    if (!a) return RAD_E_INVAL;
    RowGather g;
    RowScale rs;
    if (!rows_form(a, &g, &rs)) return embed_impl_q(a);
    if (g.voff < 0 || g.M <= 0 || numel(&a->t[0]) < g.M ||
        numel(&a->t[1]) < g.n_vocab * g.n_embd)
        return RAD_E_SHAPE;
    if (g.voff == 0 && g.world_size <= 1)
        for (int64_t m = 0; m < g.M; ++m)
            if ((int64_t)g.ids[m] >= g.n_vocab) return RAD_E_INVAL;
    return row_gather(g, g.row_bytes == g.n_embd ? decode_e4m3_rows : decode_bf16_rows);
}

extern "C" uint64_t hy4_rad_ngram_reads(void) {
#if defined(__linux__)
    if (AheadReader* r = g_reader.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(r->mu);
        r->idle.wait(lk, [&] { return !r->running && r->q.empty() && r->urgent.empty(); });
    }
    return g_rows_read.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}
