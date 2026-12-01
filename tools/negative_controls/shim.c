/* Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 *
 * An LD_PRELOAD shim that, under the directory PRISM_NC_ROOT, breaks one POSIX
 * property the way a misbehaving filesystem would, or slows calls once too many
 * are in flight, so that a PRISM run shows a checker or the slowdown rule
 * catching it on real system calls. PRISM_NC_MODE picks the mode, and with it
 * unset every call passes through:
 *
 *   lock    fcntl F_SETLK, F_SETLKW, F_OFD_SETLK, F_OFD_SETLKW and flock return
 *           0 without locking, and pwrite waits GAP_NS before it writes.
 *   append  open drops O_APPEND, so each descriptor writes from offset 0.
 *   rename  rename unlinks the target, waits GAP_NS, copies the source to the
 *           target, and unlinks the source, returning 0 even when another
 *           caller unlinked the source first.
 *   link    link returns 0 without linking when the new name exists.
 *   stale   a read-only open of a regular file returns a copy of the contents
 *           this process read at its previous read-only open of the same path,
 *           as a client cache that does not revalidate at open would.
 *   estale  a read-only open fails with ESTALE once each time the path names
 *           another file than at this process's previous read-only open of it.
 *   excl    open drops O_EXCL, so O_CREAT | O_EXCL opens an existing file,
 *           pwrite waits GAP_NS before it writes, and unlink of a missing file
 *           returns 0.
 *   torn    the first write after an O_TRUNC open waits TORN_NS, writes the
 *           first half, waits TORN_NS again, and returns the short count.
 *   hide    a regular file whose ctime is less than HIDE_NS old is missing to
 *           open, readdir64, and with glibc 2.33 or later stat and stat64, in
 *           every process but those that opened its path with O_CREAT, as a new
 *           name is to another NFS client whose cached lookups and directory
 *           have not expired (nfs(5), lookupcache).
 *   hole    a write on a descriptor with O_APPEND extends the file by the
 *           write's length, waits GAP_NS, and writes the bytes at the old end,
 *           so a reader in between finds zeros where the bytes belong.
 *   knee    each open, stat, lstat, fstatat, opendir, rename, link, and unlink
 *           of a path waits PRISM_NC_KNEE_US microseconds while more than
 *           PRISM_NC_KNEE_K such calls are in flight in the processes that map
 *           the counter file PRISM_NC_KNEE_FILE. It needs glibc 2.33 or later,
 *           and sees the stat calls only of a program built against glibc 2.33
 *           or later, since one built against an older glibc calls __xstat64
 *           and its kin, which the shim does not wrap.
 *   drop    the third write or writev of each process to a file whose name
 *           ends in .open returns its full count without writing, as storage
 *           that acknowledged a write and dropped it would.
 *   manifest_first
 *           a rename to a name ending in .seg waits until after the next
 *           write to a file named manifest, plus MANIFEST_FIRST_NS, so the
 *           manifest names a segment before it exists.
 *
 * It acts on absolute paths under the root and on descriptors whose
 * /proc/self/fd link names a path there. A statically linked program, a raw
 * syscall, and a relative path with a directory descriptor bypass it.
 * docs/posix-semantics.md, "Negative controls", lists the calls it covers.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/memfd.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

/* The lock, excl, rename, and hole modes sleep GAP_NS inside the window in
 * which another rank must act for the property to break: lock and excl in each
 * pwrite of a critical section, rename between unlinking the target and creating
 * its copy, hole between extending the file and writing its bytes. A rank asleep
 * there holds the window open while the others run, also when the scheduler
 * runs one rank at a time, as on a loaded host or one CPU.
 * The "Negative controls" section of docs/posix-semantics.md gives the runs that
 * show it. */
#define GAP_NS 1000000L

/* A rewrite leaves the file empty or partly written also without the shim, for
 * as long as the writer stalls between its truncate and its write, which a busy
 * host stretches. The torn mode holds each of those windows open for TORN_NS, so
 * that the reads it tears outnumber the others also then. The "Negative
 * controls" section of docs/posix-semantics.md gives the runs that show it. */
#define TORN_NS 100000000L

/* The hide rows of tools/negative_controls.sh poll for each new file for
 * timeout_s 0.5 s, so the file stays hidden through each poll's last try, also
 * when that poll begins up to 1.5 s after the create. */
#define HIDE_NS 2000000000LL

/* The manifest_first row of tools/negative_controls.sh polls each manifest every
 * 10 ms, so its consumer reads the new line well within the MANIFEST_FIRST_NS
 * for which the segment it names is missing. */
#define MANIFEST_FIRST_NS 200000000L

enum mode {
    M_PASS, M_LOCK, M_APPEND, M_RENAME, M_LINK, M_STALE, M_ESTALE, M_EXCL, M_TORN,
    M_HIDE, M_HOLE, M_KNEE, M_DROP, M_MANIFEST_FIRST
};
static const char *const names[] = {
    [M_LOCK] = "lock",   [M_APPEND] = "append", [M_RENAME] = "rename",
    [M_LINK] = "link",   [M_STALE] = "stale",   [M_ESTALE] = "estale",
    [M_EXCL] = "excl",   [M_TORN] = "torn",     [M_HIDE] = "hide",
    [M_HOLE] = "hole",   [M_KNEE] = "knee",   [M_DROP] = "drop",
    [M_MANIFEST_FIRST] = "manifest_first",
};

static enum mode mode;
static char root[PATH_MAX];
static size_t root_len;

static int (*next_open)(const char *, int, ...);
static int (*next_open64)(const char *, int, ...);
static int (*next_openat)(int, const char *, int, ...);
static int (*next_openat64)(int, const char *, int, ...);
static int (*next_fcntl)(int, int, ...);
static int (*next_fcntl64)(int, int, ...);
static int (*next_flock)(int, int);
static ssize_t (*next_write)(int, const void *, size_t);
static ssize_t (*next_writev)(int, const struct iovec *, int);
static ssize_t (*next_pwrite)(int, const void *, size_t, off_t);
static ssize_t (*next_pwrite64)(int, const void *, size_t, off64_t);
static int (*next_rename)(const char *, const char *);
static int (*next_renameat)(int, const char *, int, const char *);
static int (*next_unlink)(const char *);
static int (*next_unlinkat)(int, const char *, int);
static int (*next_link)(const char *, const char *);
static int (*next_linkat)(int, const char *, int, const char *, int);
static struct dirent64 *(*next_readdir64)(DIR *);
static DIR *(*next_opendir)(const char *);
#if __GLIBC_PREREQ(2, 33)
static int (*next_stat)(const char *, struct stat *);
static int (*next_stat64)(const char *, struct stat64 *);
static int (*next_lstat)(const char *, struct stat *);
static int (*next_lstat64)(const char *, struct stat64 *);
static int (*next_fstatat)(int, const char *, struct stat *, int);
static int (*next_fstatat64)(int, const char *, struct stat64 *, int);
#endif

/* The knee mode's counters, in the file PRISM_NC_KNEE_FILE, which every process
 * that loads the shim with that file maps, so they count across processes. */
static struct knee {
    char magic[8]; /* PRNCKNE1 */
    int64_t inflight;
    uint64_t calls;
    uint64_t delayed;
    int64_t peak; /* the most calls in flight that a call saw, itself included */
} *knee;
static long knee_k, knee_us;

static void die(const char *why) {
    fprintf(stderr, "negative_controls shim: %s\n", why);
    _exit(2);
}

static long env_int(const char *name, long lo, long hi) {
    const char *s = getenv(name);
    if (s == NULL)
        s = "";
    char *end;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < lo || v > hi) {
        char why[128];
        snprintf(why, sizeof why, "%s must be an integer from %ld to %ld", name, lo,
                 hi);
        die(why);
    }
    return v;
}

static void map_knee(void) {
    const char *path = getenv("PRISM_NC_KNEE_FILE");
    if (path == NULL || path[0] != '/')
        die("PRISM_NC_KNEE_FILE must be an absolute path");
    int fd = next_open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 ||
        (st.st_size < (off_t)sizeof *knee && ftruncate(fd, sizeof *knee) != 0) ||
        (knee = mmap(NULL, sizeof *knee, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                     0)) == MAP_FAILED) {
        char why[256];
        snprintf(why, sizeof why, "cannot map PRISM_NC_KNEE_FILE: %s",
                 strerror(errno));
        die(why);
    }
    close(fd);
    /* A new file holds zeros, and each process that finds them writes the same
     * magic. */
    static const char zeros[sizeof knee->magic];
    if (memcmp(knee->magic, zeros, sizeof zeros) != 0 &&
        memcmp(knee->magic, "PRNCKNE1", sizeof knee->magic) != 0)
        die("PRISM_NC_KNEE_FILE holds something else");
    memcpy(knee->magic, "PRNCKNE1", sizeof knee->magic);
}

__attribute__((constructor)) static void init(void) {
    next_open = dlsym(RTLD_NEXT, "open");
    next_open64 = dlsym(RTLD_NEXT, "open64");
    next_openat = dlsym(RTLD_NEXT, "openat");
    next_openat64 = dlsym(RTLD_NEXT, "openat64");
    next_fcntl = dlsym(RTLD_NEXT, "fcntl");
    next_fcntl64 = dlsym(RTLD_NEXT, "fcntl64");
    next_flock = dlsym(RTLD_NEXT, "flock");
    next_write = dlsym(RTLD_NEXT, "write");
    next_writev = dlsym(RTLD_NEXT, "writev");
    next_pwrite = dlsym(RTLD_NEXT, "pwrite");
    next_pwrite64 = dlsym(RTLD_NEXT, "pwrite64");
    next_rename = dlsym(RTLD_NEXT, "rename");
    next_renameat = dlsym(RTLD_NEXT, "renameat");
    next_unlink = dlsym(RTLD_NEXT, "unlink");
    next_unlinkat = dlsym(RTLD_NEXT, "unlinkat");
    next_link = dlsym(RTLD_NEXT, "link");
    next_linkat = dlsym(RTLD_NEXT, "linkat");
    next_readdir64 = dlsym(RTLD_NEXT, "readdir64");
    next_opendir = dlsym(RTLD_NEXT, "opendir");
#if __GLIBC_PREREQ(2, 33)
    next_stat = dlsym(RTLD_NEXT, "stat");
    next_stat64 = dlsym(RTLD_NEXT, "stat64");
    next_lstat = dlsym(RTLD_NEXT, "lstat");
    next_lstat64 = dlsym(RTLD_NEXT, "lstat64");
    next_fstatat = dlsym(RTLD_NEXT, "fstatat");
    next_fstatat64 = dlsym(RTLD_NEXT, "fstatat64");
#endif
    const char *name = getenv("PRISM_NC_MODE");
    if (name == NULL || *name == '\0')
        return;
    size_t count = sizeof names / sizeof names[0];
    char why[256] = "PRISM_NC_MODE must be one of";
    for (size_t m = M_LOCK; m < count; m++) {
        if (strcmp(name, names[m]) == 0)
            mode = (enum mode)m;
        strcat(why, m == M_LOCK ? " " : ", ");
        strcat(why, names[m]);
    }
    if (mode == M_PASS)
        die(why);
    const char *dir = getenv("PRISM_NC_ROOT");
    if (dir == NULL || dir[0] != '/' || strlen(dir) >= sizeof root)
        die("PRISM_NC_ROOT must be an absolute path");
    root_len = strlen(dir);
    memcpy(root, dir, root_len + 1);
    if (mode != M_KNEE)
        return;
#if !__GLIBC_PREREQ(2, 33)
    die("PRISM_NC_MODE knee needs glibc 2.33 or later");
#endif
    knee_k = env_int("PRISM_NC_KNEE_K", 0, 1000000);
    knee_us = env_int("PRISM_NC_KNEE_US", 1, 100000);
    map_knee();
}

static int under_root(const char *path) {
    return strncmp(path, root, root_len) == 0 &&
           (path[root_len] == '/' || path[root_len] == '\0');
}

static void sleep_ns(long ns) { nanosleep(&(struct timespec){0, ns}, NULL); }

/* The knee mode counts a call on a path under the root from when it enters the
 * shim until it returns, and makes it wait knee_us first when more than knee_k
 * calls are in flight, itself included, as a server with knee_k slots queues
 * the rest. The wait counts as in flight. An agent of agent.session is one
 * process with at most one call in flight, so at knee_k agents or fewer no call
 * waits. With more, a call that waits keeps the count above knee_k for the
 * others, so they wait too, and nearly every call waits. Returns whether it
 * counted the call, for knee_leave. */
static int knee_enter(int under) {
    if (mode != M_KNEE || !under)
        return 0;
    int64_t n = __atomic_add_fetch(&knee->inflight, 1, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&knee->calls, 1, __ATOMIC_RELAXED);
    int64_t peak = __atomic_load_n(&knee->peak, __ATOMIC_RELAXED);
    while (n > peak && !__atomic_compare_exchange_n(&knee->peak, &peak, n, 0,
                                                    __ATOMIC_RELAXED,
                                                    __ATOMIC_RELAXED))
        ;
    if (n > knee_k) {
        __atomic_add_fetch(&knee->delayed, 1, __ATOMIC_RELAXED);
        /* A signal to the caller must not cut the wait short. */
        struct timespec left = {0, knee_us * 1000};
        while (nanosleep(&left, &left) != 0 && errno == EINTR)
            ;
    }
    return 1;
}

static void knee_leave(int counted) {
    if (counted)
        __atomic_sub_fetch(&knee->inflight, 1, __ATOMIC_SEQ_CST);
}

/* Write the path that the /proc/self/fd link of fd names into path, PATH_MAX
 * bytes, and return whether it lies under the root. */
static int fd_path_under_root(int fd, char *path) {
    char link[32];
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    ssize_t n = readlink(link, path, PATH_MAX - 1);
    if (n < 0)
        return 0;
    path[n] = '\0';
    return under_root(path);
}

static int fd_under_root(int fd) {
    char path[PATH_MAX];
    return fd_path_under_root(fd, path);
}

static int ends_with(const char *s, const char *suffix) {
    size_t n = strlen(s), m = strlen(suffix);
    return n >= m && strcmp(s + n - m, suffix) == 0;
}

static int fd_ends_with(int fd, const char *suffix) {
    char path[PATH_MAX];
    return fd_path_under_root(fd, path) && ends_with(path, suffix);
}

/* open(2) reads its mode argument only with O_CREAT or O_TMPFILE. */
static mode_t mode_arg(int flags, va_list ap) {
    int needs = (flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE;
    return needs ? va_arg(ap, mode_t) : 0;
}

static int open_flags(const char *path, int flags) {
    if (mode == M_APPEND && under_root(path))
        return flags & ~O_APPEND;
    if (mode == M_EXCL && under_root(path))
        return flags & ~O_EXCL;
    return flags;
}

/* The descriptors whose next write the torn mode splits: those of an O_TRUNC
 * open. Each open sets or clears the mark of its descriptor, so a number that a
 * later open reuses keeps no old mark. The write splits only a descriptor under
 * the root, which also spares a marked number that a pipe or socket reused. */
static unsigned char truncated[65536];

/* What the stale and estale modes remember of each path this process opened
 * read-only under the root: the file it named and, for stale, the bytes it held.
 * A full table passes new paths through. PRISM's ranks open files from one
 * thread, so the table takes no lock. */
static struct seen {
    char *path;
    int known;
    dev_t dev;
    ino_t ino;
    unsigned char *data;
    size_t len;
} seen[1024];
static size_t seen_len;

static struct seen *seen_slot(const char *path) {
    for (size_t i = 0; i < seen_len; i++)
        if (strcmp(seen[i].path, path) == 0)
            return &seen[i];
    if (seen_len == sizeof seen / sizeof seen[0])
        return NULL;
    seen[seen_len].path = strdup(path);
    return seen[seen_len].path == NULL ? NULL : &seen[seen_len++];
}

/* The first open of a path returns fd, and each later one an in-memory copy of
 * what the previous one read, as a client that refreshes its cached pages only
 * after the open returns would. A copy that fails returns fd. memfd_create goes
 * through syscall(2), since its C library wrapper needs glibc 2.27. */
static int stale_open(struct seen *s, int flags, int fd, const struct stat *st) {
    size_t len = (size_t)st->st_size;
    unsigned char *now = malloc(len + 1); /* malloc(0) may return NULL */
    if (now == NULL || pread(fd, now, len, 0) != (ssize_t)len) {
        free(now);
        return fd;
    }
    unsigned char *then = s->data;
    size_t then_len = s->len;
    s->data = now;
    s->len = len;
    if (!s->known) {
        s->known = 1;
        return fd;
    }
    int copy = (int)syscall(SYS_memfd_create, "prism-nc-stale",
                            flags & O_CLOEXEC ? MFD_CLOEXEC : 0);
    int ok = copy >= 0 && write(copy, then, then_len) == (ssize_t)then_len &&
             lseek(copy, 0, SEEK_SET) == 0;
    free(then);
    if (!ok) {
        if (copy >= 0)
            close(copy);
        return fd;
    }
    close(fd);
    return copy;
}

/* An open of a path that names another file than at its previous one fails
 * once with ESTALE, as a reopen through a client's cached file handle does after
 * another client replaced the file. errno(3) says of ESTALE: "This error can
 * occur for NFS and for other filesystems." */
static int estale_open(struct seen *s, int fd, const struct stat *st) {
    int moved = s->known && (s->dev != st->st_dev || s->ino != st->st_ino);
    s->known = 1;
    s->dev = st->st_dev;
    s->ino = st->st_ino;
    if (!moved)
        return fd;
    close(fd);
    errno = ESTALE;
    return -1;
}

/* The paths this process opened under the root with O_CREAT, which the hide
 * mode never hides from it, as an NFS client sees its own creates at once. So a
 * rank can list and remove the files it made. Paths, not inodes, since a file
 * that another rank creates can take the inode of one this rank removed. A full
 * table records no more. */
static char *own[1024];
static size_t own_len;

/* Whether the file of type and ctime ctim is hidden from this process at path.
 * Callers pass the fields, since stat64 fills a struct of its own type. */
static int hidden(const char *path, mode_t type, struct timespec ctim) {
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    long long age = (now.tv_sec - ctim.tv_sec) * 1000000000LL +
                    (now.tv_nsec - ctim.tv_nsec);
    if (!S_ISREG(type) || age >= HIDE_NS)
        return 0;
    for (size_t i = 0; i < own_len; i++)
        if (strcmp(own[i], path) == 0)
            return 0;
    return 1;
}

static int hide_open(const char *path, int flags, int fd) {
    struct stat st;
    if (flags & O_CREAT) {
        if (own_len < sizeof own / sizeof own[0] &&
            (own[own_len] = strdup(path)) != NULL)
            own_len++;
        return fd;
    }
    if (fstat(fd, &st) != 0 || !hidden(path, st.st_mode, st.st_ctim))
        return fd;
    close(fd);
    errno = ENOENT;
    return -1;
}

/* The torn mode marks the descriptor, the hide mode acts on every open under
 * the root, and the stale and estale modes on a read-only open of a regular file
 * under the root. */
static int after_open(const char *path, int flags, int fd) {
    struct stat st;
    struct seen *s;
    if (mode == M_TORN && (unsigned)fd < sizeof truncated)
        truncated[fd] = (flags & O_TRUNC) != 0;
    if (mode == M_HIDE && fd >= 0 && under_root(path))
        return hide_open(path, flags, fd);
    if ((mode != M_STALE && mode != M_ESTALE) || fd < 0 || !under_root(path) ||
        (flags & O_ACCMODE) != O_RDONLY || fstat(fd, &st) != 0 ||
        !S_ISREG(st.st_mode) || (s = seen_slot(path)) == NULL)
        return fd;
    return mode == M_STALE ? stale_open(s, flags, fd, &st)
                           : estale_open(s, fd, &st);
}

int open(const char *path, int flags, ...) {
    va_list ap;
    va_start(ap, flags);
    mode_t m = mode_arg(flags, ap);
    va_end(ap);
    int counted = knee_enter(under_root(path));
    int fd = next_open(path, open_flags(path, flags), m);
    knee_leave(counted);
    return after_open(path, flags, fd);
}

int open64(const char *path, int flags, ...) {
    va_list ap;
    va_start(ap, flags);
    mode_t m = mode_arg(flags, ap);
    va_end(ap);
    int counted = knee_enter(under_root(path));
    int fd = next_open64(path, open_flags(path, flags), m);
    knee_leave(counted);
    return after_open(path, flags, fd);
}

int openat(int dirfd, const char *path, int flags, ...) {
    va_list ap;
    va_start(ap, flags);
    mode_t m = mode_arg(flags, ap);
    va_end(ap);
    int counted = knee_enter(under_root(path));
    int fd = next_openat(dirfd, path, open_flags(path, flags), m);
    knee_leave(counted);
    return after_open(path, flags, fd);
}

int openat64(int dirfd, const char *path, int flags, ...) {
    va_list ap;
    va_start(ap, flags);
    mode_t m = mode_arg(flags, ap);
    va_end(ap);
    int counted = knee_enter(under_root(path));
    int fd = next_openat64(dirfd, path, open_flags(path, flags), m);
    knee_leave(counted);
    return after_open(path, flags, fd);
}

static int skip_lock(int fd, int cmd) {
    return mode == M_LOCK &&
           (cmd == F_SETLK || cmd == F_SETLKW || cmd == F_OFD_SETLK ||
            cmd == F_OFD_SETLKW) &&
           fd_under_root(fd);
}

/* fcntl(2) takes one argument after cmd, an int or a pointer. The System V
 * AMD64 psABI ("Parameter Passing", section 3.2.3) and AAPCS64 ("Parameter
 * passing rules") pass either kind in the same 64-bit general-purpose register,
 * %rdx or x2, or in the same 8-byte stack slot. So a pointer-sized read passes an
 * int on with the low 32 bits that the next fcntl reads unchanged. */
int fcntl(int fd, int cmd, ...) {
    va_list ap;
    va_start(ap, cmd);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    return skip_lock(fd, cmd) ? 0 : next_fcntl(fd, cmd, arg);
}

int fcntl64(int fd, int cmd, ...) {
    va_list ap;
    va_start(ap, cmd);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    return skip_lock(fd, cmd) ? 0 : next_fcntl64(fd, cmd, arg);
}

int flock(int fd, int op) {
    return mode == M_LOCK && fd_under_root(fd) ? 0 : next_flock(fd, op);
}

/* A file's size can reach a reader before its data, as on a client that sends
 * the new size ahead of the bytes, and the reader then finds zeros. The hole
 * mode makes that window on a local mount. It clears O_APPEND for its one
 * pwrite, since on Linux a pwrite on an O_APPEND descriptor appends whatever its
 * offset (pwrite(2), BUGS), which would leave the zeros and write the bytes after
 * them. One writer holds each swarm.board board, so nothing else appends to the
 * file in between. */
static ssize_t hole_write(int fd, const void *buf, size_t n, int flags) {
    struct stat st;
    if (fstat(fd, &st) != 0 || ftruncate(fd, st.st_size + (off_t)n) != 0)
        return -1;
    sleep_ns(GAP_NS);
    next_fcntl(fd, F_SETFL, flags & ~O_APPEND);
    ssize_t wrote = next_pwrite(fd, buf, n, st.st_size);
    next_fcntl(fd, F_SETFL, flags);
    return wrote;
}

/* Whether the drop mode drops this write to fd: the third of this process to a
 * file under the root whose name ends in .open. */
static int drops(int fd) {
    static int writes;
    return mode == M_DROP && fd_ends_with(fd, ".open") && ++writes == 3;
}

/* The rename that the manifest_first mode holds back, as from and to. */
static char held_from[PATH_MAX], held_to[PATH_MAX];

/* Between an O_TRUNC open and the writes after it, a reader can find the file
 * empty or partly written, since POSIX makes one write atomic, not a truncate
 * followed by writes (write(2), open(2) O_TRUNC). The torn mode holds each of
 * the two windows open for TORN_NS and returns a short count, after which a
 * caller that loops until done writes the rest. */
ssize_t write(int fd, const void *buf, size_t n) {
    int flags;
    if (mode == M_HOLE && (flags = next_fcntl(fd, F_GETFL)) >= 0 &&
        (flags & O_APPEND) && fd_under_root(fd))
        return hole_write(fd, buf, n, flags);
    if (drops(fd))
        return (ssize_t)n;
    if (mode == M_MANIFEST_FIRST && held_to[0] != '\0' &&
        fd_ends_with(fd, "/manifest")) {
        ssize_t rc = next_write(fd, buf, n);
        sleep_ns(MANIFEST_FIRST_NS);
        next_rename(held_from, held_to);
        held_to[0] = '\0';
        return rc;
    }
    if (mode != M_TORN || (unsigned)fd >= sizeof truncated || !truncated[fd])
        return next_write(fd, buf, n);
    truncated[fd] = 0;
    if (!fd_under_root(fd))
        return next_write(fd, buf, n);
    sleep_ns(TORN_NS);
    ssize_t half = next_write(fd, buf, (n + 1) / 2);
    sleep_ns(TORN_NS);
    return half;
}

ssize_t writev(int fd, const struct iovec *iov, int count) {
    if (!drops(fd))
        return next_writev(fd, iov, count);
    ssize_t n = 0;
    for (int i = 0; i < count; i++)
        n += (ssize_t)iov[i].iov_len;
    return n;
}

static int waits_before_pwrite(int fd) {
    return (mode == M_LOCK || mode == M_EXCL) && fd_under_root(fd);
}

ssize_t pwrite(int fd, const void *buf, size_t n, off_t off) {
    if (waits_before_pwrite(fd))
        sleep_ns(GAP_NS);
    return next_pwrite(fd, buf, n, off);
}

ssize_t pwrite64(int fd, const void *buf, size_t n, off64_t off) {
    if (waits_before_pwrite(fd))
        sleep_ns(GAP_NS);
    return next_pwrite64(fd, buf, n, off);
}

static int copy_rename(const char *from, const char *to) {
    int in = next_open(from, O_RDONLY | O_CLOEXEC);
    if (in < 0)
        return -1;
    struct stat st;
    if (fstat(in, &st) != 0 || S_ISDIR(st.st_mode)) {
        close(in);
        return next_rename(from, to);
    }
    if (unlink(to) != 0 && errno != ENOENT) {
        int err = errno;
        close(in);
        errno = err;
        return -1;
    }
    sleep_ns(GAP_NS);
    int out = next_open(to, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                        st.st_mode & 07777);
    if (out < 0) {
        int err = errno;
        close(in);
        errno = err;
        return -1;
    }
    char buf[65536];
    ssize_t n;
    while ((n = read(in, buf, sizeof buf)) > 0)
        if (write(out, buf, (size_t)n) != n)
            die("short write while copying a renamed file");
    close(out);
    close(in);
    unlink(from);
    return 0;
}

/* Returns whether the manifest_first mode holds back the rename of from to to,
 * which the next write to a manifest makes. */
static int holds_rename(const char *from, const char *to) {
    if (mode != M_MANIFEST_FIRST || !under_root(from) || !under_root(to) ||
        !ends_with(to, ".seg"))
        return 0;
    snprintf(held_from, sizeof held_from, "%s", from);
    snprintf(held_to, sizeof held_to, "%s", to);
    return 1;
}

int rename(const char *from, const char *to) {
    if (mode == M_RENAME && under_root(from) && under_root(to))
        return copy_rename(from, to);
    if (holds_rename(from, to))
        return 0;
    int counted = knee_enter(under_root(from) || under_root(to));
    int rc = next_rename(from, to);
    knee_leave(counted);
    return rc;
}

int renameat(int fromfd, const char *from, int tofd, const char *to) {
    if (mode == M_RENAME && under_root(from) && under_root(to))
        return copy_rename(from, to);
    if (holds_rename(from, to))
        return 0;
    int counted = knee_enter(under_root(from) || under_root(to));
    int rc = next_renameat(fromfd, from, tofd, to);
    knee_leave(counted);
    return rc;
}

/* Each holder of an excl lock file unlinks it to release it, so a second
 * holder's unlink finds it gone. */
int unlink(const char *path) {
    int counted = knee_enter(under_root(path));
    int rc = next_unlink(path);
    knee_leave(counted);
    return rc != 0 && errno == ENOENT && mode == M_EXCL && under_root(path) ? 0 : rc;
}

int unlinkat(int dirfd, const char *path, int flags) {
    int counted = knee_enter(under_root(path));
    int rc = next_unlinkat(dirfd, path, flags);
    knee_leave(counted);
    return rc != 0 && errno == ENOENT && mode == M_EXCL && under_root(path) ? 0 : rc;
}

/* Whether readdir64 skips the entry name of the directory stream d. */
static int hidden_entry(DIR *d, const char *name) {
    char path[PATH_MAX + 256];
    struct stat st;
    if (!fd_path_under_root(dirfd(d), path))
        return 0;
    size_t n = strlen(path);
    snprintf(path + n, sizeof path - n, "/%s", name);
    return lstat(path, &st) == 0 && hidden(path, st.st_mode, st.st_ctim);
}

DIR *opendir(const char *path) {
    int counted = knee_enter(under_root(path));
    DIR *d = next_opendir(path);
    knee_leave(counted);
    return d;
}

/* Python lists a directory through readdir64. */
struct dirent64 *readdir64(DIR *d) {
    struct dirent64 *e;
    while ((e = next_readdir64(d)) != NULL && mode == M_HIDE &&
           hidden_entry(d, e->d_name))
        ;
    return e;
}

int link(const char *from, const char *to) {
    int counted = knee_enter(under_root(from) || under_root(to));
    int rc = next_link(from, to);
    knee_leave(counted);
    return rc != 0 && errno == EEXIST && mode == M_LINK && under_root(to) ? 0 : rc;
}

int linkat(int fromfd, const char *from, int tofd, const char *to, int flags) {
    int counted = knee_enter(under_root(from) || under_root(to));
    int rc = next_linkat(fromfd, from, tofd, to, flags);
    knee_leave(counted);
    return rc != 0 && errno == EEXIST && mode == M_LINK && under_root(to) ? 0 : rc;
}

#if __GLIBC_PREREQ(2, 33)
/* Whether the hide mode makes a stat that found the file of type and ctime ctim
 * at path fail with ENOENT, as the lookup of a new name does on another NFS
 * client. */
static int hide_stat(const char *path, mode_t type, struct timespec ctim) {
    if (mode != M_HIDE || !under_root(path) || !hidden(path, type, ctim))
        return 0;
    errno = ENOENT;
    return 1;
}

int stat(const char *path, struct stat *st) {
    int counted = knee_enter(under_root(path));
    int rc = next_stat(path, st);
    knee_leave(counted);
    return rc == 0 && hide_stat(path, st->st_mode, st->st_ctim) ? -1 : rc;
}

int stat64(const char *path, struct stat64 *st) {
    int counted = knee_enter(under_root(path));
    int rc = next_stat64(path, st);
    knee_leave(counted);
    return rc == 0 && hide_stat(path, st->st_mode, st->st_ctim) ? -1 : rc;
}

int lstat(const char *path, struct stat *st) {
    int counted = knee_enter(under_root(path));
    int rc = next_lstat(path, st);
    knee_leave(counted);
    return rc;
}

int lstat64(const char *path, struct stat64 *st) {
    int counted = knee_enter(under_root(path));
    int rc = next_lstat64(path, st);
    knee_leave(counted);
    return rc;
}

int fstatat(int dirfd, const char *path, struct stat *st, int flags) {
    int counted = knee_enter(under_root(path));
    int rc = next_fstatat(dirfd, path, st, flags);
    knee_leave(counted);
    return rc;
}

int fstatat64(int dirfd, const char *path, struct stat64 *st, int flags) {
    int counted = knee_enter(under_root(path));
    int rc = next_fstatat64(dirfd, path, st, flags);
    knee_leave(counted);
    return rc;
}
#endif
