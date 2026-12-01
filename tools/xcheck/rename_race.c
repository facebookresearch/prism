/* Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 *
 * A rename race that shares no code with PRISM, in which one writer renames new
 * files over a name while readers look the name up by stat, open, or read and
 * count every errno.
 *
 *   rename_race --role writer --dir DIR [--name NAME] [--seconds S] [--renames R]
 *               [--interval-us N] [--writer-mode rename|gap] [--hold]
 *               [--pause-fifo FIFO] [--size BYTES] [--label L]
 *   rename_race --role reader --dir DIR [--name NAME] [--seconds S]
 *               [--lookups N] [--syscall stat|open|read] [--hold]
 *               [--pause-fifo FIFO] [--size BYTES] [--label L]
 *   rename_race --errname N
 *
 * The writer writes each version of DIR/NAME (NAME f0), SIZE bytes (4096) led by
 * a 16-byte header of its version and pid as little-endian 64-bit integers, to
 * DIR/.NAME.tmp.<pid> and renames it over DIR/NAME, sleeping N microseconds (0)
 * after each rename, until it has made R renames (no limit) or S seconds (60)
 * have passed since its loop began. R must be above 0, and a failed rename
 * counts toward it. Versions count from 1 in each writer, which first writes
 * version 1 when DIR/NAME is missing.
 * Its rename does not count toward R. Under --writer-mode gap it unlinks DIR/NAME
 * and waits 1 ms before each rename, a window in which readers must find the name
 * missing, so the tool shows that it can see a miss. --hold opens DIR/NAME
 * read-only before each rename and closes it after. --pause-fifo makes each wait,
 * the gap's 1 ms and the N microseconds after each rename, a wait for one byte
 * from the FIFO, so a caller decides when the writer goes on: a gap writer then
 * keeps the name missing until it is told to go on, or until S seconds have
 * passed since its loop began, when it puts the name back and ends.
 *
 * A reader looks DIR/NAME up until it has made N lookups (3000000) or S seconds
 * (60) pass: stat(2), open(2) then fstat(2), or open(2) then read(2) of up to
 * SIZE + 1 bytes. A lookup that sees a size other than SIZE is torn. A read whose
 * version is below the highest this reader has read is older. Any other lookup
 * that does not fail is ok. --hold keeps each opened descriptor until the next
 * open succeeds. --pause-fifo makes each lookup first wait for one byte from the
 * FIFO, so a caller decides how many lookups each state of the name gets, and
 * the loop ends when S seconds pass during such a wait.
 *
 * Give each run a new NAME or an empty DIR, and start readers once DIR/NAME
 * exists. A reader that starts earlier counts misses, and one that reads a file
 * an earlier writer left counts older reads, since every writer counts from 1.
 *
 * Each process prints one JSON object on stdout when its loop ends, also after
 * SIGINT or SIGTERM, with `format` 1, the version of its fields. `errors` counts
 * each failed call by "<call> <ERRNAME>". A reader's `first` holds, for the first
 * error of each key, its lookup, its time since the loop began, and the inode
 * (stat, open) or version (read) that the ok lookups just before and after it
 * saw, null when there was none. `dir_fs` names DIR's filesystem by its statfs(2)
 * magic number. An errno that ERRNAMES lacks is named "errno N", and --errname
 * prints the name the tool gives errno N.
 *
 * Exit codes: 0 when the loop ends, misses included, 1 when a call that the run
 * needs fails, such as the writer's open of its temp file, and 2 on a usage error.
 *
 * Build: cc -O2 -Wall -Wextra -o rename_race rename_race.c
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <time.h>
#include <unistd.h>

enum call {
    C_STAT, C_OPEN, C_FSTAT, C_READ, C_RENAME, C_UNLINK, C_HOLD, NCALLS
};
static const char *const call_names[] = {
    "stat", "open", "fstat", "read", "rename", "unlink", "hold",
};

/* The kernel returns errnos below 4096 (MAX_ERRNO, include/linux/err.h). */
#define NERRNO 4096

#define E(x) {x, #x}
static const struct { int n; const char *name; } ERRNAMES[] = {
    E(EPERM), E(ENOENT), E(EINTR), E(EIO), E(ENXIO), E(EBADF), E(EAGAIN),
    E(ENOMEM), E(EACCES), E(EBUSY), E(EEXIST), E(ENODEV), E(ENOTDIR), E(EISDIR),
    E(EINVAL), E(ENFILE), E(EMFILE), E(ETXTBSY), E(EFBIG), E(ENOSPC), E(EROFS),
    E(EMLINK), E(ENAMETOOLONG), E(ENOLCK), E(ENOSYS), E(ENOTEMPTY), E(ELOOP),
    E(EOVERFLOW), E(ECONNABORTED), E(ECONNRESET), E(ENOTCONN), E(ESHUTDOWN),
    E(ETIMEDOUT), E(EHOSTDOWN), E(EHOSTUNREACH), E(ESTALE), E(EREMOTEIO),
    E(EDQUOT), E(ECANCELED),
};

/* Magic numbers of statfs(2), from include/uapi/linux/magic.h, Lustre's
 * LL_SUPER_MAGIC from the Lustre client source, and ZFS_SUPER_MAGIC from the
 * OpenZFS source. ext2, ext3, and ext4 share one, and so do NFS versions 3 and 4. */
static const struct { long magic; const char *name; } FILESYSTEMS[] = {
    {0xEF53, "ext4"},      {0x58465342, "xfs"}, {0x9123683E, "btrfs"},
    {0x01021994, "tmpfs"}, {0x2FC12FC1, "zfs"}, {0x6969, "nfs"},
    {0x0BD00BD0, "lustre"},
};

enum syscall { S_STAT, S_OPEN, S_READ };
static const char *const syscall_names[] = {"stat", "open", "read"};

static struct {
    const char *dir, *name, *label, *dir_fs, *pause_fifo;
    double seconds;
    long long lookups, rename_limit, interval_us, size;
    int writer, gap, hold;
    enum syscall syscall;
} opt = {.name = "f0", .label = "A", .seconds = 60, .lookups = 3000000,
         .rename_limit = LLONG_MAX, .size = 4096};

struct witness {
    long long lookup, t_ns;
    uint64_t before, after;
    int seen, has_before, has_after;
};

static long long counts[NCALLS][NERRNO];
static struct witness first[NCALLS][NERRNO];
/* Whether a witness waits for the lookup that succeeds after it. */
static int pending;
/* The reader's lookups so far, its ok lookups, and the inode or version of the
 * last ok one. */
static long long lookup_n, nok;
static uint64_t prev;
static long long t0;
static volatile sig_atomic_t stop;

static long long now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static void sleep_ns(long long ns)
{
    struct timespec ts = {ns / 1000000000LL, ns % 1000000000LL};
    nanosleep(&ts, NULL);
}

static void on_signal(int sig)
{
    (void)sig;
    stop = 1;
}

static const char *errname(int n)
{
    static char buf[32];
    for (size_t i = 0; i < sizeof ERRNAMES / sizeof ERRNAMES[0]; i++)
        if (ERRNAMES[i].n == n)
            return ERRNAMES[i].name;
    snprintf(buf, sizeof buf, "errno %d", n);
    return buf;
}

static void usage(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs("rename_race: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(2);
}

static void die(const char *call, const char *path)
{
    fprintf(stderr, "rename_race: %s of %s raised %s\n", call, path, errname(errno));
    exit(1);
}

enum outcome { FAILED = -1, OK, TORN };

/* Count the failed call by the current errno and keep the first witness of its
 * key. */
static int fail(enum call c)
{
    struct witness *w = &first[c][errno];
    counts[c][errno]++;
    if (!w->seen) {
        *w = (struct witness){.lookup = lookup_n, .t_ns = now_ns() - t0,
                              .before = prev, .seen = 1, .has_before = nok > 0};
        pending = 1;
    }
    return FAILED;
}

static void seen_ok(uint64_t value)
{
    for (int c = 0; pending && c < NCALLS; c++)
        for (int e = 0; e < NERRNO; e++)
            if (first[c][e].seen && !first[c][e].has_after) {
                first[c][e].after = value;
                first[c][e].has_after = 1;
            }
    pending = 0;
    prev = value;
    nok++;
}

static int parse_long(const char *s, long long *out)
{
    char *end;
    errno = 0;
    *out = strtoll(s, &end, 10);
    return errno == 0 && end != s && *end == '\0';
}

static void put_le64(unsigned char *p, uint64_t v)
{
    for (int i = 0; i < 8; i++)
        p[i] = (unsigned char)(v >> (8 * i));
}

static uint64_t get_le64(const unsigned char *p)
{
    uint64_t v = 0;
    for (int i = 0; i < 8; i++)
        v |= (uint64_t)p[i] << (8 * i);
    return v;
}

static void write_version(const char *tmp, uint64_t v, unsigned char *buf)
{
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
        die("open", tmp);
    put_le64(buf, v);
    put_le64(buf + 8, (uint64_t)getpid());
    for (long long done = 0; done < opt.size;) {
        ssize_t n = write(fd, buf + done, (size_t)(opt.size - done));
        if (n < 0)
            die("write", tmp);
        done += n;
    }
    if (close(fd))
        die("close", tmp);
}

static void print_head(void)
{
    printf("{\"tool\": \"rename_race\", \"format\": 1, \"role\": \"%s\", "
           "\"label\": \"%s\", \"dir_fs\": \"%s\", \"size\": %lld, \"hold\": %s, ",
           opt.writer ? "writer" : "reader", opt.label, opt.dir_fs, opt.size,
           opt.hold ? "true" : "false");
}

static void print_errors(void)
{
    const char *sep = "";
    printf("\"errors\": {");
    for (int c = 0; c < NCALLS; c++)
        for (int e = 0; e < NERRNO; e++)
            if (counts[c][e]) {
                printf("%s\"%s %s\": %lld", sep, call_names[c], errname(e),
                       counts[c][e]);
                sep = ", ";
            }
    printf("}");
}

static void print_value(const char *what, const char *when, int has, uint64_t v)
{
    if (has)
        printf("\"%s_%s\": %llu", what, when, (unsigned long long)v);
    else
        printf("\"%s_%s\": null", what, when);
}

static void print_first(void)
{
    const char *what = opt.syscall == S_READ ? "ver" : "ino", *sep = "";
    printf("\"first\": {");
    for (int c = 0; c < NCALLS; c++)
        for (int e = 0; e < NERRNO; e++) {
            struct witness *w = &first[c][e];
            if (!w->seen)
                continue;
            printf("%s\"%s %s\": {\"lookup\": %lld, \"t_ns\": %lld, ", sep,
                   call_names[c], errname(e), w->lookup, w->t_ns);
            print_value(what, "before", w->has_before, w->before);
            printf(", ");
            print_value(what, "after", w->has_after, w->after);
            printf("}");
            sep = ", ";
        }
    printf("}");
}

/* Wait sleep_ns(ns), or under --pause-fifo until one byte arrives from the FIFO
 * or the clock reaches deadline, the end of the loop. The FIFO is read without
 * blocking every millisecond, so the deadline holds while no process writes to
 * the FIFO, also at the EOF that a FIFO with no writer gives, and SIGINT or
 * SIGTERM ends either wait early whenever it lands. */
static void wait_ns(long long ns, long long deadline)
{
    if (!opt.pause_fifo) {
        sleep_ns(ns);
        return;
    }
    char byte;
    int fd = open(opt.pause_fifo, O_RDONLY | O_NONBLOCK);
    if (fd < 0)
        die("open", opt.pause_fifo);
    while (!stop && now_ns() < deadline && read(fd, &byte, 1) != 1)
        sleep_ns(1000000);
    close(fd);
}

static void writer(const char *path, const char *tmp, unsigned char *buf)
{
    struct stat st;
    uint64_t v = 0;
    long long renames = 0;
    if (stat(path, &st)) {
        write_version(tmp, ++v, buf);
        if (rename(tmp, path))
            die("rename", tmp);
    }
    long long attempts = 0;
    t0 = now_ns();
    long long deadline = t0 + (long long)(opt.seconds * 1e9);
    while (attempts < opt.rename_limit && !stop && now_ns() < deadline) {
        attempts++;
        write_version(tmp, ++v, buf);
        int h = -1;
        if (opt.hold && (h = open(path, O_RDONLY)) < 0)
            fail(C_HOLD);
        if (opt.gap) {
            if (unlink(path))
                fail(C_UNLINK);
            wait_ns(1000000, deadline);
        }
        if (rename(tmp, path))
            fail(C_RENAME);
        else
            renames++;
        /* A read-only descriptor has nothing to flush, so its close reports no
         * error to count, here and in lookup. */
        if (h >= 0)
            close(h);
        if (opt.interval_us > 0 || opt.pause_fifo)
            wait_ns(opt.interval_us * 1000, deadline);
    }
    print_head();
    printf("\"mode\": \"%s\", \"interval_us\": %lld, \"renames\": %lld, ",
           opt.gap ? "gap" : "rename", opt.interval_us, renames);
    print_errors();
}

/* One lookup of path. On OK, *value holds the inode (stat, open) or the version
 * (read) it saw. */
static int lookup(const char *path, int *held, unsigned char *buf, uint64_t *value)
{
    struct stat st;
    if (opt.syscall == S_STAT) {
        if (stat(path, &st))
            return fail(C_STAT);
        *value = st.st_ino;
        return st.st_size == opt.size ? OK : TORN;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return fail(C_OPEN);
    int out;
    if (opt.syscall == S_OPEN) {
        if (fstat(fd, &st)) {
            out = fail(C_FSTAT);
        } else {
            *value = st.st_ino;
            out = st.st_size == opt.size ? OK : TORN;
        }
    } else {
        long long len = 0;
        ssize_t n;
        while (len <= opt.size &&
               (n = read(fd, buf + len, (size_t)(opt.size + 1 - len))) > 0)
            len += n;
        if (len <= opt.size && n < 0) {
            out = fail(C_READ);
        } else if (len == opt.size) {
            *value = get_le64(buf);
            out = OK;
        } else {
            out = TORN;
        }
    }
    int done = fd;
    if (opt.hold) {
        done = *held;
        *held = fd;
    }
    if (done >= 0)
        close(done);
    return out;
}

static void reader(const char *path, unsigned char *buf, long long deadline)
{
    long long torn = 0, older = 0;
    uint64_t top = 0, value = 0;
    int held = -1;
    while (lookup_n < opt.lookups && !stop && now_ns() < deadline) {
        if (opt.pause_fifo) {
            wait_ns(0, deadline);
            if (stop || now_ns() >= deadline)
                break;
        }
        lookup_n++;
        int out = lookup(path, &held, buf, &value);
        if (out == TORN) {
            torn++;
        } else if (out == OK && opt.syscall == S_READ && value < top) {
            older++;
        } else if (out == OK) {
            top = value;
            seen_ok(value);
        }
    }
    print_head();
    printf("\"syscall\": \"%s\", \"lookups\": %lld, \"ok\": %lld, \"torn\": %lld, ",
           syscall_names[opt.syscall], lookup_n, nok, torn);
    if (opt.syscall == S_READ)
        printf("\"older\": %lld, ", older);
    else
        printf("\"older\": null, ");
    print_errors();
    printf(", ");
    print_first();
}

static void parse_args(int argc, char **argv)
{
    const char *role = "", *mode = "rename", *syscall = "stat";
    long long n;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--hold")) {
            opt.hold = 1;
            continue;
        }
        if (i + 1 == argc)
            usage("%s needs a value", a);
        const char *v = argv[++i];
        char *end;
        if (!strcmp(a, "--role")) {
            role = v;
        } else if (!strcmp(a, "--dir")) {
            opt.dir = v;
        } else if (!strcmp(a, "--name")) {
            opt.name = v;
        } else if (!strcmp(a, "--label")) {
            opt.label = v;
        } else if (!strcmp(a, "--writer-mode")) {
            mode = v;
        } else if (!strcmp(a, "--pause-fifo")) {
            opt.pause_fifo = v;
        } else if (!strcmp(a, "--syscall")) {
            syscall = v;
        } else if (!strcmp(a, "--seconds")) {
            opt.seconds = strtod(v, &end);
            if (*end || !(opt.seconds > 0 && opt.seconds < 1e9))
                usage("--seconds must be above 0 and below 1e9");
        } else if (!strcmp(a, "--lookups")) {
            if (!parse_long(v, &opt.lookups) || opt.lookups <= 0)
                usage("--lookups must be above 0");
        } else if (!strcmp(a, "--renames")) {
            if (!parse_long(v, &opt.rename_limit) || opt.rename_limit <= 0)
                usage("--renames must be above 0");
        } else if (!strcmp(a, "--interval-us")) {
            if (!parse_long(v, &opt.interval_us) || opt.interval_us < 0)
                usage("--interval-us must be 0 or more");
        } else if (!strcmp(a, "--size")) {
            if (!parse_long(v, &opt.size) || opt.size < 16)
                usage("--size must be at least 16, the header's bytes");
        } else if (!strcmp(a, "--errname")) {
            if (!parse_long(v, &n))
                usage("--errname needs an integer");
            puts(errname((int)n));
            exit(0);
        } else {
            usage("unknown option %s", a);
        }
    }
    opt.writer = !strcmp(role, "writer");
    if (!opt.writer && strcmp(role, "reader"))
        usage("--role must be writer or reader");
    struct stat st;
    if (!opt.dir || opt.dir[0] != '/' || stat(opt.dir, &st) || !S_ISDIR(st.st_mode))
        usage("--dir must be an existing absolute directory");
    if (!*opt.name || strchr(opt.name, '/'))
        usage("--name must be a file name without /");
    const char *ok = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                     "abcdefghijklmnopqrstuvwxyz0123456789._-";
    if (opt.label[strspn(opt.label, ok)])
        usage("--label must hold only letters, digits, '.', '_', or '-'");
    opt.gap = !strcmp(mode, "gap");
    if (!opt.gap && strcmp(mode, "rename"))
        usage("--writer-mode must be rename or gap");
    if (!strcmp(syscall, "open"))
        opt.syscall = S_OPEN;
    else if (!strcmp(syscall, "read"))
        opt.syscall = S_READ;
    else if (strcmp(syscall, "stat"))
        usage("--syscall must be stat, open, or read");
    if (!opt.writer && opt.hold && opt.syscall == S_STAT)
        usage("--hold needs --syscall open or read for a reader");
}

int main(int argc, char **argv)
{
    parse_args(argc, argv);

    struct statfs sf;
    if (statfs(opt.dir, &sf))
        die("statfs", opt.dir);
    char hex[32];
    snprintf(hex, sizeof hex, "0x%lx", (long)sf.f_type);
    opt.dir_fs = hex;
    for (size_t i = 0; i < sizeof FILESYSTEMS / sizeof FILESYSTEMS[0]; i++)
        if (FILESYSTEMS[i].magic == (long)sf.f_type)
            opt.dir_fs = FILESYSTEMS[i].name;

    char *path, *tmp;
    unsigned char *buf = calloc(1, (size_t)opt.size + 1);
    if (!buf || asprintf(&path, "%s/%s", opt.dir, opt.name) < 0 ||
        asprintf(&tmp, "%s/.%s.tmp.%ld", opt.dir, opt.name, (long)getpid()) < 0)
        die("malloc", opt.dir);

    struct sigaction sa = {.sa_handler = on_signal};
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    if (opt.writer) {
        writer(path, tmp, buf);
    } else {
        t0 = now_ns();
        reader(path, buf, t0 + (long long)(opt.seconds * 1e9));
    }
    printf(", \"elapsed_ns\": %lld}\n", now_ns() - t0);
    return 0;
}
