// clockmgr: raise a CPU cluster's minimum clock just before a target's predicted short wake-up (2026-12-25).
//
// Why: schedutil lowers the clock in every idle gap, so a short periodic wake-up (a tray script's refresh) runs at a
// low clock: on an A73 it takes 7.8 ms instead of 3.8 ms at the full clock (research/axi-sram-pagetables/README.md).
// The stock kernel has no per-task clamp (CONFIG_UCLAMP_TASK is off), so this raises the cluster's minimum clock
// (cpufreq policyN/scaling_min_freq, writable by jordan after root step 318 / 320) around each wake-up instead.
// uclamp mode (2026-12-26, full-upgrade kernel 6.12.73-alta-up1 has CONFIG_UCLAMP_TASK): --uclamp-min N also sets
// each target thread's uclamp.min to N (0-1024) while it is watched (sched_setattr, no root: same owner), so the
// governor runs it at a high clock and the scheduler keeps it on an A73 whenever it runs; the value it had is put back
// when the manager exits. With --mode predict the cluster is still pre-raised before predicted wake-ups (so the ~1 ms
// clock change doesn't land inside the wake-up); with --mode observe only the clamp acts. Comparison (wake test,
// research/clock-manager/ab-up1): plain 7.9 ms median / 10.3 p90, predict 4.0 / 8.2, uclamp 4.6 / 5.2, both 3.9 / 4.6.
//
// How: one perf context-switch stream per target thread (software dummy event, user-level, no root): switch-in /
// switch-out records with CLOCK_MONOTONIC times and the CPU. An "episode" (one wake-up) starts at a switch-in after a
// quiet gap and ends when the thread has slept (a voluntary switch-out) for --quiet-us. When the gaps between episode
// starts are regular, the next start is predicted and the cluster the thread last ran on is raised --lead-us before
// it; with no prediction (or a missed one) the cluster is raised as soon as the thread wakes (reactive). The raise is
// dropped when the episode ends, after --cap-ms at most, or --tol-us after a predicted start that didn't come.
// Targets whose episodes run longer than --long-ms (median) are left alone: the governor raises the clock for them.
// On exit (SIGINT / SIGTERM / --duration) both minimums go back to what they were at start.
//
// Modes: observe (never writes: measures each target's episodes, the baseline), react, predict (predict + react).
// As a service (2026-12-26, alta-clockmgr.service): --rescan-s finds restarted targets, exited ones are dropped,
// --status FILE is rewritten every --status-s seconds, and a minimum left at the maximum by a killed run is treated as
// left over (restored to cpuinfo_min_freq).
// Build: gcc -O2 -Wall -o clockmgr clockmgr.c
// Run:   ./clockmgr --mode observe -n npu-status/sram_status.py -n npu-status/gpu_status.py --duration 60
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <linux/perf_event.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/timerfd.h>
#include <time.h>
#include <unistd.h>

#define MAXT 32
#define NCL 2
#define RB_PAGES 8	/* data pages per ring buffer (a power of two) */
#define NSTART 9	/* episode starts kept for the period estimate */
#define NHIST 8192	/* per-target episode samples kept for the medians */

enum { M_OBSERVE, M_REACT, M_PREDICT };
enum { B_NONE, B_PRED, B_REACT };

struct cluster {
	const char *path;
	int fd;
	long orig_khz, boost_khz;
	int refs;
	uint64_t since, boosted_ns;
	long writes;
};

static struct cluster cl[NCL] = {
	{ "/sys/devices/system/cpu/cpufreq/policy0/scaling_min_freq", -1 },	/* A53: cpu0-1 */
	{ "/sys/devices/system/cpu/cpufreq/policy2/scaling_min_freq", -1 },	/* A73: cpu2-5 */
};

static int cluster_of(int cpu) { return cpu < 2 ? 0 : 1; }

struct target {
	int alive;
	pid_t tid;
	char name[96];
	int fd;
	struct perf_event_mmap_page *mp;
	char *data;
	uint64_t dsize;
	/* state */
	int running, last_cpu, in_ep, slept;
	uint64_t seg_start, ep_start, ep_last_out, ep_run, end_at;
	uint64_t starts[NSTART];
	int nstarts;
	uint64_t period, next_pred, pred_on_at, pred_off_at;
	int predictable, boost, boost_cl, pred_pending;
	uint64_t boost_since, boost_cap_at;
	/* stats */
	long episodes, hits, misses, boosts_pred, boosts_react, skipped_long, lost;
	uint64_t boosted_ns;
	uint32_t run_us[NHIST], wall_us[NHIST];
	long nh;
	int uc_set;		/* uclamp.min set by us; uc_orig = the value it had */
	uint32_t uc_orig;
};

static struct target tg[MAXT];
static int nt;
static int mode = M_PREDICT;
static uint64_t lead_ns = 2000000, quiet_ns = 3000000, cap_ns = 30000000, tol_ns = 3000000, long_ns = 50000000;
static volatile sig_atomic_t stop;
static int ep = -1;	/* epoll: target perf fds (data = slot) + the timerfd */
static long exited;
static int uclamp_min = -1;	/* --uclamp-min: -1 = off */
static long uc_ok, uc_fail;

/* sched_setattr / sched_getattr without depending on the libc's headers (layout = SCHED_ATTR_SIZE_VER1) */
struct alta_sched_attr {
	uint32_t size, sched_policy;
	uint64_t sched_flags;
	int32_t sched_nice;
	uint32_t sched_priority;
	uint64_t sched_runtime, sched_deadline, sched_period;
	uint32_t sched_util_min, sched_util_max;
};
#define ALTA_SCHED_FLAG_KEEP_POLICY 0x08
#define ALTA_SCHED_FLAG_KEEP_PARAMS 0x10
#define ALTA_SCHED_FLAG_UTIL_CLAMP_MIN 0x20

static uint64_t now_ns(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec;
}

static void on_sig(int s) { (void)s; stop = 1; }

static long read_long(const char *path)
{
	FILE *f = fopen(path, "r");
	long v = -1;
	if (f) {
		if (fscanf(f, "%ld", &v) != 1)
			v = -1;
		fclose(f);
	}
	return v;
}

static void cl_write(struct cluster *c, long khz)
{
	char b[32];
	int n = snprintf(b, sizeof b, "%ld\n", khz);
	if (pwrite(c->fd, b, n, 0) != n)
		fprintf(stderr, "clockmgr: write %s = %ld: %s\n", c->path, khz, strerror(errno));
	c->writes++;
}

static void cl_get(int i, uint64_t t)
{
	if (mode == M_OBSERVE)
		return;
	if (cl[i].refs++ == 0) {
		cl_write(&cl[i], cl[i].boost_khz);
		cl[i].since = t;
	}
}

static void cl_put(int i, uint64_t t)
{
	if (mode == M_OBSERVE)
		return;
	if (cl[i].refs > 0 && --cl[i].refs == 0) {
		cl_write(&cl[i], cl[i].orig_khz);
		cl[i].boosted_ns += t - cl[i].since;
	}
}

static int cmp_u32(const void *a, const void *b)
{
	uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
	return x < y ? -1 : x > y;
}

static uint32_t median_u32(const uint32_t *v, long n)
{
	if (n <= 0)
		return 0;
	uint32_t *c = malloc(n * sizeof *c);
	memcpy(c, v, n * sizeof *c);
	qsort(c, n, sizeof *c, cmp_u32);
	uint32_t m = c[n / 2];
	free(c);
	return m;
}

static int too_long(struct target *x)
{
	long n = x->nh < NHIST ? x->nh : NHIST;
	return n >= 5 && (uint64_t)median_u32(x->run_us, n) * 1000 > long_ns;
}

static void boost_on(struct target *x, int c, int kind, uint64_t t)
{
	if (x->boost || mode == M_OBSERVE)
		return;
	if (too_long(x)) { x->skipped_long++; return; }
	x->boost = kind;
	x->boost_cl = c;
	x->boost_since = t;
	x->boost_cap_at = t + cap_ns;
	if (kind == B_PRED) x->boosts_pred++; else x->boosts_react++;
	cl_get(c, t);
}

static void boost_off(struct target *x, uint64_t t)
{
	if (!x->boost)
		return;
	x->boosted_ns += t - x->boost_since;
	cl_put(x->boost_cl, t);
	x->boost = B_NONE;
}

static void update_prediction(struct target *x)
{
	x->predictable = 0;
	if (x->nstarts < 5)
		return;
	int n = x->nstarts < NSTART ? x->nstarts : NSTART;
	uint32_t iv[NSTART];
	int k = 0;
	for (int i = 1; i < n; i++) {
		uint64_t a = x->starts[(x->nstarts - i) % NSTART], b = x->starts[(x->nstarts - i - 1) % NSTART];
		iv[k++] = (uint32_t)((a - b) / 1000);
	}
	uint32_t m = median_u32(iv, k);
	uint64_t spread = 0;
	for (int i = 0; i < k && i < 4; i++) {
		uint64_t d = iv[i] > m ? iv[i] - m : m - iv[i];
		if (d > spread) spread = d;
	}
	uint64_t ok = (uint64_t)m / 50 > 2000 ? (uint64_t)m / 50 : 2000;	/* 2% of the period, at least 2 ms */
	if (spread <= ok && m > 5000) {
		x->period = (uint64_t)m * 1000;
		x->predictable = 1;
	}
}

static void episode_start(struct target *x, uint64_t t, int cpu)
{
	x->in_ep = 1;
	x->ep_start = t;
	x->ep_run = 0;
	x->starts[x->nstarts % NSTART] = t;
	x->nstarts++;
	if (x->pred_pending || x->boost == B_PRED) {
		uint64_t d = t > x->next_pred ? t - x->next_pred : x->next_pred - t;
		if (d <= tol_ns) x->hits++; else x->misses++;
	}
	x->pred_pending = 0;
	if (x->boost == B_PRED && x->boost_cl != cluster_of(cpu)) {	/* woke on the other cluster: move the raise */
		boost_off(x, t);
		boost_on(x, cluster_of(cpu), B_REACT, t);
	} else if (!x->boost && mode >= M_REACT) {
		boost_on(x, cluster_of(cpu), B_REACT, t);
	}
	if (x->boost)
		x->boost_cap_at = t + cap_ns;
}

static void episode_end(struct target *x, uint64_t t)
{
	x->in_ep = 0;
	x->episodes++;
	long i = x->nh++ % NHIST;
	x->run_us[i] = (uint32_t)(x->ep_run / 1000);
	x->wall_us[i] = (uint32_t)((x->ep_last_out - x->ep_start) / 1000);
	boost_off(x, t);
	update_prediction(x);
	if (x->predictable && mode == M_PREDICT) {
		x->next_pred = x->ep_start + x->period;
		while (x->next_pred < t + lead_ns / 2)	/* skipped beats: predict the next one ahead */
			x->next_pred += x->period;
		x->pred_on_at = x->next_pred - lead_ns;
		x->pred_off_at = x->next_pred + tol_ns;
		x->pred_pending = 1;
	}
}

static void on_switch(struct target *x, int out, int preempt, uint64_t t, int cpu)
{
	if (!out) {
		if (!x->in_ep)
			episode_start(x, t, cpu);
		x->running = 1;
		x->seg_start = t;
		x->last_cpu = cpu;
		x->slept = 0;
	} else {
		if (x->running)
			x->ep_run += t - x->seg_start;
		x->running = 0;
		x->ep_last_out = t;
		if (!preempt && x->in_ep) {
			x->slept = 1;
			x->end_at = t + quiet_ns;
		}
	}
}

static void drain(struct target *x)
{
	struct perf_event_mmap_page *mp = x->mp;
	uint64_t head = __atomic_load_n(&mp->data_head, __ATOMIC_ACQUIRE), tail = mp->data_tail;
	char buf[256];
	while (tail < head) {
		struct perf_event_header *h = (void *)(x->data + (tail % x->dsize));
		uint16_t sz = h->size;
		if (sz < sizeof *h || sz > sizeof buf)
			break;
		uint64_t off = tail % x->dsize;
		if (off + sz > x->dsize) {	/* wraps around the end */
			uint64_t first = x->dsize - off;
			memcpy(buf, x->data + off, first);
			memcpy(buf + first, x->data, sz - first);
		} else {
			memcpy(buf, x->data + off, sz);
		}
		h = (void *)buf;
		if (h->type == PERF_RECORD_SWITCH && sz >= sizeof *h + 24) {
			struct { uint32_t pid, tid; uint64_t time; uint32_t cpu, res; } *s = (void *)(buf + sizeof *h);
			int out = !!(h->misc & PERF_RECORD_MISC_SWITCH_OUT);
			int pre = !!(h->misc & PERF_RECORD_MISC_SWITCH_OUT_PREEMPT);
			on_switch(x, out, pre, s->time, (int)s->cpu);
		} else if (h->type == PERF_RECORD_LOST) {
			x->lost++;
		}
		tail += sz;
	}
	__atomic_store_n(&mp->data_tail, tail, __ATOMIC_RELEASE);
}

static int open_target(struct target *x)
{
	struct perf_event_attr a;
	memset(&a, 0, sizeof a);
	a.size = sizeof a;
	a.type = PERF_TYPE_SOFTWARE;
	a.config = PERF_COUNT_SW_DUMMY;
	a.sample_type = PERF_SAMPLE_TID | PERF_SAMPLE_TIME | PERF_SAMPLE_CPU;
	a.sample_id_all = 1;
	a.context_switch = 1;
	a.exclude_kernel = 1;
	a.exclude_hv = 1;
	a.use_clockid = 1;
	a.clockid = CLOCK_MONOTONIC;
	a.watermark = 1;
	a.wakeup_watermark = 1;	/* wake the manager on every record */
	x->fd = syscall(__NR_perf_event_open, &a, x->tid, -1, -1, PERF_FLAG_FD_CLOEXEC);
	if (x->fd < 0) { fprintf(stderr, "clockmgr: perf_event_open tid %d: %s\n", x->tid, strerror(errno)); return -1; }
	size_t len = (size_t)(1 + RB_PAGES) * 4096;
	x->mp = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, x->fd, 0);
	if (x->mp == MAP_FAILED) { fprintf(stderr, "clockmgr: mmap tid %d: %s\n", x->tid, strerror(errno)); return -1; }
	x->data = (char *)x->mp + 4096;
	x->dsize = (uint64_t)RB_PAGES * 4096;
	return 0;
}

static void uclamp_apply(struct target *x);

static void add_pid(pid_t pid, const char *why)
{
	int slot = -1;
	for (int i = 0; i < nt; i++) {
		if (tg[i].alive && tg[i].tid == pid)
			return;
		if (!tg[i].alive && slot < 0)
			slot = i;
	}
	if (pid == getpid())
		return;
	if (slot < 0) {
		if (nt >= MAXT)
			return;
		slot = nt;
	}
	struct target *x = &tg[slot];
	memset(x, 0, sizeof *x);
	x->tid = pid;
	snprintf(x->name, sizeof x->name, "%s", why);
	if (open_target(x) != 0)
		return;
	struct epoll_event ev = { .events = EPOLLIN, .data.u32 = (uint32_t)slot };
	if (ep >= 0 && epoll_ctl(ep, EPOLL_CTL_ADD, x->fd, &ev) != 0) {
		fprintf(stderr, "clockmgr: epoll add tid %d: %s\n", pid, strerror(errno));
		munmap(x->mp, (size_t)(1 + RB_PAGES) * 4096);
		close(x->fd);
		return;
	}
	x->alive = 1;
	if (slot == nt)
		nt++;
	uclamp_apply(x);
	fprintf(stderr, "clockmgr: watching tid %d (%s)%s\n", pid, why, x->uc_set ? ", uclamp.min set" : "");
}

static int uclamp_set_min(pid_t tid, uint32_t v)	/* v = 0xffffffff resets to the default */
{
	struct alta_sched_attr a = { .size = sizeof a };
	a.sched_flags = ALTA_SCHED_FLAG_KEEP_POLICY | ALTA_SCHED_FLAG_KEEP_PARAMS | ALTA_SCHED_FLAG_UTIL_CLAMP_MIN;
	a.sched_util_min = v;
	return (int)syscall(SYS_sched_setattr, tid, &a, 0);
}

static void uclamp_apply(struct target *x)
{
	struct alta_sched_attr a = { .size = sizeof a };
	if (uclamp_min < 0 || x->uc_set)
		return;
	if (syscall(SYS_sched_getattr, x->tid, &a, sizeof a, 0) != 0 || uclamp_set_min(x->tid, (uint32_t)uclamp_min) != 0) {
		if (!uc_fail++)
			fprintf(stderr, "clockmgr: uclamp.min on tid %d: %s (kernel without CONFIG_UCLAMP_TASK?)\n", x->tid,
				strerror(errno));
		return;
	}
	x->uc_orig = a.sched_util_min;
	x->uc_set = 1;
	uc_ok++;
}

static void uclamp_restore(struct target *x)
{
	if (!x->uc_set)
		return;
	/* a request of 0 is the CFS default: reset it instead of leaving an explicit 0 behind */
	if (uclamp_set_min(x->tid, x->uc_orig ? x->uc_orig : 0xffffffffu) != 0 && errno != ESRCH)
		fprintf(stderr, "clockmgr: restoring uclamp.min on tid %d: %s\n", x->tid, strerror(errno));
	x->uc_set = 0;
}

static void drop_target(struct target *x, uint64_t t)
{
	if (!x->alive)
		return;
	boost_off(x, t);
	if (ep >= 0)
		epoll_ctl(ep, EPOLL_CTL_DEL, x->fd, NULL);
	munmap(x->mp, (size_t)(1 + RB_PAGES) * 4096);
	close(x->fd);
	x->alive = 0;
	x->pred_pending = 0;
	x->uc_set = 0;		/* the thread is gone with its clamp */
	exited++;
	fprintf(stderr, "clockmgr: tid %d (%s) exited\n", x->tid, x->name);
}

static void add_pattern(const char *pat, int quiet)
{
	DIR *d = opendir("/proc");
	struct dirent *e;
	int found = 0;
	while (d && (e = readdir(d))) {
		if (!isdigit((unsigned char)e->d_name[0]))
			continue;
		char p[300], cmd[4096];
		snprintf(p, sizeof p, "/proc/%s/cmdline", e->d_name);
		int fd = open(p, O_RDONLY);
		if (fd < 0)
			continue;
		ssize_t n = read(fd, cmd, sizeof cmd - 1);
		close(fd);
		if (n <= 0)
			continue;
		for (ssize_t i = 0; i < n; i++)
			if (!cmd[i]) cmd[i] = ' ';
		cmd[n] = 0;
		if (strstr(cmd, pat) && !strstr(cmd, "clockmgr")) {
			add_pid(atoi(e->d_name), pat);
			found++;
		}
	}
	if (d)
		closedir(d);
	if (!found && !quiet)
		fprintf(stderr, "clockmgr: no process matches '%s'\n", pat);
}

static void report(FILE *o, double secs)
{
	static const char *mn[] = { "observe", "react", "predict" };
	fprintf(o, "clockmgr %s, %.1f s, lead %.1f ms, quiet %.1f ms, cap %.0f ms", mn[mode], secs, lead_ns / 1e6,
		quiet_ns / 1e6, cap_ns / 1e6);
	if (uclamp_min >= 0)
		fprintf(o, ", uclamp.min %d (set %ld, failed %ld)", uclamp_min, uc_ok, uc_fail);
	fprintf(o, "\n");
	fprintf(o, "%-32s %6s %8s %9s %9s %8s %6s %6s %7s %7s %9s\n", "target (main thread)", "tid", "episodes",
		"run_med", "wall_med", "period", "hits", "miss", "b_pred", "b_react", "boost_ms");
	for (int i = 0; i < nt; i++) {
		struct target *x = &tg[i];
		long n = x->nh < NHIST ? x->nh : NHIST;
		if (!x->alive && !x->episodes)
			continue;
		fprintf(o, "%-32.32s %6d %8ld %7uus %7uus %6.0fms %6ld %6ld %7ld %7ld %9.1f%s\n", x->name, x->tid,
			x->episodes, median_u32(x->run_us, n), median_u32(x->wall_us, n),
			x->predictable ? x->period / 1e6 : 0.0, x->hits, x->misses, x->boosts_pred, x->boosts_react,
			x->boosted_ns / 1e6, !x->alive ? " (exited)" : x->lost ? " (records lost)" : "");
	}
	for (int c = 0; c < NCL; c++)
		fprintf(o, "cluster %s: %ld clock writes, raised %.1f ms in all (%.2f%% of the time) to %ld kHz\n",
			c ? "A73" : "A53", cl[c].writes, cl[c].boosted_ns / 1e6, 100.0 * cl[c].boosted_ns / 1e9 / secs,
			cl[c].boost_khz);
}

static void usage(void)
{
	fprintf(stderr, "usage: clockmgr [--mode observe|react|predict] [-p PID]... [-n CMDLINE_PART]... [--duration S]\n"
			"       [--lead-us N] [--quiet-us N] [--cap-ms N] [--tol-us N] [--long-ms N] [--json FILE]\n"
			"       [--rescan-s S] [--status FILE] [--status-s S] [--uclamp-min 0-1024]\n");
	exit(2);
}

int main(int argc, char **argv)
{
	double duration = 0, rescan_s = 0, status_s = 10;
	const char *json = NULL, *status = NULL;
	static struct option lo[] = {
		{ "mode", 1, 0, 'm' }, { "duration", 1, 0, 'd' }, { "lead-us", 1, 0, 'l' }, { "quiet-us", 1, 0, 'q' },
		{ "cap-ms", 1, 0, 'c' }, { "tol-us", 1, 0, 't' }, { "long-ms", 1, 0, 'L' }, { "json", 1, 0, 'j' },
		{ "rescan-s", 1, 0, 'r' }, { "status", 1, 0, 's' }, { "status-s", 1, 0, 'S' },
		{ "uclamp-min", 1, 0, 'u' }, { 0 }
	};
	int o;
	char *pats[MAXT];
	int np = 0;
	pid_t pids[MAXT];
	int npid = 0;
	while ((o = getopt_long(argc, argv, "p:n:", lo, NULL)) != -1) {
		switch (o) {
		case 'm': mode = !strcmp(optarg, "observe") ? M_OBSERVE : !strcmp(optarg, "react") ? M_REACT :
				 !strcmp(optarg, "predict") ? M_PREDICT : -1;
			if (mode < 0) usage();
			break;
		case 'd': duration = atof(optarg); break;
		case 'l': lead_ns = strtoull(optarg, 0, 10) * 1000; break;
		case 'q': quiet_ns = strtoull(optarg, 0, 10) * 1000; break;
		case 'c': cap_ns = strtoull(optarg, 0, 10) * 1000000; break;
		case 't': tol_ns = strtoull(optarg, 0, 10) * 1000; break;
		case 'L': long_ns = strtoull(optarg, 0, 10) * 1000000; break;
		case 'j': json = optarg; break;
		case 'r': rescan_s = atof(optarg); break;
		case 's': status = optarg; break;
		case 'S': status_s = atof(optarg); break;
		case 'u': uclamp_min = atoi(optarg);
			if (uclamp_min < 0 || uclamp_min > 1024) usage();
			break;
		case 'p': if (npid < MAXT) pids[npid++] = atoi(optarg); break;
		case 'n': if (np < MAXT) pats[np++] = optarg; break;
		default: usage();
		}
	}
	if (!npid && !np)
		usage();

	for (int c = 0; c < NCL; c++) {
		char d[256];
		snprintf(d, sizeof d, "%s", cl[c].path);
		*strrchr(d, '/') = 0;
		char p[300];
		snprintf(p, sizeof p, "%s/scaling_max_freq", d);
		cl[c].boost_khz = read_long(p);
		cl[c].orig_khz = read_long(cl[c].path);
		if (cl[c].boost_khz <= 0 || cl[c].orig_khz <= 0) { fprintf(stderr, "clockmgr: can't read %s\n", d); return 1; }
		snprintf(p, sizeof p, "%s/cpuinfo_min_freq", d);
		long hwmin = read_long(p);
		if (cl[c].orig_khz >= cl[c].boost_khz && hwmin > 0 && hwmin < cl[c].orig_khz) {
			fprintf(stderr, "clockmgr: %s is at the maximum (%ld): taken as left over by a killed run, "
					"restoring %ld at exit\n", cl[c].path, cl[c].orig_khz, hwmin);
			cl[c].orig_khz = hwmin;
		}
		if (mode != M_OBSERVE) {
			cl[c].fd = open(cl[c].path, O_WRONLY | O_CLOEXEC);
			if (cl[c].fd < 0) {
				fprintf(stderr, "clockmgr: can't write %s (%s): run root step 318 or 320 first, or use "
						"--mode observe\n", cl[c].path, strerror(errno));
				return 1;
			}
			if (read_long(cl[c].path) != cl[c].orig_khz) {	/* put a leftover raise back now */
				cl_write(&cl[c], cl[c].orig_khz);
				cl[c].writes = 0;
			}
		}
	}
	ep = epoll_create1(EPOLL_CLOEXEC);
	for (int i = 0; i < npid; i++) {
		char why[32];
		snprintf(why, sizeof why, "pid %d", pids[i]);
		add_pid(pids[i], why);
	}
	for (int i = 0; i < np; i++)
		add_pattern(pats[i], 0);
	if (!nt && !(rescan_s > 0 && np)) { fprintf(stderr, "clockmgr: no targets\n"); return 1; }

	struct sigaction sa = { 0 };
	sa.sa_handler = on_sig;
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);
	sigaction(SIGHUP, &sa, NULL);

	int tfd = timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC | TFD_NONBLOCK);
	struct epoll_event ev = { .events = EPOLLIN };
	ev.data.u32 = 0xffffffffu;
	epoll_ctl(ep, EPOLL_CTL_ADD, tfd, &ev);
	uint64_t t0 = now_ns(), tend = duration > 0 ? t0 + (uint64_t)(duration * 1e9) : 0;
	uint64_t rescan_ns = (uint64_t)(rescan_s * 1e9), status_ns = (uint64_t)(status_s * 1e9);
	uint64_t next_rescan = rescan_ns ? t0 + rescan_ns : 0, next_status = status ? t0 + status_ns : 0;

	while (!stop) {
		/* timed actions: predicted raises, missed predictions, episode ends, caps */
		uint64_t t = now_ns(), next = tend ? tend : t + 1000000000ull;
		if (tend && t >= tend)
			break;
		if (next_rescan && t >= next_rescan) {	/* restarted targets; exited ones the kernel didn't report */
			for (int i = 0; i < nt; i++) {
				char pp[48];
				snprintf(pp, sizeof pp, "/proc/%d", tg[i].tid);
				if (tg[i].alive && access(pp, F_OK) != 0)
					drop_target(&tg[i], t);
			}
			for (int i = 0; i < np; i++)
				add_pattern(pats[i], 1);
			next_rescan = t + rescan_ns;
		}
		if (next_status && t >= next_status) {
			char tmp[4200];
			snprintf(tmp, sizeof tmp, "%s.tmp", status);
			FILE *f = fopen(tmp, "w");
			if (f) {
				report(f, (t - t0) / 1e9);
				fprintf(f, "targets exited so far: %ld\n", exited);
				fclose(f);
				rename(tmp, status);
			}
			next_status = t + status_ns;
		}
		if (next_rescan && next_rescan < next)
			next = next_rescan;
		if (next_status && next_status < next)
			next = next_status;
		for (int i = 0; i < nt; i++) {
			struct target *x = &tg[i];
			if (!x->alive)
				continue;
			if (x->in_ep && x->slept && !x->running && t >= x->end_at)
				episode_end(x, t);
			if (x->boost && t >= x->boost_cap_at)
				boost_off(x, t);
			if (x->pred_pending && !x->in_ep) {
				if (!x->boost && t >= x->pred_on_at && t < x->pred_off_at)
					boost_on(x, cluster_of(x->last_cpu), B_PRED, t);
				if (t >= x->pred_off_at) {	/* the predicted wake-up didn't come */
					x->pred_pending = 0;
					x->misses++;
					if (x->boost == B_PRED)
						boost_off(x, t);
				}
			}
			uint64_t c[4] = { x->in_ep && x->slept ? x->end_at : 0, x->boost ? x->boost_cap_at : 0,
					  x->pred_pending && !x->boost ? x->pred_on_at : 0,
					  x->pred_pending ? x->pred_off_at : 0 };
			for (int k = 0; k < 4; k++)
				if (c[k] > t && c[k] < next)
					next = c[k];
		}
		struct itimerspec its = { 0 };
		its.it_value.tv_sec = next / 1000000000ull;
		its.it_value.tv_nsec = next % 1000000000ull;
		timerfd_settime(tfd, TFD_TIMER_ABSTIME, &its, NULL);
		struct epoll_event evs[MAXT + 1];
		int n = epoll_wait(ep, evs, MAXT + 1, -1);
		if (n < 0 && errno == EINTR)
			continue;
		for (int k = 0; k < n; k++) {
			if (evs[k].data.u32 == 0xffffffffu) {
				uint64_t exp;
				if (read(tfd, &exp, sizeof exp) < 0) { /* nothing */ }
			} else {
				struct target *x = &tg[evs[k].data.u32];
				if (!x->alive)
					continue;
				drain(x);
				if (evs[k].events & (EPOLLHUP | EPOLLERR))	/* the thread exited */
					drop_target(x, now_ns());
			}
		}
	}
	uint64_t t = now_ns();
	for (int i = 0; i < nt; i++)
		if (tg[i].alive) {
			boost_off(&tg[i], t);
			uclamp_restore(&tg[i]);
		}
	for (int c = 0; c < NCL; c++)
		if (cl[c].fd >= 0) {
			cl[c].refs = 0;
			cl_write(&cl[c], cl[c].orig_khz);
		}
	double secs = (t - t0) / 1e9;
	report(stdout, secs);
	if (json) {
		FILE *f = fopen(json, "w");
		if (f) {
			static const char *mn[] = { "observe", "react", "predict" };
			fprintf(f, "{\"mode\": \"%s\", \"secs\": %.2f, \"uclamp_min\": %d, \"clusters\": [", mn[mode], secs,
				uclamp_min);
			for (int c = 0; c < NCL; c++)
				fprintf(f, "%s{\"writes\": %ld, \"raised_ms\": %.1f}", c ? ", " : "", cl[c].writes,
					cl[c].boosted_ns / 1e6);
			fprintf(f, "], \"targets\": [");
			for (int i = 0; i < nt; i++) {
				struct target *x = &tg[i];
				long nn = x->nh < NHIST ? x->nh : NHIST;
				fprintf(f, "%s{\"name\": \"%s\", \"tid\": %d, \"episodes\": %ld, \"run_med_us\": %u, "
					   "\"wall_med_us\": %u, \"period_ms\": %.1f, \"hits\": %ld, \"misses\": %ld, "
					   "\"boosts_pred\": %ld, \"boosts_react\": %ld, \"boosted_ms\": %.1f, \"lost\": %ld}",
					i ? ", " : "", x->name, x->tid, x->episodes, median_u32(x->run_us, nn),
					median_u32(x->wall_us, nn), x->predictable ? x->period / 1e6 : 0.0, x->hits, x->misses,
					x->boosts_pred, x->boosts_react, x->boosted_ns / 1e6, x->lost);
			}
			fprintf(f, "]}\n");
			fclose(f);
		}
	}
	return 0;
}
