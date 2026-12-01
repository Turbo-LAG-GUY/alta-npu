/*
 * memwatchd - Alta swap-thrash predictor (user level, no root). README: ~/alta-npu/memwatch/README.md
 *
 * Every second it reads /proc/meminfo, /proc/vmstat and /proc/stat, times a tiny spawn probe (/bin/true, every 5 s:
 * how long starting a program takes is what a stall feels like), computes 13 features over 5 s / 30 s windows and a
 * risk (logistic model from model.txt) that a swap thrash starts within the next minute. It locks itself in RAM
 * (mlockall) so it keeps running and measuring during the stalls it warns about.
 *
 * Writes:  <state>/state.json + <state>/level (each second, atomic rename)  - read by memwatch.py status/preflight
 *          <data>/memwatch-<date>-<time>-<boot>.csv (raw samples, one row a second; the trainer's input)
 * Runs:    <hook> NEW OLD RISK STATE.json  on every level change (ok < watch < danger < thrashing), and
 *          <hook> start/stop at start and exit (the hook pauses / resumes background jobs and notifies).
 *
 * Usage:   memwatchd --data DIR --state DIR [--model FILE] [--hook FILE] [--interval-ms 1000] [--proc /proc]
 *                    [--ticks N] [--keep-mb 2048]
 *          memwatchd --replay RAW.csv [--model FILE]     features, thrash flag and risk per row (CSV) to stdout;
 *                    the trainer uses this, so live and offline features come from the same code.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <math.h>
#include <signal.h>
#include <spawn.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

/* ---------- raw sample ---------- */
typedef struct {
	double up, wall, late_ms, probe_ms, probe_age_ms;
	double memtotal, memavail, memfree, cached, anon, shmem, unevict, mlocked, swaptotal, swapfree, zswap, cmafree;
	double pswpin, pswpout, pgmajfault, wsr_anon, wsr_file, allocstall, pgscan_direct, pgsteal_direct;
	double compact_stall, zswpin, zswpout, zswpwb;
	double procs_running, procs_blocked, cpu_total, cpu_iowait;
} sample_t;

#define COL(x) { #x, offsetof(sample_t, x) }
static const struct { const char *name; size_t off; } cols[] = {
	COL(up), COL(wall), COL(late_ms), COL(probe_ms), COL(probe_age_ms),
	COL(memtotal), COL(memavail), COL(memfree), COL(cached), COL(anon), COL(shmem), COL(unevict), COL(mlocked),
	COL(swaptotal), COL(swapfree), COL(zswap), COL(cmafree),
	COL(pswpin), COL(pswpout), COL(pgmajfault), COL(wsr_anon), COL(wsr_file), COL(allocstall), COL(pgscan_direct),
	COL(pgsteal_direct), COL(compact_stall), COL(zswpin), COL(zswpout), COL(zswpwb),
	COL(procs_running), COL(procs_blocked), COL(cpu_total), COL(cpu_iowait),
};
#define NCOLS ((int)(sizeof cols / sizeof cols[0]))
#define V(s, off) (*(const double *)((const char *)(s) + (off)))
#define F_(s, i) (*(double *)((char *)(s) + cols[i].off))

/* ---------- features ---------- */
enum { F_AVAIL_NC, F_DROP30, F_UNEV, F_UNEV_RISE30, F_LSWAPIN5, F_LSWAPIN30, F_LSWAPOUT30, F_LREFAULT5,
       F_LMAJFLT5, F_LALLOC30, F_BLOCKED5, F_IOWAIT5, F_LPROBE30, NF };
static const char *fname[NF] = { "avail_nc", "drop30", "unev", "unev_rise30", "lswapin5", "lswapin30",
	"lswapout30", "lrefault5", "lmajflt5", "lalloc30", "blocked5", "iowait5", "lprobe30" };

#define RING 128
static sample_t ring[RING];
static int rn, rh;
static void push(const sample_t *s) { ring[rh] = *s; rh = (rh + 1) % RING; if (rn < RING) rn++; }
static const sample_t *get(int k) { return &ring[(rh - 1 - k + 2 * RING) % RING]; }   /* k = 0: newest */
static const sample_t *ago(double w)
{
	const sample_t *now = get(0);
	for (int k = 1; k < rn; k++)
		if (get(k)->up <= now->up - w) return get(k);
	return get(rn - 1);
}
static double rate(size_t off, double w)
{
	const sample_t *a = ago(w), *b = get(0);
	double dt = b->up - a->up, d = V(b, off) - V(a, off);
	return (dt < 0.5 || d <= 0) ? 0 : d / dt;
}
#define OFF(x) offsetof(sample_t, x)

static double sw_in5, mf5;   /* kept for the state file */
static double probe_max(double w)
{
	const sample_t *now = get(0);
	double m = 0;
	for (int k = 0; k < rn && get(k)->up >= now->up - w; k++) {
		const sample_t *s = get(k);
		if (s->probe_ms > m) m = s->probe_ms;
		if (s->probe_age_ms > m) m = s->probe_age_ms;
	}
	return m;
}
/* fills f[], returns 1 when the board is thrashing right now (also the trainer's label source) */
static int features(double *f)
{
	const sample_t *s = get(0), *a30 = ago(30), *a5 = ago(5);
	double mt = s->memtotal > 0 ? s->memtotal : 1;
	f[F_AVAIL_NC] = (s->memavail - s->cmafree) / mt;
	f[F_DROP30] = ((a30->memavail - a30->cmafree) - (s->memavail - s->cmafree)) / mt;
	f[F_UNEV] = s->unevict / mt;
	f[F_UNEV_RISE30] = (s->unevict - a30->unevict) / mt;
	sw_in5 = rate(OFF(pswpin), 5);
	f[F_LSWAPIN5] = log1p(sw_in5);
	f[F_LSWAPIN30] = log1p(rate(OFF(pswpin), 30));
	f[F_LSWAPOUT30] = log1p(rate(OFF(pswpout), 30));
	f[F_LREFAULT5] = log1p(rate(OFF(wsr_anon), 5) + rate(OFF(wsr_file), 5));
	mf5 = rate(OFF(pgmajfault), 5);
	f[F_LMAJFLT5] = log1p(mf5);
	f[F_LALLOC30] = log1p(rate(OFF(allocstall), 30));
	double b = 0; int n = 0;
	for (int k = 0; k < rn && get(k)->up >= s->up - 5; k++) { b += get(k)->procs_blocked; n++; }
	f[F_BLOCKED5] = n ? b / n : 0;
	double dt = s->cpu_total - a5->cpu_total;
	f[F_IOWAIT5] = dt > 0 ? (s->cpu_iowait - a5->cpu_iowait) / dt : 0;
	double pm = probe_max(30);
	f[F_LPROBE30] = log1p(pm);
	return (f[F_BLOCKED5] >= 4 && (sw_in5 >= 512 || mf5 >= 512)) || pm >= 2000;
}

/* ---------- model ---------- */
static struct { char name[128]; double bias, w[NF], watch, danger; } M;
static void model_defaults(void)
{
	memset(&M, 0, sizeof M);
	snprintf(M.name, sizeof M.name, "none");
	M.bias = -20; M.watch = 0.3; M.danger = 0.7;
}
static int load_model(const char *path)
{
	FILE *fp = path ? fopen(path, "r") : NULL;
	if (!fp) return -1;
	model_defaults();
	char line[512], key[64], nm[64];
	double v;
	while (fgets(line, sizeof line, fp)) {
		if (line[0] == '#') continue;
		if (sscanf(line, "name %127[^\n]", M.name) == 1) continue;
		if (sscanf(line, "w %63s %lf", nm, &v) == 2) {
			for (int i = 0; i < NF; i++) if (!strcmp(nm, fname[i])) M.w[i] = v;
			continue;
		}
		if (sscanf(line, "%63s %lf", key, &v) == 2) {
			if (!strcmp(key, "bias")) M.bias = v;
			else if (!strcmp(key, "watch")) M.watch = v;
			else if (!strcmp(key, "danger")) M.danger = v;
		}
	}
	fclose(fp);
	return 0;
}
static double risk(const double *f)
{
	double z = M.bias;
	for (int i = 0; i < NF; i++) z += M.w[i] * f[i];
	return 1.0 / (1.0 + exp(-z));
}

/* ---------- replay ---------- */
static int replay(const char *path)
{
	FILE *fp = fopen(path, "r");
	if (!fp) { perror(path); return 1; }
	static char line[8192];
	int map[256], nmap = 0, have_header = 0;
	printf("up");
	for (int i = 0; i < NF; i++) printf(",%s", fname[i]);
	printf(",thrash_now,risk\n");
	while (fgets(line, sizeof line, fp)) {
		if (line[0] == '#' || line[0] == '\n') continue;
		char *save, *tok;
		if (!have_header) {
			for (tok = strtok_r(line, ",\n", &save); tok && nmap < 256; tok = strtok_r(NULL, ",\n", &save)) {
				map[nmap] = -1;
				for (int c = 0; c < NCOLS; c++) if (!strcmp(tok, cols[c].name)) map[nmap] = c;
				nmap++;
			}
			have_header = 1;
			continue;
		}
		sample_t s; memset(&s, 0, sizeof s);
		int i = 0;
		for (tok = strtok_r(line, ",\n", &save); tok && i < nmap; tok = strtok_r(NULL, ",\n", &save), i++)
			if (map[i] >= 0) F_(&s, map[i]) = strtod(tok, NULL);
		push(&s);
		double f[NF];
		int th = features(f);
		printf("%.3f", s.up);
		for (int k = 0; k < NF; k++) printf(",%.6g", f[k]);
		printf(",%d,%.6f\n", th, risk(f));
	}
	fclose(fp);
	return 0;
}

/* ---------- live sampling ---------- */
static const char *proc = "/proc";
static int fd_mem = -1, fd_vm = -1, fd_stat = -1;
static char buf[32768];

static int rd(int *fd, const char *name)
{
	if (*fd < 0) {
		char p[512];
		snprintf(p, sizeof p, "%s/%s", proc, name);
		*fd = open(p, O_RDONLY | O_CLOEXEC);
		if (*fd < 0) return -1;
	}
	ssize_t n = pread(*fd, buf, sizeof buf - 1, 0);
	if (n < 0) { close(*fd); *fd = -1; return -1; }
	buf[n] = 0;
	return 0;
}
static double now_s(clockid_t c) { struct timespec t; clock_gettime(c, &t); return t.tv_sec + t.tv_nsec / 1e9; }

static void sample(sample_t *s)
{
	char *l, *save;
	if (rd(&fd_mem, "meminfo") == 0)
		for (l = strtok_r(buf, "\n", &save); l; l = strtok_r(NULL, "\n", &save)) {
			char k[64]; double v;
			if (sscanf(l, "%63[^:]: %lf", k, &v) != 2) continue;
			if (!strcmp(k, "MemTotal")) s->memtotal = v; else if (!strcmp(k, "MemAvailable")) s->memavail = v;
			else if (!strcmp(k, "MemFree")) s->memfree = v; else if (!strcmp(k, "Cached")) s->cached = v;
			else if (!strcmp(k, "AnonPages")) s->anon = v; else if (!strcmp(k, "Shmem")) s->shmem = v;
			else if (!strcmp(k, "Unevictable")) s->unevict = v; else if (!strcmp(k, "Mlocked")) s->mlocked = v;
			else if (!strcmp(k, "SwapTotal")) s->swaptotal = v; else if (!strcmp(k, "SwapFree")) s->swapfree = v;
			else if (!strcmp(k, "Zswap")) s->zswap = v; else if (!strcmp(k, "CmaFree")) s->cmafree = v;
		}
	if (rd(&fd_vm, "vmstat") == 0)
		for (l = strtok_r(buf, "\n", &save); l; l = strtok_r(NULL, "\n", &save)) {
			char k[64]; double v;
			if (sscanf(l, "%63s %lf", k, &v) != 2) continue;
			if (!strncmp(k, "allocstall_", 11)) s->allocstall += v;
			else if (!strcmp(k, "pswpin")) s->pswpin = v; else if (!strcmp(k, "pswpout")) s->pswpout = v;
			else if (!strcmp(k, "pgmajfault")) s->pgmajfault = v;
			else if (!strcmp(k, "workingset_refault_anon")) s->wsr_anon = v;
			else if (!strcmp(k, "workingset_refault_file")) s->wsr_file = v;
			else if (!strcmp(k, "pgscan_direct")) s->pgscan_direct = v;
			else if (!strcmp(k, "pgsteal_direct")) s->pgsteal_direct = v;
			else if (!strcmp(k, "compact_stall")) s->compact_stall = v;
			else if (!strcmp(k, "zswpin")) s->zswpin = v; else if (!strcmp(k, "zswpout")) s->zswpout = v;
			else if (!strcmp(k, "zswpwb")) s->zswpwb = v;
		}
	if (rd(&fd_stat, "stat") == 0)
		for (l = strtok_r(buf, "\n", &save); l; l = strtok_r(NULL, "\n", &save)) {
			double c[10] = { 0 };
			if (!strncmp(l, "cpu ", 4)) {
				sscanf(l + 4, "%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf", &c[0], &c[1], &c[2], &c[3], &c[4],
				       &c[5], &c[6], &c[7], &c[8], &c[9]);
				s->cpu_total = c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7];
				s->cpu_iowait = c[4];
			} else if (!strncmp(l, "procs_running ", 14)) s->procs_running = atof(l + 14);
			else if (!strncmp(l, "procs_blocked ", 14)) s->procs_blocked = atof(l + 14);
		}
}

static volatile sig_atomic_t stop_req, reload_req;
static void on_sig(int sig) { if (sig == SIGHUP) reload_req = 1; else stop_req = 1; }
/* the probe's exit is timestamped in the SIGCHLD handler, so its latency isn't rounded up to the next tick */
static volatile pid_t probe_pid;
static volatile sig_atomic_t probe_reaped;
static volatile double probe_done_t;
static double now_bt(void) { struct timespec t; clock_gettime(CLOCK_BOOTTIME, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static void on_chld(int sig)
{
	(void)sig;
	int e = errno;
	if (probe_pid > 0 && !probe_reaped && waitpid(probe_pid, NULL, WNOHANG) == probe_pid) {
		probe_done_t = now_bt(); probe_reaped = 1;
	}
	errno = e;
}

static const char *lvl_name[] = { "ok", "watch", "danger", "thrashing" };
static const char *hook, *statedir;
static pid_t hook_pid;
static int hook_pending = -1, hook_pending_old;
static double hook_pending_p;
static char state_json[1024];

static pid_t spawn(const char *path, char *const argv[])
{
	pid_t pid;
	posix_spawn_file_actions_t fa;
	posix_spawn_file_actions_init(&fa);
	posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
	int rc = posix_spawn(&pid, path, &fa, NULL, argv, environ);
	posix_spawn_file_actions_destroy(&fa);
	return rc ? -1 : pid;
}
static void run_hook(int newl, int oldl, double p, int wait)
{
	if (!hook || access(hook, X_OK)) return;
	if (hook_pid > 0 && !wait) { hook_pending = newl; hook_pending_old = oldl; hook_pending_p = p; return; }
	char rs[32], sp[600];
	snprintf(rs, sizeof rs, "%.3f", p);
	snprintf(sp, sizeof sp, "%s/state.json", statedir);
	char *argv[] = { (char *)hook, (char *)(newl >= 0 ? lvl_name[newl] : (newl == -1 ? "start" : "stop")),
			 (char *)(oldl >= 0 ? lvl_name[oldl] : "-"), rs, sp, NULL };
	pid_t pid = spawn(hook, argv);
	if (pid < 0) return;
	if (wait) {
		for (int i = 0; i < 100 && waitpid(pid, NULL, WNOHANG) == 0; i++) usleep(100000);
	} else hook_pid = pid;
}
static void write_state(const sample_t *s, const double *f, double p, int level, int th, double since)
{
	char tmp[600], dst[600];
	int n = snprintf(state_json, sizeof state_json,
		"{\"up\":%.1f,\"wall\":%.0f,\"level\":\"%s\",\"risk\":%.4f,\"thrash_now\":%s,\"level_since_up\":%.1f,"
		"\"memtotal_mb\":%.0f,\"memavail_mb\":%.0f,\"avail_nocma_mb\":%.0f,\"cmafree_mb\":%.0f,\"unevictable_mb\":%.0f,"
		"\"swapfree_mb\":%.0f,\"swapin_pages_s\":%.0f,\"majflt_s\":%.0f,\"blocked\":%.1f,\"probe_ms\":%.0f,"
		"\"late_ms\":%.0f,\"model\":\"%s\",\"watch\":%.2f,\"danger\":%.2f}\n",
		s->up, s->wall, lvl_name[level], p, th ? "true" : "false", since, s->memtotal / 1024, s->memavail / 1024,
		(s->memavail - s->cmafree) / 1024, s->cmafree / 1024, s->unevict / 1024, s->swapfree / 1024, sw_in5, mf5,
		f[F_BLOCKED5], expm1(f[F_LPROBE30]), s->late_ms, M.name, M.watch, M.danger);
	snprintf(tmp, sizeof tmp, "%s/.state.json.tmp", statedir);
	snprintf(dst, sizeof dst, "%s/state.json", statedir);
	int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (fd >= 0) { if (write(fd, state_json, n) == n) rename(tmp, dst); close(fd); }
	snprintf(tmp, sizeof tmp, "%s/.level.tmp", statedir);
	snprintf(dst, sizeof dst, "%s/level", statedir);
	fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (fd >= 0) {
		char l[16]; int m = snprintf(l, sizeof l, "%s\n", lvl_name[level]);
		if (write(fd, l, m) == m) rename(tmp, dst);
		close(fd);
	}
}

static void mkdir_p(const char *dir)
{
	char p[1024];
	snprintf(p, sizeof p, "%s", dir);
	for (char *q = p + 1; *q; q++)
		if (*q == '/') { *q = 0; mkdir(p, 0755); *q = '/'; }
	mkdir(p, 0755);
}
static int cmpstr(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static void prune(const char *dir, double keep_mb)
{
	DIR *d = opendir(dir);
	if (!d) return;
	char *names[4096]; int n = 0; double total = 0;
	struct dirent *e;
	while ((e = readdir(d)) && n < 4096)
		if (!strncmp(e->d_name, "memwatch-", 9) && strstr(e->d_name, ".csv")) names[n++] = strdup(e->d_name);
	closedir(d);
	qsort(names, n, sizeof *names, cmpstr);
	double sz[4096];
	for (int i = 0; i < n; i++) {
		char p[1024]; struct stat st;
		snprintf(p, sizeof p, "%s/%s", dir, names[i]);
		sz[i] = stat(p, &st) ? 0 : st.st_size;
		total += sz[i];
	}
	for (int i = 0; i < n && total > keep_mb * 1048576; i++) {
		char p[1024];
		snprintf(p, sizeof p, "%s/%s", dir, names[i]);
		if (!unlink(p)) { total -= sz[i]; fprintf(stderr, "memwatchd: pruned %s\n", names[i]); }
	}
	for (int i = 0; i < n; i++) free(names[i]);
}

int main(int argc, char **argv)
{
	const char *datadir = NULL, *model = NULL, *replay_file = NULL;
	double interval = 1.0, keep_mb = 2048;
	long ticks = 0;
	static struct option o[] = { { "data", 1, 0, 'd' }, { "state", 1, 0, 's' }, { "model", 1, 0, 'm' },
		{ "hook", 1, 0, 'k' }, { "interval-ms", 1, 0, 'i' }, { "proc", 1, 0, 'p' }, { "ticks", 1, 0, 't' },
		{ "replay", 1, 0, 'r' }, { "keep-mb", 1, 0, 'K' }, { 0, 0, 0, 0 } };
	int c;
	while ((c = getopt_long(argc, argv, "", o, NULL)) != -1) switch (c) {
		case 'd': datadir = optarg; break;  case 's': statedir = optarg; break;
		case 'm': model = optarg; break;    case 'k': hook = optarg; break;
		case 'i': interval = atof(optarg) / 1000.0; break;   case 'p': proc = optarg; break;
		case 't': ticks = atol(optarg); break;   case 'r': replay_file = optarg; break;
		case 'K': keep_mb = atof(optarg); break;
		default: fprintf(stderr, "see the header of memwatchd.c for usage\n"); return 2;
	}
	model_defaults();
	if (model && load_model(model)) fprintf(stderr, "memwatchd: no model %s, risk stays 0\n", model);
	if (replay_file) return replay(replay_file);
	if (!statedir || !datadir) { fprintf(stderr, "memwatchd: --data and --state are required\n"); return 2; }
	mkdir_p(statedir); mkdir_p(datadir);
	prune(datadir, keep_mb);

	char boot[16] = "unknown", path[1024], pth[600];
	snprintf(pth, sizeof pth, "%s/sys/kernel/random/boot_id", proc);
	FILE *bf = fopen(pth, "r");
	if (bf) { if (fscanf(bf, "%8s", boot) != 1) strcpy(boot, "unknown"); fclose(bf); }
	time_t wt = time(NULL); struct tm tmv; localtime_r(&wt, &tmv);
	char stamp[32]; strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &tmv);
	snprintf(path, sizeof path, "%s/memwatch-%s-%s.csv", datadir, stamp, boot);
	FILE *out = fopen(path, "w");
	if (!out) { perror(path); return 1; }
	fprintf(out, "# memwatch raw v1 boot=%s interval_ms=%.0f model=%s\n", boot, interval * 1000, M.name);
	for (int i = 0; i < NCOLS; i++) fprintf(out, "%s%s", i ? "," : "", cols[i].name);
	fprintf(out, "\n");

	struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = on_sig;
	sigaction(SIGTERM, &sa, NULL); sigaction(SIGINT, &sa, NULL); sigaction(SIGHUP, &sa, NULL);
	struct sigaction sc; memset(&sc, 0, sizeof sc); sc.sa_handler = on_chld; sc.sa_flags = SA_RESTART | SA_NOCLDSTOP;
	sigaction(SIGCHLD, &sc, NULL);
	sigset_t chld; sigemptyset(&chld); sigaddset(&chld, SIGCHLD);
	if (mlockall(MCL_CURRENT | MCL_FUTURE)) fprintf(stderr, "memwatchd: mlockall failed (%s), running unlocked\n", strerror(errno));
	fprintf(stderr, "memwatchd: data %s, state %s, model %s\n", path, statedir, M.name);
	run_hook(-1, -1, 0, 1);

	struct stat mst; time_t model_mtime = (model && !stat(model, &mst)) ? mst.st_mtime : 0;
	double probe_t0 = 0, last_probe = -1e9;
	int level = 0, write_err = 0; double down_since = 0, level_since = now_s(CLOCK_BOOTTIME);
	struct timespec next; clock_gettime(CLOCK_MONOTONIC, &next);
	for (long tick = 0; !stop_req && (!ticks || tick < ticks); tick++) {
		long ns = next.tv_nsec + (long)(interval * 1e9);
		next.tv_sec += ns / 1000000000L; next.tv_nsec = ns % 1000000000L;
		while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL) == EINTR && !stop_req) ;
		if (stop_req) break;
		double mono = now_s(CLOCK_MONOTONIC), target = next.tv_sec + next.tv_nsec / 1e9;
		sample_t s; memset(&s, 0, sizeof s);
		s.late_ms = (mono - target) * 1000;
		if (s.late_ms > interval * 1000) clock_gettime(CLOCK_MONOTONIC, &next);   /* fell behind: skip, don't burst */
		s.up = now_s(CLOCK_BOOTTIME); s.wall = time(NULL); s.probe_ms = -1;
		if (probe_pid > 0) {
			sigprocmask(SIG_BLOCK, &chld, NULL);
			if (!probe_reaped && waitpid(probe_pid, NULL, WNOHANG) == probe_pid) { probe_done_t = s.up; probe_reaped = 1; }
			if (probe_reaped) { s.probe_ms = (probe_done_t - probe_t0) * 1000; probe_pid = 0; }
			else s.probe_age_ms = (s.up - probe_t0) * 1000;
			sigprocmask(SIG_UNBLOCK, &chld, NULL);
		}
		if (probe_pid <= 0 && s.up - last_probe >= 5) {
			char *pa[] = { "true", NULL };
			sigprocmask(SIG_BLOCK, &chld, NULL);
			probe_reaped = 0; probe_t0 = now_s(CLOCK_BOOTTIME); probe_pid = spawn("/bin/true", pa); last_probe = probe_t0;
			sigprocmask(SIG_UNBLOCK, &chld, NULL);
		}
		sample(&s);
		push(&s);
		double f[NF];
		int th = features(f);
		double p = risk(f);
		int want = th ? 3 : p >= M.danger ? 2 : p >= M.watch ? 1 : 0, old = level;
		if (want > level) { level = want; down_since = 0; }
		else if (want < level) {
			if (!down_since) down_since = s.up;
			if (s.up - down_since >= 15) { level = want; down_since = 0; }
		} else down_since = 0;
		if (level != old) level_since = s.up;
		write_state(&s, f, p, level, th, level_since);
		if (hook_pid > 0 && waitpid(hook_pid, NULL, WNOHANG) == hook_pid) {
			hook_pid = 0;
			if (hook_pending >= 0) { int l = hook_pending; hook_pending = -1; run_hook(l, hook_pending_old, hook_pending_p, 0); }
		}
		if (level != old) run_hook(level, old, p, 0);
		for (int i = 0; i < NCOLS; i++) fprintf(out, "%s%.10g", i ? "," : "", F_(&s, i));
		if (fprintf(out, "\n") < 0 && !write_err++) fprintf(stderr, "memwatchd: writing %s failed\n", path);
		if (tick % 10 == 9) fflush(out);
		if (tick % 10 == 9 || reload_req) {
			if (model && !stat(model, &mst) && (mst.st_mtime != model_mtime || reload_req)) {
				model_mtime = mst.st_mtime;
				if (!load_model(model)) fprintf(stderr, "memwatchd: loaded model %s\n", M.name);
			}
			reload_req = 0;
		}
	}
	/* clean exit (usually a logout or shutdown, when closing programs swap hard): the trainer ignores the
	   2 minutes before this marker */
	fprintf(out, "# stop up=%.1f\n", now_s(CLOCK_BOOTTIME));
	fflush(out); fclose(out);
	run_hook(-2, level, 0, 1);
	return 0;
}
