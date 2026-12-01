// mali_prof: Mali-G52 hardware counters around a command (or for N seconds), for track B of the AXI SRAM
// consumers project: where does the GPU wait, and does it wait on memory the drivers write (job descriptors)?
//
// Reads the counters through the panfrost kernel driver's perfcnt ioctls (needs
// /sys/module/panfrost/parameters/unstable_ioctls = Y, root step 300) and names them with Mesa's own G52 counter
// tables (libpanfrost_perf from the mesa-panvk-fp16 build; this file is outside src/panfrost and only CALLS that code).
// The counters are GPU-wide: every program's GPU work is counted (desktop compositing too), so measure an idle
// baseline next to each run.
//
// Usage: mali_prof [-p PERIOD_MS] [-i INTERVAL_MS] [-t SECONDS] [-c OUT.csv] [-H CPUS | -S CPUS] [-l LABEL] [-a]
//                  [-- CMD ...]
//   -p  kernel sample period (default 50 ms; the hardware counters are 32-bit, so keep it well under ~5 s)
//   -i  write a CSV row every INTERVAL ms (default: one row for the whole run)
//   -t  seconds to count when no command is given (default 5); with a command: until it exits
//   -c  CSV file (appended; header written when the file is new): label, t_ms, span_ms, avg_mhz, every counter
//   -H  CPU DDR hog threads on these cores while counting (as in axi_sram_probe / vk_sram_bench: 32 MiB each,
//       write + read passes), e.g. -H 2,3,4
//   -S  CPU busy loops WITHOUT memory traffic on these cores (the control for -H: keeps the cores awake the same
//       way, so a -H vs -S difference is the DDR load, not the CPU-awake effect seen with glmark2)
//   -l  label for the CSV / RESULT lines
//   -a  print every counter (default: the summary only)
// Exit status: the command's, or 0; 3 = counters unavailable.
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "pan_perf.h"

#define NODE_DEFAULT "/dev/dri/by-path/platform-ffe40000.gpu-render"
#define DEVFREQ_STAT "/sys/class/devfreq/ffe40000.gpu/trans_stat"

static double now_ms(void)
{
   struct timespec t;
   clock_gettime(CLOCK_MONOTONIC, &t);
   return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

/* ---- devfreq: average GPU clock over a window, from trans_stat's time-in-state column ---- */
#define MAXF 16
struct fstat { int n; double hz[MAXF], ms[MAXF]; };

static int read_fstat(struct fstat *s)
{
   FILE *f = fopen(DEVFREQ_STAT, "r");
   char line[512];
   s->n = 0;
   if (!f)
      return -1;
   while (fgets(line, sizeof line, f) && s->n < MAXF) {
      char *p = line;
      while (*p == ' ' || *p == '*')
         p++;
      char *end;
      double hz = strtod(p, &end);
      if (end == p || *end != ':' || hz < 1e6)
         continue;
      /* the last number on the line is time(ms) */
      char *last = NULL, *q = end + 1;
      for (char *tok = strtok(q, " \t\n"); tok; tok = strtok(NULL, " \t\n"))
         last = tok;
      if (!last)
         continue;
      s->hz[s->n] = hz;
      s->ms[s->n] = strtod(last, NULL);
      s->n++;
   }
   fclose(f);
   return s->n ? 0 : -1;
}

/* time-weighted mean clock between two snapshots (MHz), or 0 when unknown */
static double avg_mhz(const struct fstat *a, const struct fstat *b)
{
   double t = 0, w = 0;
   if (a->n != b->n || !a->n)
      return 0;
   for (int i = 0; i < a->n; i++) {
      double d = b->ms[i] - a->ms[i];
      if (d < 0)
         return 0;
      t += d;
      w += d * b->hz[i];
   }
   return t > 0 ? w / t / 1e6 : 0;
}

/* ---- CPU DDR hogs (same load as axi_sram_probe --hog / vk_sram_bench --hog) ---- */
static volatile int hog_stop;
static void *hog(void *arg)
{
   cpu_set_t s;
   CPU_ZERO(&s);
   CPU_SET((int)(intptr_t)arg, &s);
   sched_setaffinity(0, sizeof s, &s);
   size_t L = 32UL << 20;
   uint64_t *b = aligned_alloc(1 << 21, L), sink = 0;
   if (!b)
      return NULL;
   madvise(b, L, MADV_HUGEPAGE);
   while (!hog_stop) {
      for (size_t i = 0; i < L / 8; i++)
         b[i] = i + sink;
      for (size_t i = 0; i < L / 8; i++)
         sink += b[i];
   }
   free(b);
   return (void *)(uintptr_t)sink;
}

static void *spin(void *arg)
{
   cpu_set_t s;
   CPU_ZERO(&s);
   CPU_SET((int)(intptr_t)arg, &s);
   sched_setaffinity(0, sizeof s, &s);
   uint64_t x = 1;
   while (!hog_stop)
      for (int i = 0; i < 100000; i++)
         x = x * 6364136223846793005ull + 1442695040888963407ull;
   return (void *)(uintptr_t)x;
}

/* ---- counters ---- */
static struct pan_perf *perf;
static int ncounters;
static double *vals; /* per counter, this window */
static double *tot;  /* per counter, whole run */

static int is_ratio(const struct mali_perf_counter *c)
{
   return c->units == MALI_PERF_COUNTER_UNITS_PERCENT ||
          c->units == MALI_PERF_COUNTER_UNITS_BYTES_PER_SECOND ||
          !strncmp(c->name, "MaliConfig", 10) || strstr(c->name, "Rate") || strstr(c->name, "Util") ||
          strstr(c->name, "PerCy") || strstr(c->name, "CyPer") || strstr(c->name, "PerPrim") ||
          strstr(c->name, "TaskSize") || strstr(c->name, "Size") || strstr(c->name, "CPI") ||
          strstr(c->name, "Overdraw") || !strcmp(c->name, "MaliGPUThreadCount") ||
          !strcmp(c->name, "MaliGPUMaxPixelStorage");
}

/* Counts are summed over the blocks (shader cores, L2 slices); ratios and constants averaged. */
static void read_window(void)
{
   pan_perf_dump(perf);
   int i = 0;
   for (const struct mali_perf_counter *c = perf->info->counters; c->name; c++, i++) {
      uint8_t n = mali_perf_block_count(c->block, &perf->constants);
      double s = 0;
      if (!n)
         n = 1;
      for (uint8_t b = 0; b < n; b++)
         s += c->get_value(&perf->session->mali_perf_backend, b, &perf->constants, &perf->dump_info);
      vals[i] = is_ratio(c) ? s / n : s;
   }
}

static int idx_of(const char *name)
{
   int i = 0;
   for (const struct mali_perf_counter *c = perf->info->counters; c->name; c++, i++)
      if (!strcmp(c->name, name))
         return i;
   return -1;
}

static double get(const double *v, const char *name)
{
   int i = idx_of(name);
   return i < 0 ? NAN : v[i];
}

static double pct(double a, double b)
{
   return b > 0 ? 100.0 * a / b : 0;
}

static FILE *csv;
static const char *label = "run";

static void csv_row(double t_ms, double span_ms, double mhz, const double *v)
{
   if (!csv)
      return;
   fprintf(csv, "%s,%.1f,%.1f,%.0f", label, t_ms, span_ms, mhz);
   for (int i = 0; i < ncounters; i++)
      fprintf(csv, ",%.6g", v[i]);
   fputc('\n', csv);
   fflush(csv);
}

static void summary(const double *v, double span_ms, double mhz)
{
   double gpu = get(v, "MaliGPUActiveCy");
   double hz = mhz > 0 ? mhz * 1e6 : 0;
   printf("window %.1f ms, mean GPU clock %.0f MHz (devfreq), GPU active %.0f cycles", span_ms, mhz, gpu);
   if (hz)
      printf(" = %.1f ms = %.1f%% of the window", gpu / hz * 1e3, pct(gpu / hz * 1e3, span_ms));
   printf("\n");

   static const char *q[] = { "Frag", "NonFrag", "Res" };
   static const char *qn[] = { "JS0 fragment", "JS1 vertex/compute/tiler", "JS2" };
   printf("job slots: %-26s %10s %6s %8s | wait as %% of slot active: %6s %6s %6s %6s %6s\n", "", "active cy",
          "jobs", "tasks", "READ", "ISSUE", "DEPEND", "FINISH", "FLUSH");
   for (int s = 0; s < 3; s++) {
      char n[64];
#define G(fmt) (snprintf(n, sizeof n, fmt, q[s]), get(v, n))
      double act = G("Mali%sQueueActiveCy");
      double jobs = G("Mali%sQueueJob"), tasks = G("Mali%sQueueTask");
      double rd = G("Mali%sQueueWaitRdCy"), is = G("Mali%sQueueWaitIssueCy"), dp = G("Mali%sQueueWaitDepCy");
      double fi = G("Mali%sQueueWaitFinishCy"), fl = G("Mali%sQueueWaitFlushCy");
#undef G
      if (!(act > 0) && !(jobs > 0))
         continue;
      printf("           %-26s %10.0f %6.0f %8.0f |                           %6.2f %6.2f %6.2f %6.2f %6.2f\n",
             qn[s], act, jobs, tasks, pct(rd, act), pct(is, act), pct(dp, act), pct(fi, act), pct(fl, act));
      if (jobs > 0)
         printf("           %-26s descriptor-read wait %.0f cycles/job%s\n", "", rd / jobs,
                hz ? "" : "");
   }

   double core = get(v, "MaliCoreActiveCy");
   printf("shader cores (summed): active %.0f cy, fragment %.0f, non-fragment %.0f, engine starved %.1f%% of active\n",
          core, get(v, "MaliFragActiveCy"), get(v, "MaliNonFragActiveCy"), pct(get(v, "MaliEngStarveCy"), core));
   printf("tiler: active %.0f cy, position-shading stall %.0f cy, wait %.0f cy\n", get(v, "MaliTilerActiveCy"),
          get(v, "MaliTilerPosShadStallCy"), get(v, "MaliTilerPosShadWaitCy"));

   double rd = get(v, "MaliExtBusRd"), rdbt = get(v, "MaliExtBusRdBt");
   double rdby = get(v, "MaliExtBusRdBy"), wrby = get(v, "MaliExtBusWrBy");
   printf("external bus: read %.1f MB (%.0f transactions), write %.1f MB", rdby / 1e6, rd, wrby / 1e6);
   if (span_ms > 0)
      printf(", %.2f / %.2f GB/s over the window", rdby / span_ms / 1e6, wrby / span_ms / 1e6);
   printf("\n  read stall %.2f%% / write stall %.2f%% of GPU active cycles\n",
          pct(get(v, "MaliExtBusRdStallCy"), gpu), pct(get(v, "MaliExtBusWrStallCy"), gpu));
   static const char *lat[] = { "MaliExtBusRdLat0", "MaliExtBusRdLat128", "MaliExtBusRdLat192",
                                "MaliExtBusRdLat256", "MaliExtBusRdLat320", "MaliExtBusRdLat384" };
   static const double mid[] = { 64, 160, 224, 288, 352, 448 }; /* bucket middles, last one a guess */
   double sum = 0, wsum = 0, b[6];
   for (int i = 0; i < 6; i++) {
      b[i] = get(v, lat[i]);
      sum += b[i];
      wsum += b[i] * mid[i];
   }
   printf("  read latency (beats, GPU cycles): 0-127 %.1f%%  128-191 %.1f%%  192-255 %.1f%%  256-319 %.1f%%  "
          "320-383 %.1f%%  384+ %.1f%%",
          pct(b[0], sum), pct(b[1], sum), pct(b[2], sum), pct(b[3], sum), pct(b[4], sum), pct(b[5], sum));
   if (sum > 0) {
      printf("  ~mean %.0f cy", wsum / sum);
      if (hz)
         printf(" = ~%.0f ns", wsum / sum / hz * 1e9);
   }
   printf("\n  outstanding reads at issue (ID pool use): Q1 %.1f%% Q2 %.1f%% Q3 %.1f%% Q4 %.1f%%\n",
          pct(get(v, "MaliExtBusRdOTQ1"), rd), pct(get(v, "MaliExtBusRdOTQ2"), rd),
          pct(get(v, "MaliExtBusRdOTQ3"), rd), pct(get(v, "MaliExtBusRdOTQ4"), rd));
   printf("L2: read lookups %.0f, external reads per read lookup %.1f%%, L1 read stall %.0f cy\n",
          get(v, "MaliL2CacheRdLookup"), pct(rd, get(v, "MaliL2CacheRdLookup")), get(v, "MaliL2CacheL1RdStallCy"));
   (void)rdbt;
}

static void result_line(const double *v, double span_ms, double mhz)
{
   double s0 = get(v, "MaliFragQueueActiveCy"), s1 = get(v, "MaliNonFragQueueActiveCy");
   double lat = 0, sum = 0;
   static const char *ln[] = { "MaliExtBusRdLat0", "MaliExtBusRdLat128", "MaliExtBusRdLat192",
                               "MaliExtBusRdLat256", "MaliExtBusRdLat320", "MaliExtBusRdLat384" };
   static const double mid[] = { 64, 160, 224, 288, 352, 448 };
   for (int i = 0; i < 6; i++) {
      double x = get(v, ln[i]);
      sum += x;
      lat += x * mid[i];
   }
   printf("RESULT mali_prof label=%s span_ms=%.0f mhz=%.0f gpu_active_cy=%.0f js0_jobs=%.0f js1_jobs=%.0f "
          "js0_wait_read_pct=%.2f js1_wait_read_pct=%.2f js0_wait_read_cy_per_job=%.0f js1_wait_read_cy_per_job=%.0f "
          "rd_mb=%.1f wr_mb=%.1f rd_stall_pct=%.2f rd_lat_cy=%.0f starve_pct=%.1f\n",
          label, span_ms, mhz, get(v, "MaliGPUActiveCy"), get(v, "MaliFragQueueJob"), get(v, "MaliNonFragQueueJob"),
          pct(get(v, "MaliFragQueueWaitRdCy"), s0), pct(get(v, "MaliNonFragQueueWaitRdCy"), s1),
          get(v, "MaliFragQueueJob") > 0 ? get(v, "MaliFragQueueWaitRdCy") / get(v, "MaliFragQueueJob") : 0,
          get(v, "MaliNonFragQueueJob") > 0 ? get(v, "MaliNonFragQueueWaitRdCy") / get(v, "MaliNonFragQueueJob") : 0,
          get(v, "MaliExtBusRdBy") / 1e6, get(v, "MaliExtBusWrBy") / 1e6,
          pct(get(v, "MaliExtBusRdStallCy"), get(v, "MaliGPUActiveCy")), sum > 0 ? lat / sum : 0,
          pct(get(v, "MaliEngStarveCy"), get(v, "MaliCoreActiveCy")));
}

static volatile pid_t child;
static void fwd(int sig)
{
   if (child > 0)
      kill(child, sig);
}

static void sleep_ms(double ms)
{
   struct timespec t = { (time_t)(ms / 1e3), (long)(fmod(ms, 1e3) * 1e6) };
   while (nanosleep(&t, &t) && errno == EINTR)
      ;
}

int main(int argc, char **argv)
{
   double period_ms = 50, interval_ms = 0, secs = 5;
   const char *csv_path = NULL, *hogs = NULL, *spins = NULL, *node = getenv("MALI_PROF_NODE");
   int all = 0, opt;
   if (!node)
      node = NODE_DEFAULT;
   while ((opt = getopt(argc, argv, "+p:i:t:c:H:S:l:ah")) != -1) {
      switch (opt) {
      case 'p': period_ms = atof(optarg); break;
      case 'i': interval_ms = atof(optarg); break;
      case 't': secs = atof(optarg); break;
      case 'c': csv_path = optarg; break;
      case 'H': hogs = optarg; break;
      case 'S': spins = optarg; break;
      case 'l': label = optarg; break;
      case 'a': all = 1; break;
      default:
         fprintf(stderr, "usage: mali_prof [-p PERIOD_MS] [-i INTERVAL_MS] [-t SECONDS] [-c OUT.csv] [-H CPUS | -S CPUS] "
                         "[-l LABEL] [-a] [-- CMD ...]\n");
         return 2;
      }
   }
   if (hogs && spins) {
      fprintf(stderr, "mali_prof: -H and -S together are not supported\n");
      return 2;
   }
   if (period_ms < 1 || period_ms > 2000) {
      fprintf(stderr, "mali_prof: -p must be 1..2000 ms\n");
      return 2;
   }

   int fd = open(node, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      fprintf(stderr, "mali_prof: open %s: %s\n", node, strerror(errno));
      return 3;
   }
   perf = pan_perf_create(fd);
   if (!perf) {
      fprintf(stderr, "mali_prof: pan_perf_create failed (not a supported Mali?)\n");
      return 3;
   }
   for (const struct mali_perf_counter *c = perf->info->counters; c->name; c++)
      ncounters++;
   vals = calloc(ncounters, sizeof *vals);
   tot = calloc(ncounters, sizeof *tot);

   if (pan_perf_enable(perf, (uint64_t)(period_ms * 1e6)) < 0) {
      fprintf(stderr, "mali_prof: counters not available (%s). Root step 300 turns them on until the next boot:\n"
                      "  /sys/module/panfrost/parameters/unstable_ioctls = Y (EBUSY = another program has them)\n",
              strerror(errno));
      pan_perf_destroy(perf);
      return 3;
   }
   fprintf(stderr, "mali_prof: %d counters, %u shader cores, %u L2 slice(s), bus %u bytes/beat, period %.0f ms\n",
           ncounters, perf->constants.shader_core_count, perf->constants.l2_cache_count,
           perf->constants.ext_bus_byte_size, period_ms);

   if (csv_path) {
      struct stat st;
      int fresh = stat(csv_path, &st) != 0 || st.st_size == 0;
      csv = fopen(csv_path, "a");
      if (!csv) {
         fprintf(stderr, "mali_prof: %s: %s\n", csv_path, strerror(errno));
         return 2;
      }
      if (fresh) {
         fprintf(csv, "label,t_ms,span_ms,avg_mhz");
         for (const struct mali_perf_counter *c = perf->info->counters; c->name; c++)
            fprintf(csv, ",%s", c->name);
         fputc('\n', csv);
      }
   }

   pthread_t th[8];
   int nh = 0;
   hog_stop = 0;
   if (hogs || spins) {
      char list[64];
      snprintf(list, sizeof list, "%s", hogs ? hogs : spins);
      for (char *t = strtok(list, ","); t && nh < 8; t = strtok(NULL, ","))
         pthread_create(&th[nh++], NULL, hogs ? hog : spin, (void *)(intptr_t)atoi(t));
      fprintf(stderr, "mali_prof: %d CPU %s threads on %s\n", nh, hogs ? "DDR hog" : "busy-loop (no memory)",
              hogs ? hogs : spins);
      sleep_ms(300); /* let them reach full speed */
   }

   /* Start: let one kernel sample land, then throw away everything counted so far. */
   sleep_ms(period_ms * 1.5);
   pan_perf_dump(perf);
   struct fstat f0, fa, fb;
   int have_f = read_fstat(&f0) == 0;
   fa = f0;
   double t0 = now_ms(), tlast = t0;

   int status = 0;
   if (optind < argc) {
      signal(SIGINT, fwd);
      signal(SIGTERM, fwd);
      child = fork();
      if (child == 0) {
         execvp(argv[optind], argv + optind);
         fprintf(stderr, "mali_prof: exec %s: %s\n", argv[optind], strerror(errno));
         _exit(127);
      }
   }

   for (;;) {
      double step = interval_ms > 0 ? interval_ms : 50;
      sleep_ms(step);
      int done;
      if (child > 0) {
         pid_t r = waitpid(child, &status, WNOHANG);
         done = r == child;
      } else {
         done = now_ms() - t0 >= secs * 1e3;
      }
      if (done)
         sleep_ms(period_ms * 1.5); /* the last kernel sample */
      if (interval_ms > 0 || done) {
         read_window();
         double t = now_ms();
         fb = fa;
         int ok = have_f && read_fstat(&fb) == 0;
         double mhz = ok ? avg_mhz(&fa, &fb) : 0;
         if (interval_ms > 0)
            csv_row(t - t0, t - tlast, mhz, vals);
         for (int i = 0; i < ncounters; i++)
            tot[i] += vals[i]; /* ratios get summed too here: only the counts in tot are used */
         fa = fb;
         tlast = t;
      }
      if (done)
         break;
   }
   double span = now_ms() - t0;
   hog_stop = 1;
   for (int i = 0; i < nh; i++)
      pthread_join(th[i], NULL);

   struct fstat fe;
   double mhz = (have_f && read_fstat(&fe) == 0) ? avg_mhz(&f0, &fe) : 0;
   /* recompute the ratio counters for the whole run from one final read is not possible: print counts only */
   if (interval_ms <= 0)
      csv_row(span, span, mhz, tot);

   printf("== mali_prof %s ==\n", label);
   summary(tot, span, mhz);
   if (all) {
      int i = 0;
      for (const struct mali_perf_counter *c = perf->info->counters; c->name; c++, i++)
         if (!is_ratio(c) && tot[i] != 0)
            printf("  %-34s %16.0f  %s\n", c->name, tot[i], c->desc ? c->desc : "");
   }
   result_line(tot, span, mhz);

   pan_perf_disable(perf);
   pan_perf_destroy(perf);
   if (csv)
      fclose(csv);
   if (optind < argc) {
      if (WIFEXITED(status))
         return WEXITSTATUS(status);
      return 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
   }
   return 0;
}
