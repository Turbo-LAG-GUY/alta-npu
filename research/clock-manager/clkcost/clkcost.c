// clkcost: time one forced CPU clock change per start/target pair (2026-12-26).
// With schedutil (no fast switch on cpufreq-dt), raising scaling_min_freq above the current clock applies the new
// clock synchronously in the writing thread (cpufreq_set_policy -> sugov_limits -> __cpufreq_driver_target ->
// clk_set_rate + regulator), so the write's duration is the change's CPU cost.
// Needs the minimum-clock files writable (root step 318 / 320). Pins itself to a CPU outside the cluster it changes.
// Build: gcc -O2 -Wall -o clkcost clkcost.c     Run: ./clkcost POLICY(0|2) REPS > out.tsv
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>

static long now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000L + t.tv_nsec / 1000; }
static long rd(const char *p) { FILE *f = fopen(p, "r"); long v = -1; if (f) { if (fscanf(f, "%ld", &v) != 1) v = -1; fclose(f); } return v; }
static int cmpl(const void *a, const void *b) { long x = *(const long *)a, y = *(const long *)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv)
{
	int pol = argc > 1 ? atoi(argv[1]) : 2, reps = argc > 2 ? atoi(argv[2]) : 15;
	char d[96], minp[128], curp[128], avp[128];
	snprintf(d, sizeof d, "/sys/devices/system/cpu/cpufreq/policy%d", pol);
	snprintf(minp, sizeof minp, "%s/scaling_min_freq", d);
	snprintf(curp, sizeof curp, "%s/scaling_cur_freq", d);
	snprintf(avp, sizeof avp, "%s/scaling_available_frequencies", d);
	cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(pol == 2 ? 0 : 4, &cs); sched_setaffinity(0, sizeof cs, &cs);
	long f[16]; int nf = 0;
	FILE *af = fopen(avp, "r");
	while (af && nf < 16 && fscanf(af, "%ld", &f[nf]) == 1) nf++;
	if (af) fclose(af);
	long orig = rd(minp), hwmin = f[0];
	int fd = open(minp, O_WRONLY);
	if (fd < 0) { perror(minp); return 1; }
	char b[32];
	#define SETMIN(k) do { int n_ = snprintf(b, sizeof b, "%ld\n", (long)(k)); if (pwrite(fd, b, n_, 0) != n_) perror("write"); } while (0)
	printf("policy\tfrom_mhz\tto_mhz\tn\tmedian_us\tmin_us\tmax_us\tskipped\n");
	for (int i = 0; i < nf; i++)
		for (int j = i + 1; j < nf; j++) {
			long t[64]; int n = 0, skipped = 0;
			for (int r = 0; r < reps * 3 && n < reps && n < 64; r++) {
				SETMIN(hwmin); usleep(40000);		/* let the governor bring the idle cluster down */
				SETMIN(f[i]); usleep(20000);		/* hold it at the start clock */
				if (rd(curp) != f[i]) { skipped++; continue; }
				long t0 = now_us(); SETMIN(f[j]); long t1 = now_us();
				if (rd(curp) != f[j]) { skipped++; continue; }
				t[n++] = t1 - t0;
			}
			qsort(t, n, sizeof *t, cmpl);
			printf("%d\t%ld\t%ld\t%d\t%ld\t%ld\t%ld\t%d\n", pol, f[i] / 1000, f[j] / 1000, n, n ? t[n / 2] : -1, n ? t[0] : -1,
			       n ? t[n - 1] : -1, skipped);
			fflush(stdout);
		}
	SETMIN(orig);
	return 0;
}
