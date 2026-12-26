// burst: how much slower is a short burst of CPU work right after an idle gap (clock has dropped) than the same work
// at full speed? Shows the ramp-up cost of the cpufreq governor setting (schedutil rate_limit_us). No root.
// For each core (cpu0 = A53, cpu4 = A73) and burst size (5 / 30 ms at full speed): 25 trials of sleep 300 ms -> timed
// burst; "warm" = the same burst right after 300 ms of spinning. Prints medians / p90 and the clock seen before bursts.
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static volatile unsigned long sink;
static void work(long n) { unsigned long x = 1; for (long i = 0; i < n; i++) x = x * 6364136223846793005UL + 1442695040888963407UL; sink = x; }
static double timed(long n) { double t = now(); work(n); return (now() - t) * 1e3; }
static void spin(double s) { double e = now() + s; while (now() < e) work(1000); }
static long khz(int cpu) { char p[96]; long f = 0; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu);
	FILE *fp = fopen(p, "r"); if (fp) { if (fscanf(fp, "%ld", &f) != 1) f = 0; fclose(fp); } return f; }
static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
static int cmpl(const void *a, const void *b) { long x = *(long *)a, y = *(long *)b; return (x > y) - (x < y); }
int main(void)
{
	int cpus[] = { 0, 4 }, trials = 25;
	double ms_sizes[] = { 5, 30 };
	FILE *rl = fopen("/sys/devices/system/cpu/cpufreq/schedutil/rate_limit_us", "r"); int r = -1;
	if (rl) { if (fscanf(rl, "%d", &r) != 1) r = -1; fclose(rl); }
	printf("schedutil rate_limit_us=%d, %d trials each, medians (p90)\n", r, trials);
	for (int c = 0; c < 2; c++) {
		cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[c], &s); sched_setaffinity(0, sizeof s, &s);
		spin(0.3);
		long n1 = 2000000; double t1 = timed(n1);	/* calibrate at full speed */
		for (int z = 0; z < 2; z++) {
			long n = (long)(n1 * ms_sizes[z] / t1);
			double cold[64], warm[64]; long f[64];
			for (int i = 0; i < trials; i++) {
				usleep(300000); f[i] = khz(cpus[c]); cold[i] = timed(n);
				spin(0.3); warm[i] = timed(n);
			}
			qsort(cold, trials, sizeof(double), cmpd); qsort(warm, trials, sizeof(double), cmpd); qsort(f, trials, sizeof(long), cmpl);
			double mc = cold[trials / 2], mw = warm[trials / 2];
			printf("cpu%d %s %2.0f ms burst: after idle %6.2f ms (%6.2f)  warm %6.2f ms  -> %.2fx, +%.2f ms; clock before burst %ld MHz (median)\n",
			       cpus[c], cpus[c] < 2 ? "A53" : "A73", ms_sizes[z], mc, cold[trials * 9 / 10], mw, mc / mw, mc - mw, f[trials / 2] / 1000);
			fflush(stdout);
		}
	}
	return 0;
}
