// altasram_hold KIB SECONDS - hold one alta_sram pool allocation (write-combine) for a while, e.g. to show that an NPU
// program then stays in its share. Prints the offset, then sleeps; the allocation goes when the process ends.
#include <stdio.h>
#include <stdlib.h>
#include "altasram.h"
int main(int argc, char **argv) {
	if (argc < 3) { fprintf(stderr, "usage: altasram_hold KIB SECONDS\n"); return 2; }
	struct alta_sram s;
	int r = alta_sram_alloc(&s, strtoul(argv[1], NULL, 10) << 10, 0);
	if (r) { fprintf(stderr, "altasram_hold: %s\n", strerror(-r)); return 3; }
	printf("altasram_hold: %zu KiB at +0x%llx for %s s\n", s.size >> 10, (unsigned long long)s.offset, argv[2]);
	fflush(stdout);
	sleep(atoi(argv[2]));
	alta_sram_free(&s);
	return 0;
}
