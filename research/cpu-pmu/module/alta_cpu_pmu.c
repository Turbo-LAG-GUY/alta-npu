// SPDX-License-Identifier: GPL-2.0
/*
 * alta_cpu_pmu: counting-only CPU performance counters for the A311D (Khadas VIM3).
 *
 * The board's device tree has no arm-pmu node, so perf has no hardware events at all. This module adds one node at
 * run time (alta_cpu_pmu.dtso: / { alta-cpu-pmu { compatible = "arm,armv8-pmuv3"; }; }) with NO interrupts. The
 * built-in PMUv3 driver (drivers/perf/arm_pmuv3.c) binds it; arm_pmu_platform.c's pmu_parse_irqs() then covers all
 * CPUs and sets PERF_PMU_CAP_NO_INTERRUPT: perf stat works, sampling is refused (perf record: use -e cpu-clock).
 * A53 and A73 share the architectural PMUv3 event numbers, so one PMU for all six cores is fine for those events.
 * Without the overflow interrupt, 32-bit counters must be read before they wrap: use perf stat -I <ms> on long runs,
 * or 64-bit chained counters (armv8_pmuv3/<event>,long/ or config1=1).
 *
 * Safety: the kernel booted at EL2 and its EL2 setup (el2_setup.h, __init_el2_debug) already reads PMCR_EL0 at every
 * boot, so PMU register access does not trap to the firmware.
 * No module_exit on purpose: the PMU driver has no remove callback (suppress_bind_attrs), so the node and the PMU
 * stay until reboot; the module can't be unloaded.
 */
#include <linux/module.h>
#include <linux/of.h>

#include "alta_cpu_pmu_dtbo.h"	/* alta_cpu_pmu_dtbo[], alta_cpu_pmu_dtbo_len: dtc + xxd output, made by build.sh */

static int __init alta_cpu_pmu_init(void)
{
	static const char *const compat[] = {
		"arm,armv8-pmuv3", "arm,cortex-a53-pmu", "arm,cortex-a73-pmu",
	};
	int i, ret, id = 0;
	void *fdt;

	for (i = 0; i < ARRAY_SIZE(compat); i++) {
		struct device_node *np = of_find_compatible_node(NULL, NULL, compat[i]);

		if (np) {
			pr_info("alta_cpu_pmu: the device tree already has %pOF (%s): nothing to do\n", np, compat[i]);
			of_node_put(np);
			return -EEXIST;
		}
	}

	/* aligned copy: the FDT header must be 8-byte aligned (the overlay code copies it again) */
	fdt = kmemdup(alta_cpu_pmu_dtbo, alta_cpu_pmu_dtbo_len, GFP_KERNEL);
	if (!fdt)
		return -ENOMEM;
	ret = of_overlay_fdt_apply(fdt, alta_cpu_pmu_dtbo_len, &id, NULL);
	kfree(fdt);
	if (ret) {
		pr_err("alta_cpu_pmu: applying the overlay failed: %d\n", ret);
		if (id)
			of_overlay_remove(&id);
		return ret;
	}
	pr_info("alta_cpu_pmu: added /alta-cpu-pmu (overlay changeset %d); look for 'hw perfevents' lines next\n", id);
	return 0;
}
module_init(alta_cpu_pmu_init);

MODULE_DESCRIPTION("Counting-only CPU PMU node for the A311D (no PMU in its device tree)");
MODULE_LICENSE("GPL");
