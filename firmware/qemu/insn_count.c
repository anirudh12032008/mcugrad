/* QEMU TCG plugin: exact retired-instruction counter readable by the guest.
 *
 *   qemu-system-arm ... -plugin libinsn_count.dylib,pc=0x<addr>[,reg=r0]
 *
 * Every executed guest instruction adds 1 to a per-vCPU counter (inline op, like QEMU's own
 * contrib/plugins/insn.c with inline=on). When the instruction at `pc` is about to execute,
 * the low 32 bits of the counter are written into register `reg`. The guest side
 * (firmware/qemu/armv6m/startup.c: emu_icount) is `movs r0,#0; bx lr` with `pc` = the address
 * of the `bx lr`, so without this plugin it returns 0 and with it returns the number of
 * instructions executed so far (the `movs` included, the `bx` not). Differences between two
 * reads are therefore exact instruction counts. At exit the total goes to stderr.
 *
 * Host build (macOS; Linux: drop -undefined dynamic_lookup, use .so):
 *   cc -O2 -shared -fPIC -undefined dynamic_lookup $(pkg-config --cflags glib-2.0) \
 *      -I<qemu prefix>/include insn_count.c -o libinsn_count.dylib
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <glib.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

static struct qemu_plugin_scoreboard *s_counts;
static qemu_plugin_u64 s_count;
static uint64_t s_pc;
static const char *s_reg_name = "r0";
static struct qemu_plugin_register *s_reg;   /* single-vCPU machines only */
static bool s_have_reg;                      /* r0's handle is NULL (it is the gdb index) */

static void vcpu_init(unsigned int vcpu, void *udata)
{
    GArray *regs = qemu_plugin_get_registers();
    (void)udata;
    for (guint i = 0; i < regs->len; i++) {
        qemu_plugin_reg_descriptor *d = &g_array_index(regs, qemu_plugin_reg_descriptor, i);
        if (strcmp(d->name, s_reg_name) == 0) {
            s_reg = d->handle;
            s_have_reg = true;
        }
    }
    if (!s_have_reg) {
        fprintf(stderr, "insn_count: vcpu %u has no register %s; it has:", vcpu, s_reg_name);
        for (guint i = 0; i < regs->len; i++)
            fprintf(stderr, " %s", g_array_index(regs, qemu_plugin_reg_descriptor, i).name);
        fprintf(stderr, "\n");
        exit(2);
    }
    g_array_free(regs, TRUE);
}

static void deliver(unsigned int vcpu, void *udata)
{
    uint32_t v = (uint32_t)qemu_plugin_u64_get(s_count, vcpu);
    GByteArray buf = {.data = (guint8 *)&v, .len = sizeof v};   /* little-endian guest */
    (void)udata;
    qemu_plugin_write_register(s_reg, &buf);
}

static void tb_trans(struct qemu_plugin_tb *tb, void *udata)
{
    size_t n = qemu_plugin_tb_n_insns(tb);
    (void)udata;
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
            insn, QEMU_PLUGIN_INLINE_ADD_U64, s_count, 1);
        if (qemu_plugin_insn_vaddr(insn) == s_pc)
            qemu_plugin_register_vcpu_insn_exec_cb(insn, deliver, QEMU_PLUGIN_CB_RW_REGS, NULL);
    }
}

static void at_exit(void *udata)
{
    char msg[64];
    (void)udata;
    snprintf(msg, sizeof msg, "insn_count: total=%" PRIu64 "\n", qemu_plugin_u64_sum(s_count));
    qemu_plugin_outs(msg);
    qemu_plugin_scoreboard_free(s_counts);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info,
                                           int argc, char **argv)
{
    (void)info;
    for (int i = 0; i < argc; i++) {
        if (strncmp(argv[i], "pc=", 3) == 0) s_pc = strtoull(argv[i] + 3, NULL, 0);
        else if (strncmp(argv[i], "reg=", 4) == 0) s_reg_name = argv[i] + 4;
        else {
            fprintf(stderr, "insn_count: unknown option %s\n", argv[i]);
            return -1;
        }
    }
    if (!s_pc) {
        fprintf(stderr, "insn_count: pc=<addr> is required\n");
        return -1;
    }
    s_counts = qemu_plugin_scoreboard_new(sizeof(uint64_t));
    s_count = qemu_plugin_scoreboard_u64(s_counts);
    qemu_plugin_register_vcpu_init_cb(id, vcpu_init, NULL);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans, NULL);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
