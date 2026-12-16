#!/usr/bin/env python3
"""sandbox.py run JOB_ID [TIMEOUT_S] | clean DAYS: run a model-written script on the x86 PC, for chat/pc_worker.py.

Runs ON THE PC but lives on the board: pc_worker.py copies the job (script.py + inputs/) to
~/Documents/AI_Projects/qwen-worker/jobs/JOB_ID, then sends this file over ssh (ssh PC 'python3 - run ID 120' <
sandbox.py). The script runs as the PC venv's `python3 -I script.py` (numpy etc.) in the job folder, after the
child process locks itself down; everything it starts inherits the locks:
  - Landlock (the PC's kernel has ABI 8): read + execute only /usr /lib* /bin /sbin /etc /opt, the venv, its own
    /proc/<pid>, /proc/cpuinfo + meminfo, /sys/devices/system/cpu, /dev/null /dev/zero /dev/urandom; read + write
    only the job folder. The rest of $HOME (other projects, keys) can be neither read nor written. TCP bind and
    connect denied; signals and abstract unix sockets confined to the sandbox.
  - seccomp: socket() of every family, io_uring, ptrace and process_vm_* fail with EACCES: no network, no D-Bus or
    agent sockets (systemd --user over D-Bus would be a way out). socketpair and pipes still work.
  - no_new_privs, a clean environment (HOME = the job folder), its own session, killed as a group at the timeout
    (default 120 s), at most 2 GiB per file written and 16 GiB of address space.
(Ubuntu 24.04 denies unprivileged user namespaces, so bubblewrap cannot run here; Landlock needs no privileges.)
Prints the script's stdout + stderr (the first 100k + last 20k chars when longer), then "EXIT <code>".
"""
import ctypes
import os
import resource
import shutil
import signal
import stat
import struct
import sys
import time

W = os.path.expanduser("~/Documents/AI_Projects/qwen-worker")
VENV = os.path.expanduser("~/Documents/AI_Projects/.venv")
libc = ctypes.CDLL(None, use_errno=True)


def syscall(n, *a):
    r = libc.syscall(n, *a)
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, "syscall %d: %s" % (n, os.strerror(e)))
    return r


# --- Landlock (uapi linux/landlock.h; x86_64 syscalls 444-446)
EXECUTE, WRITE_FILE, READ_FILE, READ_DIR = 1, 2, 4, 8
TRUNCATE, IOCTL_DEV = 1 << 14, 1 << 15
FILE_ONLY = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV
RO = EXECUTE | READ_FILE | READ_DIR


def landlock(job):
    abi = syscall(444, None, 0, 1)
    if abi < 4:
        raise OSError("Landlock ABI %d < 4 (no network rules)" % abi)
    fs_all = (1 << 13) - 1 | (1 << 13) | (TRUNCATE if abi >= 3 else 0) | (IOCTL_DEV if abi >= 5 else 0)
    net_all = 1 | 2                                            # BIND_TCP | CONNECT_TCP
    scoped = 3 if abi >= 6 else 0                              # abstract unix sockets | signals
    attr = struct.pack("QQQ", fs_all, net_all, scoped) if abi >= 6 else struct.pack("QQ", fs_all, net_all)
    buf = ctypes.create_string_buffer(attr, len(attr))
    rfd = syscall(444, buf, len(attr), 0)

    def allow(path, access):
        if not os.path.exists(path):
            return
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            access &= FILE_ONLY
        rule = ctypes.create_string_buffer(struct.pack("=Qi", access & fs_all, fd), 12)
        syscall(445, rfd, 1, rule, 0)                         # LANDLOCK_RULE_PATH_BENEATH
        os.close(fd)

    for p in ("/usr", "/lib", "/lib32", "/lib64", "/bin", "/sbin", "/etc", "/opt", VENV,
              "/proc/%d" % os.getpid(), "/proc/cpuinfo", "/proc/meminfo", "/sys/devices/system/cpu",
              "/dev/zero", "/dev/urandom", "/dev/random"):
        allow(p, RO)
    allow("/dev/null", READ_FILE | WRITE_FILE)
    allow(job, fs_all)
    syscall(446, rfd, 0)
    return abi


# --- seccomp (classic BPF)
class SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]


class SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(SockFilter))]


DENIED = (41, 425, 426, 427, 101, 310, 311)   # socket, io_uring_setup/enter/register, ptrace, process_vm_readv/writev


def seccomp():
    LD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, DENY, KILL = 0x7fff0000, 0x00050000 | 13, 0x80000000
    n = len(DENIED)
    deny_at = 5 + n + 1                                       # index of the DENY return
    prog = [(LD, 0, 0, 4), (JEQ, 1, 0, 0xc000003e), (RET, 0, 0, KILL), (LD, 0, 0, 0)]
    prog.append((JGE, deny_at - 5, 0, 0x40000000))            # x32 ABI
    for i, nr in enumerate(DENIED):
        here = 5 + i
        prog.append((JEQ, deny_at - here - 1, 0, nr))
    prog += [(RET, 0, 0, ALLOW), (RET, 0, 0, DENY)]
    arr = (SockFilter * len(prog))(*[SockFilter(*x) for x in prog])
    fprog = SockFprog(len(prog), arr)
    if libc.prctl(22, 2, ctypes.byref(fprog), 0, 0) != 0:     # PR_SET_SECCOMP, SECCOMP_MODE_FILTER
        raise OSError(ctypes.get_errno(), "seccomp")


def child(job, out_fd):
    try:
        os.setsid()
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.dup2(out_fd, 1)
        os.dup2(out_fd, 2)
        os.chdir(job)
        resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 30, 2 << 30))
        resource.setrlimit(resource.RLIMIT_AS, (16 << 30, 16 << 30))
        if libc.prctl(38, 1, 0, 0, 0) != 0:                    # PR_SET_NO_NEW_PRIVS
            raise OSError(ctypes.get_errno(), "no_new_privs")
        landlock(job)
        seccomp()
        env = dict(HOME=job, PATH="%s/bin:/usr/bin:/bin" % VENV, LANG="C.UTF-8", TMPDIR=job,
                   OPENBLAS_NUM_THREADS="8", OMP_NUM_THREADS="8", MPLBACKEND="Agg", MPLCONFIGDIR=job + "/.mpl")
        os.execve(VENV + "/bin/python3", ["python3", "-I", "script.py"], env)
    except BaseException as e:                                 # noqa: BLE001
        os.write(2, ("sandbox: could not start the script: %r\n" % e).encode())
    os._exit(126)


def run(job_id, timeout):
    job = os.path.join(W, "jobs", job_id)
    if not os.path.isfile(os.path.join(job, "script.py")):
        print("no job %s" % job)
        print("EXIT 127")
        return
    out_path = os.path.join(job, "stdout.txt")
    out_fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    pid = os.fork()
    if pid == 0:
        child(job, out_fd)
    os.close(out_fd)
    t0, code = time.monotonic(), None
    while code is None:
        p, status = os.waitpid(pid, os.WNOHANG)
        if p:
            code = os.waitstatus_to_exitcode(status)
        elif time.monotonic() - t0 > timeout:
            os.killpg(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            code = 124
            with open(out_path, "a") as f:
                f.write("\n[killed: over %d s]\n" % timeout)
        else:
            time.sleep(0.05)
    try:                                                       # leftovers of the group (background children)
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    text = open(out_path, errors="replace").read()
    if len(text) > 120000:
        text = text[:100000] + "\n[... %d chars cut ...]\n" % (len(text) - 120000) + text[-20000:]
    sys.stdout.write(text)
    print("\nEXIT %d" % code)


def clean(days):
    root = os.path.join(W, "jobs")
    for d in os.listdir(root) if os.path.isdir(root) else []:
        p = os.path.join(root, d)
        if os.path.isdir(p) and time.time() - os.path.getmtime(p) > days * 86400:
            shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"] and len(a) >= 2:
        run(a[1], int(a[2]) if len(a) > 2 else 120)
    elif a[:1] == ["clean"]:
        clean(float(a[1]) if len(a) > 1 else 14)
    else:
        print("usage: sandbox.py run JOB_ID [TIMEOUT_S] | clean DAYS")
        sys.exit(2)
