"""A minimal chroot for the actor process and its tools.

Creating the jail requires root privileges. The child drops supplementary
groups, gid, uid and privilege gain before executing the actor runtime.
"""

from __future__ import annotations
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess

POLICY_UID = POLICY_GID = 65534


def interpreter_layout(python: Path) -> dict:
    """Resolve runtime directories from the configured Python interpreter."""
    script = """
import importlib.util
import json
from pathlib import Path
import site
import sys
import sysconfig

locations = list(site.getsitepackages())
for name in ('numpy', 'scipy', 'PIL'):
    spec = importlib.util.find_spec(name)
    if spec and spec.submodule_search_locations:
        locations.extend(str(Path(path).parent) for path in spec.submodule_search_locations)
print(json.dumps(dict(
    stdlib=sysconfig.get_path('stdlib'),
    prefix=sys.prefix,
    base_prefix=sys.base_prefix,
    site_packages=list(dict.fromkeys(locations)),
    base_site_packages=sysconfig.get_path('purelib', vars={
        'base': sys.base_prefix, 'platbase': sys.base_prefix,
    }),
    version='%d.%d' % sys.version_info[:2],
    libdir=sysconfig.get_config_var('LIBDIR') or sys.base_prefix + '/lib',
)))
"""
    result = subprocess.run(
        [str(python), "-B", "-c", script], capture_output=True, text=True, check=True
    )
    layout = json.loads(result.stdout)
    if not Path(layout["stdlib"]).is_dir():
        raise FileNotFoundError("Configured Python standard library is missing")
    return layout


def build_jail(root: Path, python: Path, codex: Path) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    root.chmod(493)
    files = set()

    def copy_file(source):
        source = Path(source)
        if not source.is_file():
            return
        destination = root / str(source).lstrip("/")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination, follow_symlinks=True)
        files.add(str(source))

    executables = [codex, python]
    for name in (
        "bash",
        "sh",
        "cat",
        "ls",
        "sed",
        "rg",
        "head",
        "tail",
        "wc",
        "mkdir",
        "cp",
        "mv",
        "rm",
        "touch",
        "date",
        "env",
        "pwd",
        "sort",
        "uniq",
        "cut",
        "tr",
        "tee",
        "sleep",
        "true",
        "id",
    ):
        path = shutil.which(name)
        if path:
            executables.append(Path(path))
    for executable in executables:
        copy_file(executable)
    code_host = codex.resolve().parent / "codex-code-mode-host"
    if not code_host.is_file():
        raise FileNotFoundError(
            "Codex code-mode runtime is missing from the installed package"
        )
    code_host_destination = (
        root / codex.parent.relative_to("/") / "codex-code-mode-host"
    )
    code_host_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(code_host, code_host_destination)
    files.add(str(code_host))
    (root / "bin").mkdir(exist_ok=True)
    for name in ("bash", "sh"):
        if not (root / "bin" / name).exists():
            copy_file(Path("/bin") / name)
    for executable in executables:
        alias = root / "bin" / executable.name
        if not alias.exists():
            alias.symlink_to(executable)
    layout = interpreter_layout(python)
    if layout["prefix"] != layout["base_prefix"]:
        configuration = root / str(python.parent.parent).lstrip("/") / "pyvenv.cfg"
        configuration.parent.mkdir(parents=True, exist_ok=True)
        configuration.write_text(
            f"home = {Path(layout['base_prefix']) / 'bin'}\n"
            "include-system-site-packages = true\n"
        )
    stdlib = Path(layout["stdlib"])
    for source in stdlib.rglob("*"):
        relative = source.relative_to(stdlib)
        if (
            "site-packages" not in relative.parts
            and "__pycache__" not in relative.parts
        ):
            copy_file(source)
    for site in map(Path, layout["site_packages"]):
        for package in (
            "numpy",
            "numpy.libs",
            "scipy",
            "scipy.libs",
            "PIL",
            "pillow.libs",
            "Pillow.libs",
        ):
            folder = site / package
            if folder.exists():
                for source in folder.rglob("*"):
                    if "__pycache__" not in source.parts:
                        copy_file(source)
    # The copied executable uses its base runtime without the host's virtualenv
    # configuration. Register only directories containing the copied allowlist;
    # never copy or execute arbitrary host .pth files.
    runtime_site = root / str(layout["base_site_packages"]).lstrip("/")
    runtime_site.mkdir(parents=True, exist_ok=True)
    (runtime_site / "event_trigger_runtime.pth").write_text(
        "\n".join(layout["site_packages"]) + "\n"
    )
    binaries = executables + [Path(f) for f in files if f.endswith(".so")]
    inspected = set()
    for binary in binaries:
        if str(binary) in inspected:
            continue
        inspected.add(str(binary))
        result = subprocess.run(["ldd", str(binary)], capture_output=True, text=True)
        for library in re.findall("(/[^\\s()]+)", result.stdout):
            copy_file(library)
    for source in Path(layout["libdir"]).glob("libpython" + layout["version"] + ".so*"):
        copy_file(source)
    for source in (
        "/etc/resolv.conf",
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/localtime",
    ):
        copy_file(source)
    for name in ("libnss_dns.so.2", "libnss_files.so.2", "libresolv.so.2"):
        copy_file(Path("/lib/x86_64-linux-gnu") / name)
    (root / "etc/passwd").write_text(
        "root:x:0:0:root:/root:/bin/bash\nnobody:x:65534:65534:policy:/tmp:/bin/bash\n"
    )
    (root / "etc/group").write_text("root:x:0:\nnogroup:x:65534:\n")
    for name in ("tmp", "root", "dev", "episode", "codex_home"):
        (root / name).mkdir(exist_ok=True)
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/self/exe").symlink_to(codex)
    (root / "tmp").chmod(1023)
    for name in ("null", "zero", "random", "urandom"):
        source = Path("/dev") / name
        os.mknod(root / "dev" / name, stat.S_IFCHR | 438, source.stat().st_rdev)
        (root / "dev" / name).chmod(438)
    alias = root / str(root).lstrip("/")
    alias.parent.mkdir(parents=True, exist_ok=True)
    alias.symlink_to("/")
    os.chown(root / "codex_home", POLICY_UID, POLICY_GID)
    return dict(
        method="chroot_then_drop_uid_gid_no_new_privs",
        root=str(root),
        uid=POLICY_UID,
        gid=POLICY_GID,
        copied_runtime_files=len(files),
        simulator_source_copied=False,
        prior_episodes_copied=False,
        original_conversation_copied=False,
        proc_mounted=False,
    )


def child_setup(root: Path, cwd: Path):
    """Called before exec, while only the short-lived child has root rights."""
    os.chroot(root)
    os.chdir(cwd)
    os.setgroups([])
    os.setgid(POLICY_GID)
    os.setuid(POLICY_UID)
    if ctypes.CDLL(None, use_errno=True).prctl(38, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")


def own_agent_workspace(agent: Path):
    for path in [agent, *agent.rglob("*")]:
        if not path.is_symlink():
            os.chown(path, POLICY_UID, POLICY_GID)
