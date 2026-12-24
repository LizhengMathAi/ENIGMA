"""Run two offline Qwen3-8B LoRA updates over USB on a Pixel 8."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from pack import ROOT, SPEC, prepare, verify
from report import STATE_BYTES, compare, export, measure, save

BASE = "/data/local/tmp" + "/enigma-qwen3-8b-v1"
MARK = "enigma-qwen3-8b-4670b38ed645-v1"
GIB = 1 << 30
LOGS = ("trace.csv", "usage.csv", "step0.json", "step1.json")
STATES = ("state0.bin", "state1.bin")
OUTPUTS = (*STATES, *LOGS)
PROGRAMS = SPEC["arm64"]


class Failure(RuntimeError):
    pass


def adb_location():
    name = "adb.exe" if os.name == "nt" else "adb"
    for path in (
        ROOT / "tools" / "platform-tools" / name,
        Path(os.environ.get("ANDROID_HOME", Path.home() / "Android" / "Sdk"))
        / "platform-tools"
        / name,
    ):
        if path.is_file():
            return str(path)
    if exe := shutil.which(name):
        return exe
    raise Failure("Install Android SDK Platform-Tools, or pass --adb PATH.")


class Phone:
    def __init__(self, adb):
        self.command = [adb or adb_location(), "-d"]

    def call(self, *args):
        p = subprocess.run(
            [*self.command, *map(str, args)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
        )
        if p.returncode:
            raise Failure((p.stderr or p.stdout or f"ADB failed ({p.returncode})").strip())
        return p.stdout.strip()

    def sh(self, cmd):
        return self.call("shell", cmd)

    def info(self):
        props = {}
        for key in (
            "ro.product.model",
            "ro.product.device",
            "ro.product.cpu.abi",
            "ro.build.version.sdk",
            "ro.kernel.qemu",
            "ro.build.id",
        ):
            props[key] = self.sh("getprop " + key)
        if (
            props["ro.product.model"] != "Pixel 8"
            or props["ro.product.device"] != "shiba"
            or props["ro.kernel.qemu"] == "1"
            or props["ro.product.cpu.abi"] != "arm64-v8a"
            or int(props["ro.build.version.sdk"]) < 30
        ):
            raise Failure("This package targets a USB-connected physical Pixel 8 (shiba, ARM64).")
        if self.sh("getconf PAGE_SIZE") != "4096":
            raise Failure("This kernel layout requires 4 KiB pages. No files have been installed.")
        props["page_bytes"] = 4096
        props["free_gib"] = self.free() / GIB
        print(
            f"Pixel 8 / API {props['ro.build.version.sdk']} / ARM64 / {props['free_gib']:.1f} GiB free"
        )
        return props

    def conditions(self):
        # Retain only power and RAM counters, never device identifiers or account data.
        data = {}
        try:
            for key, value in re.findall(
                r"(?m)^\s*(level|temperature):\s*(\d+)", self.sh("dumpsys battery")
            ):
                data["battery_percent" if key == "level" else "battery_celsius"] = (
                    int(value) if key == "level" else int(value) / 10
                )
            for key, value in re.findall(
                r"(?m)^(MemTotal|MemAvailable|SwapFree):\s*(\d+)", self.sh("cat /proc/meminfo")
            ):
                data[key + "_kib"] = int(value)
        except Failure:
            pass
        return data

    def free(self):
        return int(self.sh("df -k /data").splitlines()[-1].split()[3]) * 1024

    def here(self, command):
        return self.sh(f"set -e; cd {BASE}; {command}")

    @contextmanager
    def session(self, clean=False):
        # Use an exclusive owner-marked directory. Never follow a substituted link.
        root = f"test ! -L {BASE} && test -d {BASE}"
        if self.sh(f"if {root}; then echo yes; fi") != "yes":
            if clean:
                print("Nothing installed.")
                yield False
                return
            self.sh(f"umask 077; mkdir {BASE} && echo {MARK} > {BASE}/owner")
        if self.here("cat owner") != MARK:
            raise Failure("Unrecognized device directory. Leaving it untouched.")
        # The shell holds a kernel lock only while the ADB pipe is connected.
        lock = f"cd {BASE} && exec 9<owner && flock -n 0 <&9 && echo locked && read release"
        with subprocess.Popen(
            [*self.command, "shell", "-T", lock], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as holder:
            if holder.stdout.readline().strip() != b"locked":
                raise Failure("Device directory busy or flock unavailable.")
            if self.here("pidof trim.bin plain.bin >/dev/null && echo busy || echo idle") != "idle":
                raise Failure("Training is already in progress.")
            try:
                yield True
            finally:
                if holder.poll() is None:
                    try:
                        holder.stdin.write(b"done\\n")
                        holder.stdin.flush()
                    except BrokenPipeError:
                        pass

    def cleanup(self):
        with self.session(clean=True) as installed:
            if not installed:
                return
            names = (*PROGRAMS, *SPEC["files"], *OUTPUTS, "incoming")
            self.here("rm -f " + " ".join(names))
            self.here("rm owner")
            self.sh(f"rmdir {BASE}")
        print("Removed the ENIGMA payload and executables. Host results retained.")

    def install(self, src, expected, executable=False):
        name = src.name
        verify(src, expected)
        # ADB sync can truncate large transfers. Only rename after on-device verification.
        self.here("rm -f incoming")
        subprocess.run([*self.command, "push", "-Z", str(src), BASE + "/incoming"], check=True)
        if self.here("sha256sum incoming").split()[0] != expected:
            raise Failure(f"USB verification failed for {name}. Reconnect and retry.")
        mode = 700 if executable else 600
        self.here(f"chmod {mode} incoming; mv -f incoming {name}")

    def check(self):
        for name, expected in PROGRAMS.items():
            self.install(ROOT / "bin" / name, expected, True)
        result = self.here("./test.bin")
        if len(re.findall(r"69632 BF16 equal", result)) != 4:
            raise Failure("ARM64 numerical self-test did not finish")
        print("Four native arithmetic checks passed.")
        return result

    def stage(self, payload, check_only):
        self.here("rm -f incoming")
        pending = []
        for name, spec in SPEC["files"].items():
            path = payload / name
            if self.here(f"test -L {name} && echo link || echo ok") != "ok":
                raise Failure(f"Unexpected link for {name}")
            size = self.here(f"if test -f {name}; then stat -c %s {name}; fi")
            if size == str(spec["bytes"]):
                print("Checking cached", name, flush=True)
                if self.here(f"sha256sum {name}").split()[0] == spec["sha256"]:
                    continue
            if not path.is_file() or path.stat().st_size != spec["bytes"]:
                if check_only:
                    print(f"Missing or incomplete host input {name}. Run prepare before training.")
                    return
                raise Failure(f"Missing or incomplete {path}. Run prepare first.")
            pending.append(name)
        need = sum(SPEC["files"][name]["bytes"] for name in pending) + 2 * GIB
        print(
            f"Ready to transfer {(need - 2 * GIB) / GIB:.2f} GiB. Allow 2 GiB for outputs and headroom."
        )
        if self.free() < need:
            raise Failure(f"Free at least {need / GIB:.1f} GiB on the phone.")
        if not check_only:
            for name in pending:
                print("Verifying and sending", name, flush=True)
                self.install(payload / name, SPEC["files"][name]["sha256"])

    def train(self, name, folder, retain):
        folder.mkdir()
        before = self.conditions()
        save(folder / "before.json", before)
        self.here("rm -f " + " ".join(OUTPUTS))
        try:
            cache = self.here("./cache.bin")
        except Failure:
            cache = "Cache residency unavailable"
        print(cache, flush=True)
        (folder / "cache.txt").write_text(cache + "\n", encoding="utf8")
        print(f"Starting {name}. Keep USB connected until both updates finish.", flush=True)
        command = [*self.command, "shell", f"cd {BASE} && exec ./{name}.bin {name}"]
        with (
            (folder / "console.txt").open("w", encoding="utf8") as log,
            subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as proc,
        ):
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line.rstrip(), flush=True)
            if proc.wait():
                raise Failure(f"{name} stopped. See {folder / 'console.txt'}.")
        after = self.conditions()
        save(folder / "after.json", after)
        for item in LOGS:
            self.call("pull", BASE + "/" + item, folder / item)
        states = []
        for item in STATES:
            if self.here(f"stat -c %s {item}") != str(STATE_BYTES):
                raise Failure("Incomplete state snapshot")
            sha = self.here(f"sha256sum {item}").split()[0]
            if not re.fullmatch("[a-f0-9]{64}", sha):
                raise Failure("No valid state digest")
            states.append(sha)
        record = measure(folder, states)
        record.update(before=before, after=after)
        record["cache_report"] = cache.splitlines()
        record["cold_start_observed"] = len(re.findall(r" after=0$", cache, re.M)) == 3
        record["storage"] = re.findall(
            r"^input (.*)$", (folder / "console.txt").read_text(encoding="utf8"), re.M
        )
        save(folder / "metrics.json", record)
        print(f"{name}  {record['seconds']:.2f} s for two steps")
        for key in ("peak_pss_gib", "vmhwm_gib", "read_gib"):
            val = record[key]
            print(" ", key, f"{val:.3f}" if val is not None else "unavailable")
        if name == "trim" or retain:
            for item in STATES if retain else STATES[-1:]:
                self.call("pull", BASE + "/" + item, folder / item)
                verify(folder / item, states[STATES.index(item)])
            if name == "trim":
                record["updated_factors_sha256"] = export(folder / STATES[-1], states[-1])
                save(folder / "metrics.json", record)
                if not retain:
                    (folder / STATES[-1]).unlink()
        self.here("rm -f " + " ".join(OUTPUTS))
        return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", nargs="?", default="run", choices=["prepare", "check", "run", "compare", "clean"]
    )
    parser.add_argument("--adb", help="path to the host adb executable")
    parser.add_argument(
        "--model", type=Path, help="directory with the five original safetensors shards"
    )
    default = (
        ROOT / "payload"
        if (ROOT / "payload").is_dir()
        else Path.home() / ".cache" / "enigma" / "qwen3-8b-v1"
    )
    parser.add_argument("--payload", type=Path, default=default, help="offline file directory")
    parser.add_argument("--out", type=Path, default=Path.home() / "ENIGMA-results")
    parser.add_argument(
        "--keep-states", action="store_true", help="also save every full state to the host"
    )
    args = parser.parse_args(argv)
    if args.action == "prepare":
        prepare(args.payload, args.model)
        return
    phone = Phone(args.adb)
    try:
        info = phone.info()
    except Failure as e:
        raise Failure(
            f"{e}\nConnect just one Pixel 8 via USB, unlock it and approve USB debugging."
        ) from e
    if args.action == "clean":
        phone.cleanup()
        return
    if args.action != "check":
        args.out.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(args.out).free < (2 * GIB if args.keep_states else GIB):
            raise Failure("Free 1 GiB on the host (2 GiB with --keep-states).")
    with phone.session():
        info["self_test"] = phone.check()
        phone.stage(args.payload, args.action == "check")
        if args.action == "check":
            return
        output = args.out / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        output.mkdir(parents=True)
        print("Results", output, flush=True)
        result = dict(device=info, inputs=SPEC, strict_comparison=None)
        save(output / "summary.json", result)
        for name in ("plain", "trim") if args.action == "compare" else ("trim",):
            result[name] = phone.train(name, output / name, args.keep_states)
            save(output / "summary.json", result)
        if "plain" in result:
            comparison = compare(result["plain"], result["trim"])
            result["strict_comparison"] = comparison
            save(output / "summary.json", result)
            if not comparison["matched"]:
                raise Failure("Numerical mismatch. Inspect strict_comparison in summary.json.")
            print(
                f"Both states and all losses match. Observed time ratio {comparison['speedup']:.3f}x."
            )
            if not all(result[n]["cold_start_observed"] for n in ("plain", "trim")):
                print("Cache conditions unconfirmed. Treat the time ratio as diagnostic.")
        else:
            print("Two updates complete. Use compare to check same-device agreement.")
        print("Adapter", output / "trim" / "adapter")
        print("Report", output / "summary.json")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Reconnect and check the device before retrying.")
    except (
        Failure,
        OSError,
        ValueError,
        EOFError,
        ImportError,
        subprocess.CalledProcessError,
    ) as error:
        sys.exit(f"Stopped: {error}")
