#!/usr/bin/env python3
"""Offline tests of the run-admission preflight (scripts/bench/common/host_preflight.py) and its runner hooks:
build / GPU exclusion, temperatures, gap since the previous turn, locale, link policy, own-scratch TTL cleanup,
peer forwarding of the limits and the durable receipt copy. CPU only, standard library only."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.join(HERE, "..", "common")
sys.path.insert(0, COMMON)
import host_preflight  # noqa: E402


def write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return path


def base_data(**extra):
    data = {"tctl_c": 80.0, "mem_available_bytes": 2**40, "filesystems": {}, "own_shm_bytes": 0,
            "compile_procs": [], "kfd_holders": [], "since_last_turn_s": None, "numeric_locale": "C",
            "iommu_perfopt": "1", "usb4_clx_policy": "0", "gpu_temp_c": 60.0, "nvme_temp_c": 45.0}
    data.update(extra)
    return data


class Collect(unittest.TestCase):
    def test_gpu_and_nvme_temperatures_by_hwmon_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "sys/class/hwmon/hwmon2/name", "amdgpu\n")
            write(root, "sys/class/hwmon/hwmon2/temp1_input", "71000\n")
            write(root, "sys/class/hwmon/hwmon3/name", "nvme\n")
            write(root, "sys/class/hwmon/hwmon3/temp1_label", "Composite\n")
            write(root, "sys/class/hwmon/hwmon3/temp1_input", "48850\n")
            write(root, "sys/class/hwmon/hwmon3/temp2_label", "Sensor 1\n")
            write(root, "sys/class/hwmon/hwmon3/temp2_input", "90000\n")
            data = host_preflight.collect(root, env={}, self_pid=1, uid=-1, now=0)
        self.assertEqual(data["gpu_temp_c"], 71.0)
        self.assertEqual(data["nvme_temp_c"], 48.85)  # the composite sensor only
        self.assertIsNone(data["own_shm_bytes"])
        self.assertEqual(data["numeric_locale"], "C")

    def test_stream_layout_and_start_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "sys/class/hwmon/hwmon4/name", "amdgpu")
            write(root, "sys/class/hwmon/hwmon4/freq1_input", "1600000000")
            stream = "sys/kernel/config/thunderbolt/stream"
            write(root, f"{stream}/link-1/data0/gpu_direct", "0")
            write(root, f"{stream}/link-1/data1/gpu_direct", "1")
            write(root, f"{stream}/link-1/data1/gpu_poll", "1")
            write(root, f"{stream}/link-2/data1/gpu_direct", "0")
            data = host_preflight.collect(root, env={}, self_pid=1, uid=-1, now=0)
        self.assertEqual(data["gpu_sclk_hz"], [1600000000])
        env = {"KIT_REQUIRE_USB4_LAYOUT": '{"link-1/data1":{"gpu_direct":"1","gpu_poll":"1"}}'}
        self.assertEqual(host_preflight.assess(data, env), [])
        env = {"KIT_REQUIRE_USB4_LAYOUT": '{"*/data1":{"gpu_direct":"1","gpu_poll":"1"}}'}
        failures = host_preflight.assess(data, env)
        self.assertEqual(len(failures), 2)
        self.assertIn("link-2/data1/gpu_direct is 0", failures[0])
        self.assertIn("link-2/data1/gpu_poll is None", failures[1])
        self.assertIn("no readable stream", host_preflight.assess(base_data(), env)[0])
        self.assertIn("must map", host_preflight.assess(data, {"KIT_REQUIRE_USB4_LAYOUT": "[]"})[0])

    def test_tmpfs_occupancy_counts_each_tmpfs_once(self):
        mounts = "1 0 0:1 / / rw - ext4 root rw\n2 1 0:2 / /dev/shm rw - tmpfs tmpfs rw\n"
        usage = {"tmp": {"used_bytes": 1024}, "dev/shm": {"used_bytes": 1024}}
        self.assertEqual(host_preflight.scratch_tmpfs_used(mounts, usage), 1024)
        self.assertEqual(host_preflight.scratch_tmpfs_used(
            mounts + "3 1 0:2 /sub /tmp rw - tmpfs tmpfs rw\n", usage), 1024)
        self.assertEqual(host_preflight.scratch_tmpfs_used(
            mounts + "3 1 0:3 / /tmp rw - tmpfs tmpfs rw\n", usage), 2048)
        self.assertEqual(len(host_preflight.assess(base_data(tmpfs_used_bytes=2**30),
                                                   {"KIT_MAX_TMPFS_USED_GIB": "1"})), 1)
        self.assertEqual(host_preflight.assess(base_data(tmpfs_used_bytes=2**29), {"KIT_MAX_TMPFS_USED_GIB": "1"}), [])

    def test_compilers_and_kfd_holders_exclude_this_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "proc/10/comm", "cc1plus\n")
            write(root, "proc/11/comm", "bash\n")
            write(root, "proc/12/comm", "clang\n")
            write(root, "proc/20/comm", "strix\n")
            write(root, "proc/21/comm", "python3\n")
            try:
                (root / "proc/20/fd").mkdir()
                (root / "proc/21/fd").mkdir()
                os.symlink("/dev/kfd", root / "proc/20/fd/5")
                os.symlink("/dev/kfd", root / "proc/21/fd/3")
                os.symlink("/dev/null", root / "proc/20/fd/0")
                links = True
            except (OSError, NotImplementedError):
                links = False
            data = host_preflight.collect(root, env={}, self_pid=21, uid=-1, now=0)
        self.assertEqual(data["compile_procs"], ["10:cc1plus", "12:clang"])
        if links:
            self.assertEqual(data["kfd_holders"], ["20:strix"])

    def test_gap_since_previous_turn_and_locale(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "last-turn"
            marker.touch()
            os.utime(marker, (1000, 1000))
            env = {"KIT_LAST_TURN_FILE": str(marker), "LANG": "es_ES.UTF-8"}
            data = host_preflight.collect(Path(tmp), env=env, self_pid=1, uid=-1, now=1100)
        self.assertEqual(data["since_last_turn_s"], 100.0)
        self.assertEqual(data["numeric_locale"], "es_ES.UTF-8")
        self.assertEqual(host_preflight.numeric_locale({"LC_ALL": "C", "LANG": "es_ES.UTF-8"}), "C")


class Assess(unittest.TestCase):
    def test_no_declared_limit_never_refuses(self):
        data = base_data(compile_procs=["1:cc1plus"], kfd_holders=["2:strix"], numeric_locale="es_ES.UTF-8")
        self.assertEqual(host_preflight.assess(data, {}), [])

    def test_build_and_gpu_exclusion_name_the_processes(self):
        data = base_data(compile_procs=["1:cc1plus", "2:clang"], kfd_holders=["9:strix"])
        failures = host_preflight.assess(data, {"KIT_BUILD_EXCLUSIVE": "1", "KIT_GPU_EXCLUSIVE": "1"})
        self.assertEqual(len(failures), 2)
        self.assertIn("1:cc1plus", failures[0])
        self.assertIn("KIT_BUILD_EXCLUSIVE", failures[0])
        self.assertIn("9:strix", failures[1])
        self.assertEqual(host_preflight.assess(base_data(), {"KIT_BUILD_EXCLUSIVE": "1", "KIT_GPU_EXCLUSIVE": "1"}), [])

    def test_temperatures_refuse_hot_or_unavailable(self):
        env = {"KIT_MAX_GPU_C": "80", "KIT_MAX_NVME_C": "70"}
        self.assertEqual(host_preflight.assess(base_data(), env), [])
        failures = host_preflight.assess(base_data(gpu_temp_c=85.0, nvme_temp_c=None), env)
        self.assertEqual(len(failures), 2)
        self.assertIn("KIT_MAX_GPU_C", failures[0])

    def test_gap_rule(self):
        env = {"KIT_MIN_GAP_S": "240", "KIT_LAST_TURN_FILE": "/x"}
        self.assertEqual(len(host_preflight.assess(base_data(since_last_turn_s=100.0), env)), 1)
        self.assertEqual(host_preflight.assess(base_data(since_last_turn_s=300.0), env), [])
        self.assertEqual(host_preflight.assess(base_data(since_last_turn_s=None), env), [])  # no previous turn
        self.assertIn("KIT_LAST_TURN_FILE", host_preflight.assess(base_data(), {"KIT_MIN_GAP_S": "240"})[0])

    def test_locale_link_policy_and_own_shm(self):
        self.assertEqual(len(host_preflight.assess(base_data(numeric_locale="es_ES.UTF-8"),
                                                   {"KIT_REQUIRE_LOCALE_C": "1"})), 1)
        self.assertEqual(host_preflight.assess(base_data(numeric_locale="C.UTF-8"), {"KIT_REQUIRE_LOCALE_C": "1"}), [])
        env = {"KIT_REQUIRE_IOMMU_PERFOPT": "1", "KIT_REQUIRE_USB4_CLX": "0"}
        self.assertEqual(host_preflight.assess(base_data(), env), [])
        self.assertEqual(len(host_preflight.assess(base_data(iommu_perfopt=None, usb4_clx_policy="1"), env)), 2)
        self.assertEqual(len(host_preflight.assess(base_data(own_shm_bytes=3 * 2**30), {"KIT_MAX_OWN_SHM_GIB": "2"})), 1)

    def test_malformed_switch_is_one_failure(self):
        self.assertEqual(len(host_preflight.assess(base_data(), {"KIT_GPU_EXCLUSIVE": "yes"})), 1)


class Clean(unittest.TestCase):
    def test_removes_only_own_old_prefixed_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_file = write(root, "tmp/kitx-a.bin", "x")
            old_dir = write(root, "dev/shm/kitx-dir/inner.bin", "y").parent
            fresh = write(root, "tmp/kitx-fresh", "z")
            other = write(root, "tmp/other-old", "w")
            uid = old_file.lstat().st_uid
            for path in (old_file, old_dir, other):
                os.utime(path, (1000, 1000))
            os.utime(fresh, (5000, 5000))
            result = host_preflight.clean(root, "kitx-", 600, uid=uid, now=5100)
            self.assertFalse(old_file.exists())
            self.assertFalse(old_dir.exists())
            self.assertTrue(fresh.exists())
            self.assertTrue(other.exists())
            self.assertEqual(len(result["removed"]), 2)
            os.utime(fresh, (1000, 1000))
            result = host_preflight.clean(root, "kitx-", 600, uid=uid + 1, now=5100)  # another user's entry
            self.assertTrue(fresh.exists())
            self.assertEqual(result["removed"], [])

    def test_refuses_broad_prefix_or_short_ttl(self):
        for prefix, ttl in (("", 600), ("ab", 600), ("a/b", 600), (".kit", 600), ("kitx-", 10)):
            with self.assertRaises(ValueError):
                host_preflight.clean(Path("."), prefix, ttl, uid=0, now=0)


@unittest.skipUnless(shutil.which("bash") and os.name == "posix", "needs a POSIX bash")
class RunnerHooks(unittest.TestCase):
    def bash(self, script, env):
        lib = os.path.join(COMMON, "runlib.sh")
        full = dict(os.environ, **env)
        return subprocess.run(["bash", "-c", f"source {lib!r}; {script}"], env=full, capture_output=True,
                              text=True, timeout=30, check=False)

    @unittest.skipUnless(shutil.which("flock"), "needs flock")
    def test_node_lease_excludes_build_and_allows_nested_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "node.lock"
            env = {"KIT_NODE_LOCK": str(lock), "KIT_NODE_LEASE_HELD": ""}
            r = self.bash("""
                exec 9>>"$KIT_NODE_LOCK"
                flock -x 9 || exit 90
                (kit_take_node_lease)
                [ "$?" = 75 ] || exit 91
                flock -u 9
                kit_take_node_lease || exit 92
                (kit_take_node_lease) || exit 93
                (unset KIT_NODE_LEASE_HELD; kit_take_node_lease)
                [ "$?" = 75 ]
            """, env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("node lease unavailable", r.stderr)

    def test_every_declared_limit_reaches_the_peer(self):
        r = self.bash("kit_host_guard_env; echo; kit_host_guarded && echo guarded",
                      {"KIT_GPU_EXCLUSIVE": "1", "KIT_MIN_GAP_S": "240"})
        self.assertIn("KIT_GPU_EXCLUSIVE=1", r.stdout)
        self.assertIn("KIT_MIN_GAP_S=240", r.stdout)
        self.assertIn("LC_ALL=C", r.stdout)
        self.assertIn("guarded", r.stdout)
        clean_env = {key: "" for key in ("KIT_MAX_TCTL_C", "KIT_MIN_MEM_GIB", "KIT_MAX_SHM_USED_GIB", "KIT_BUILD_LOCK",
                                         "KIT_GPU_EXCLUSIVE", "KIT_BUILD_EXCLUSIVE", "KIT_MIN_GAP_S")}
        self.assertNotIn("guarded", self.bash("kit_host_guarded && echo guarded", clean_env).stdout)

    def test_dead_peer_refuses_before_local_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = """
                kit_host_guarded() { return 1; }
                kit_peer() { return 255; }
                bash() { touch "$KIT_OUT/local-launched"; }
                p0=(local)
                p1=(peer)
                kit_pair_arm "$KIT_OUT/arm" 20 READY p1 p0
            """
            result = self.bash(script, {"KIT_OUT": tmp, "KIT_PEER_WAIT": "2"})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ABORT peer exited or never became ready", result.stderr)
            self.assertFalse((Path(tmp) / "local-launched").exists())
            for rank in (0, 1):
                receipt_path = Path(tmp) / f"arm-r{rank}" / "receipt.json"
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                self.assertFalse(receipt["valid"])
                self.assertIn("peer exited or never became ready within the pair budget", receipt["invalid_reasons"])

    def test_cleanup_runs_only_after_receipts_are_archived(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, dest = Path(tmp) / "trial", Path(tmp) / "archive"
            write(out, "arm/receipt.json", "{}")
            env = {"KIT_RECEIPT_COPY_DIR": str(dest), "KIT_CLEANUP_PREFIX": "kit-", "KIT_CLEANUP_TTL_S": "3600"}
            r = self.bash(f"""
                stat() {{ printf 'ext2/ext3\\n'; }}
                kit_py() {{
                    if [[ $1 == abab.py ]]; then
                        echo summary
                    elif [[ $1 == host_preflight.py && $2 == clean ]]; then
                        [[ -f {str(dest / "trial/arm/receipt.json")!r} ]] || return 2
                        echo 'cleanup after archive'
                    fi
                }}
                kit_summary_done {str(out)!r}
            """, env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("cleanup after archive", r.stderr)
            self.assertTrue((out / ".done").is_file())

    def test_receipts_are_copied_to_the_durable_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "t1"
            write(out, "arm-a/receipt.json", "{}")
            write(out, "arm-a/stdout", "big")
            write(out, "arm-b-r1/preflight.json", "{}")
            write(out, "summary.txt", "ok")
            dest = Path(tmp) / "keep"
            r = self.bash(f"kit_copy_receipts {str(out)!r}", {"KIT_RECEIPT_COPY_DIR": str(dest)})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((dest / "t1/arm-a/receipt.json").exists())
            self.assertTrue((dest / "t1/arm-b-r1/preflight.json").exists())
            self.assertTrue((dest / "t1/summary.txt").exists())
            self.assertFalse((dest / "t1/arm-a/stdout").exists())


if __name__ == "__main__":
    unittest.main()
