"""Tests of the CI helpers: change classification (ci_changes.py) and unittest sharding (unittest_shard.py)."""
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ci_changes  # noqa: E402
import unittest_shard  # noqa: E402


def never(_path):
    return False


def always(_path):
    return True


class Classify(unittest.TestCase):
    def check(self, paths, code, hip, grep=never):
        self.assertEqual(ci_changes.classify(paths, grep), {'code': code, 'hip': hip}, paths)

    def test_empty_or_unknown_runs_everything(self):
        self.check([], True, True)

    def test_docs_only_skips_builds(self):
        self.check(['README.md', 'docs/models/x.md', 'docs/media/a.png', 'LICENSE'], False, False)

    def test_doc_read_by_a_test_runs_host_build(self):
        self.check(['docs/getting-started/engine-reference.md'], True, False, grep=always)

    def test_top_level_doc_is_not_grepped(self):
        self.check(['README.es.md'], False, False, grep=always)

    def test_one_code_path_turns_code_on(self):
        self.check(['docs/a.md', 'tools/ci/check_layering.py'], True, False)

    def test_hip_inputs(self):
        for path in ('src/core/x.cpp', 'include/strix/a.hpp', 'CMakeLists.txt', 'cmake/StrixDevice.cmake',
                     'src/hip_shared_expert_launcher.hip', 'tests/hip_launcher_tests.cpp',
                     'lab/uma_residency/hip_residency.hip', '.github/workflows/ci.yml', 'apps/x.cpp',
                     'data/devices/profiles.toml'):
            self.check([path], True, True)

    def test_non_hip_paths(self):
        for path in ('src/cuda/qwen/a.cu', 'include/strix/k.cuh', 'src/cuda/host.cpp', 'tests/cuda/t.cpp',
                     'tools/strix-gate/x.py', 'scripts/bench/a.sh', 'tests/serve_cycles_tests.py',
                     'lab/transport/tcp.cpp', '.github/workflows/other.yml'):
            self.check([path], True, False)

    def test_codegen_and_scratch_contract_changes_run_hip_ci(self):
        for path in ('tools/gen_q8_rows_vopd.py', 'tools/gen_ds41_qk_asm.py', 'tools/ci/check_generated_asm.py',
                     'tools/check_kernel_scratch.py', 'tools/kernel_scratch_allowance.txt',
                     'tools/kernel_scratch_known.txt', 'tools/kernel_scratch_known_models.txt',
                     'tools/kernel_scratch_targets.txt'):
            self.check([path], True, True)


class Shard(unittest.TestCase):
    class Fake:
        def __init__(self, name):
            self.name = name

        def id(self):
            return self.name

    def test_shards_partition_every_test_once(self):
        tests = [self.Fake(f't{k:02d}') for k in range(37)]
        for count in (1, 2, 5, 8, 40):
            seen = []
            for index in range(count):
                seen += [t.id() for t in unittest_shard.shard(list(reversed(tests)), index, count)]
            self.assertEqual(sorted(seen), sorted(t.id() for t in tests), count)

    def test_shard_is_order_independent(self):
        tests = [self.Fake(n) for n in ('b', 'a', 'd', 'c')]
        self.assertEqual([t.id() for t in unittest_shard.shard(tests, 1, 2)], ['b', 'd'])

    def test_bad_arguments(self):
        self.assertEqual(unittest_shard.main(['x', 'm', '2', '2']), 2)
        self.assertEqual(unittest_shard.main(['x', 'm']), 2)


class Scratch(unittest.TestCase):
    def test_allowance_requires_decoded_kernel_metadata(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        script = root / 'tools/check_kernel_scratch.py'
        allowance = root / 'tools/kernel_scratch_allowance.txt'
        for name, expected in (('README.md', 2), ('lab/cross_compile/out/probe.gfx1151.hsaco', 0)):
            with self.subTest(artifact=name):
                result = subprocess.run([sys.executable, '-I', '-B', str(script), '--quiet',
                                         '--allowance', str(allowance), str(root / name)],
                                        capture_output=True, text=True, timeout=15, check=False)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_missing_metadata_still_writes_csv_and_summary(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, summary = pathlib.Path(tmp) / 'k.csv', pathlib.Path(tmp) / 'summary.md'
            result = subprocess.run([sys.executable, '-I', '-B', str(root / 'tools/check_kernel_scratch.py'), '--quiet',
                                     '--allowance', str(root / 'tools/kernel_scratch_allowance.txt'),
                                     '--known', str(root / 'tools/kernel_scratch_known.txt'),
                                     '--csv', str(csv_path), '--summary', str(summary), str(root / 'README.md')],
                                    capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertTrue(csv_path.read_text(encoding='utf-8').startswith('name,private,'))
            self.assertIn('no AMDGPU kernel metadata', summary.read_text(encoding='utf-8'))

    def test_target_manifest_names_built_cmake_targets(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root / 'tools'))
        try:
            import check_kernel_scratch as scratch
        finally:
            sys.path.pop(0)
        manifest = scratch.load_targets(root / 'tools/kernel_scratch_targets.txt')
        targets = [target for target, _, _ in manifest]
        # The binaries the check covered before the manifest stay blocking.
        for legacy in scratch.LEGACY_TARGETS:
            self.assertIn((legacy, 'qwen', 'blocking'), manifest)
        families = {family for _, family, _ in manifest}
        self.assertGreater(len(families), 3, families)  # more than the Qwen binaries: sibling model families
        self.assertIn('inkling2', families)
        cmake = (root / 'CMakeLists.txt').read_text(encoding='utf-8')
        cmake += ''.join(path.read_text(encoding='utf-8') for path in sorted((root / 'cmake').glob('*.cmake')))
        workflow = (root / '.github/workflows/ci.yml').read_text(encoding='utf-8')
        job = workflow[workflow.index('  hip-offline-build:'):]
        build = job[:job.index('- name: Kernel scratch budget')]
        check = job[job.index('- name: Kernel scratch budget'):]
        for target, _, mode in manifest:
            with self.subTest(target=target):
                # Defined as a CMake target, and built by the job before its scratch step reads the tree.
                self.assertTrue(re.search(r'add_(executable|library)\(\s*%s[\s)]' % re.escape(target), cmake),
                                'not a CMake target')
                if mode == 'blocking':
                    self.assertTrue(re.search(r'\s%s\s' % re.escape(target), build), 'the job does not build it')
        self.assertIn('--targets tools/kernel_scratch_targets.txt --tree "$tree"', check)
        self.assertIn('--known tools/kernel_scratch_known.txt --known tools/kernel_scratch_known_models.txt', check)
        # The two lists are one list: no kernel in both, and together they parse.
        both = scratch.load_known_files([root / 'tools/kernel_scratch_known.txt',
                                         root / 'tools/kernel_scratch_known_models.txt'])
        self.assertGreaterEqual(len(both), len(scratch.load_known(root / 'tools/kernel_scratch_known.txt')))
        self.assertNotIn('"$tree/strix-hip-decode-token"', check)  # the manifest is the one list
        self.assertEqual(len(targets), len(set(targets)))

    def test_self_test_covers_the_manifest_check(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        result = subprocess.run([sys.executable, '-I', '-B', str(root / 'tools/check_kernel_scratch.py'), '--self-test'],
                                capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('target manifest and multi-model check', result.stdout)

    def test_known_list_parses_and_may_only_shrink(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root / 'tools'))
        try:
            import check_kernel_scratch as scratch
        finally:
            sys.path.pop(0)
        known = scratch.load_known(root / 'tools/kernel_scratch_known.txt')
        self.assertGreater(len(known), 0)
        self.assertEqual(scratch.known_growth(known, known), [])

    def test_known_rename_line_is_growth_only_against_the_old_base(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root / 'tools'))
        try:
            import check_kernel_scratch as scratch
        finally:
            sys.path.pop(0)
        base = scratch.parse_known(['k_old private=16 vgpr_spill=2 sgpr_spill=0'])
        renamed = scratch.parse_known(['k_new private=16 vgpr_spill=2 sgpr_spill=0 from=k_old'])
        self.assertEqual(scratch.known_growth(renamed, base), [])
        # A list that already carries the rename line, compared with itself, shows no growth.
        self.assertEqual(scratch.known_growth(renamed, renamed), [])
        # Real growth still fails: a raised value on the committed rename line, a raise during the rename,
        # a new name, and a rename line whose from= differs from the base's.
        raised = scratch.parse_known(['k_new private=32 vgpr_spill=2 sgpr_spill=0 from=k_old'])
        self.assertEqual(len(scratch.known_growth(raised, renamed)), 1)
        self.assertEqual(len(scratch.known_growth(raised, base)), 1)
        grown = scratch.parse_known(['k_new private=16 vgpr_spill=2 sgpr_spill=0 from=k_old',
                                     'k_other private=8 vgpr_spill=0 sgpr_spill=0'])
        self.assertEqual(len(scratch.known_growth(grown, renamed)), 1)
        moved = scratch.parse_known(['k_new private=16 vgpr_spill=2 sgpr_spill=0 from=k_gone'])
        self.assertEqual(len(scratch.known_growth(moved, renamed)), 1)


if __name__ == '__main__':
    unittest.main()
