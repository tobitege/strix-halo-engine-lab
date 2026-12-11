import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from check_profile_receipts import check_doc_links
from check_promotion_manifest import (
    DESIGNATED_PROMOTION, GATE_FIELDS, LITERAL, check_lossy_builtins, header, seal, validate,
    validate_legacy_limits, validate_sources,
)


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.draft = {
            "id": "fixture-prefill", "source": "include/strix/profiles/fixture.hpp",
            "tier": "fast", "phase": "prefill", "device": "gfx1151", "lever": "rows",
            "value": "512", "identity": "v2", "contexts": [1024, 2048], "lanes": [1, 2], "noise": 0.02,
            "revision": "a" * 40,
            "reference": "ladder-arm/v4;exec/v1 backend=hip device=gfx1151|Device A|cu40|mem64|clk1000|hip7|drv7 "
            "prompt=1024 context=8192 lanes=1 chunk=512 prefill_rows=512 decode_rows=1 verify_rows=0 generated=64 "
            f"settings=pack={'b' * 64}|route=cli|ranks=1;other={{v1}},rows=64{{v1}};candidate=rows=512{{v2}};tier=fast",
        }
        self.proof = dict.fromkeys(GATE_FIELDS, "b" * 64)
        self.gate = {"schema": "strix-fast-gate-v2/v1", "pooled": {"state": "PASS", "pass": True,
                     "frozen_qualification": {"sha256": self.proof["plan_sha256"]}},
                     "promotion": {"schema": "strix-gate-promotion/v1", "prompt_lengths": [1024, 2048], **self.proof}}
        self.timing = {"schema": "strix-profile-abba/v1", "candidate_pack_sha256": "b" * 64,
                       "binary_sha256": "b" * 64, "reference_config_sha256": "b" * 64,
                       "candidate_config_sha256": "b" * 64, "reference": self.draft["reference"], "revision": "a" * 40,
                       "samples": [{"prompt": p, "lanes": lanes, "abba_ms": [100, 80, 85, 101]}
                                   for p in (1024, 2048) for lanes in (1, 2)]}

    def test_seals_and_renders_a_measured_row(self):
        with tempfile.TemporaryDirectory() as d:
            gate, timing = (Path(d) / path for path in ("gate.json", "timing.json"))
            timing.write_text(json.dumps(self.timing))
            gate.write_text(json.dumps(self.gate))
            entry = seal(self.draft, gate, timing)
            self.assertIn('.promotion = id', header([entry]))
            validate_sources([entry], {entry["id"]: entry["source"]}, {}, {})
            with self.assertRaisesRegex(ValueError, "bindings"):
                validate_sources([entry], {}, {}, {})
            for field in ("promotion", "pooled"):
                with self.subTest(field=field):
                    changed = {**self.gate, field: {}}
                    gate.write_text(json.dumps(changed))
                    with self.assertRaisesRegex(ValueError, "promotion PASS"):
                        seal(self.draft, gate, timing)
            for field, value in (("reference", "wrong"), ("binary_sha256", "c" * 64),
                                 ("candidate_config_sha256", "c" * 64)):
                with self.subTest(field=field):
                    gate.write_text(json.dumps(self.gate))
                    timing.write_text(json.dumps({**self.timing, field: value}))
                    with self.assertRaisesRegex(ValueError, "timing capture differs"):
                        seal(self.draft, gate, timing)

    def entry(self, **fields):
        return {**self.draft, "gate": {**self.proof, "prompt_lengths": [1024, 2048], "receipt_sha256": "c" * 64},
                "timing": {"samples": copy.deepcopy(self.timing["samples"]), "receipt_sha256": "d" * 64,
                           "binary_sha256": self.timing["binary_sha256"]}, **fields}

    def test_rejects_poor_coverage_and_scope(self):
        entry = self.entry()
        self.assertGreater(validate(entry), 1.02)
        for old, new, error in (("|ranks=1", "", "rank count"), ("|cu40", "", "full device"),
                                ("candidate=rows=512{v2}", "candidate=rows=512{v1}", "candidate"),
                                ("pack=" + "b" * 64, "pack=" + "a" * 64, "gate pack")):
            with self.subTest(old=old):
                with self.assertRaisesRegex(ValueError, error):
                    validate({**entry, "reference": entry["reference"].replace(old, new)})
        for samples in (entry["timing"]["samples"][:-1], [{**s, "abba_ms": [1, 1, 1, 1]} for s in self.timing["samples"]]):
            broken = copy.deepcopy(entry)
            broken["timing"]["samples"] = samples
            with self.assertRaisesRegex(ValueError, "gain beyond noise"):
                validate(broken)
        with self.assertRaisesRegex(ValueError, "new incumbent receipt"):
            validate_sources([], {}, {"fixture": {"incumbent": 1}}, {})

    def test_named_device_class_matches_product_words(self):
        with tempfile.TemporaryDirectory() as d:
            gate, timing = (Path(d) / path for path in ("gate.json", "timing.json"))
            gate.write_text(json.dumps(self.gate))
            timing.write_text(json.dumps(self.timing))
            entry = seal(self.draft, gate, timing)
        for device, product, matches in (
            ("gfx1151/Device-A", "Device A", True),
            ("gfx1151/Device-A", "AMD Device A Graphics", True),
            ("gfx1151/Device-A", "Device AB", False),
            ("gfx1151/Device-B", "Device A", False),
            ("gfx1151/", "Device A", False),
            ("gfx1200/Device-A", "Device A", False),
        ):
            with self.subTest(device=device, product=product):
                reference = self.draft["reference"].replace("|Device A|", f"|{product}|")
                named = {**entry, "device": device, "reference": reference}
                if matches:
                    self.assertGreater(validate(named), 1.02)
                else:
                    with self.assertRaisesRegex(ValueError, "device class|full device"):
                        validate(named)

    def test_literal_rule_reads_designated_initializers_only(self):
        self.assertTrue(DESIGNATED_PROMOTION.search('LadderRow{.phase = p, .promotion = id}'))
        self.assertTrue(DESIGNATED_PROMOTION.search("{\n    .promotion = name,"))
        for assignment in ("regime.promotion = promotion_scope(wanted, d, m, r, 1U);", "o.promotion = scope;",
                           "rows[0].promotion = x;", "make().promotion = x;", "if (a.promotion == b) {}"):
            self.assertIsNone(DESIGNATED_PROMOTION.search(assignment), assignment)

    def test_lossy_builtin_guard(self):
        inkling = "include/strix/profiles/inkling2_mini.hpp"
        row = '{.name = kMiniServedCliRoute, .value = {}, .builtin = "1", .kind = profile::Kind::bit_changing}'
        check_lossy_builtins(inkling, row)
        check_lossy_builtins("new.hpp", row.replace("bit_changing", "exact"))
        check_lossy_builtins("new.hpp", row.replace('"1"', '"0"'))
        source = f'// {row}\nconst auto example = R"sample({row})sample";'
        check_lossy_builtins("new.hpp", LITERAL.sub(lambda m: m[0] if m[0].startswith('"') else " ", source))
        for path, code in ((inkling, row + "," + row), ("new.hpp", row),
                           (inkling, row.replace("kMiniServedCliRoute", "different")),
                           ("new.hpp", '{"lever", "ENV", "", {}, "1", strix::profile::Kind::bit_changing}')):
            with self.subTest(path=path, code=code), self.assertRaisesRegex(ValueError, 'bit-changing builtin "1"'):
                check_lossy_builtins(path, code)

    def test_pair_table_receipt_links_include_prose_and_html_anchors(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            table = root / "include/strix/glm_pair_profile_table.hpp"
            table.parent.mkdir(parents=True)
            doc = root / "docs/example.md"
            doc.parent.mkdir()
            doc.write_text('<a id="fixture-receipt"></a>\n\n## Timing\n', encoding="utf-8")
            source = '// "docs/stale-comment.md"\n"Compare the arms in docs/example.md#fixture-receipt"'
            table.write_text(source, encoding="utf-8")
            with mock.patch("check_profile_receipts.ROOT", root), \
                    mock.patch("check_profile_receipts.PAIR_TABLES", (table.relative_to(root).as_posix(),)):
                check_doc_links()
                table.write_text(source.replace("#fixture-receipt", "#typo"), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "missing heading #typo"):
                    check_doc_links()

    def test_prompt_sized_capacity_requires_matching_prefill_fields(self):
        key = self.draft["reference"].replace("context=8192", "context=prompt").replace("prefill_rows=512", "prefill_rows=prompt")
        entry = self.entry(reference=key)
        self.assertGreater(validate(entry), 1.02)
        for field in ("context", "prefill_rows"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "both capacities"):
                validate({**entry, "reference": key.replace(f"{field}=prompt", f"{field}=1024")})
        with self.assertRaisesRegex(ValueError, "prefill band"):
            validate({**entry, "phase": "decode"})

    def test_request_sized_capacity_keeps_numeric_prefill_rows(self):
        key = self.draft["reference"].replace("context=8192", "context=request")
        entry = self.entry(reference=key)
        for phase in ("prefill", "decode"):
            reference = key if phase == "prefill" else key.replace("|ranks=1;", "|ranks=1|drafter=off;")
            with self.subTest(phase=phase):
                self.assertGreater(validate({**entry, "phase": phase, "reference": reference}), 1.02)
        with self.assertRaisesRegex(ValueError, "both capacities"):
            validate({**entry, "reference": key.replace("prefill_rows=512", "prefill_rows=prompt")})

    def test_request_sized_chunk_only_in_a_request_sized_decode_band(self):
        key = self.draft["reference"].replace("context=8192", "context=request").replace(
            "chunk=512 prefill_rows=512", "chunk=request prefill_rows=0")
        key = key.replace("|ranks=1;", "|ranks=1|drafter=off;")
        entry = self.entry(reference=key, phase="decode")
        self.assertGreater(validate(entry), 1.02)
        for bad in ({**entry, "phase": "prefill"}, {**entry, "reference": key.replace("context=request", "context=8192")},
                    {**entry, "reference": key.replace("prefill_rows=0", "prefill_rows=512")}):
            with self.subTest(bad=bad["phase"] + bad["reference"][60:120]), \
                    self.assertRaisesRegex(ValueError, "request-sized decode band"):
                validate(bad)

    def test_pre_scope_band_keeps_the_older_checks_until_resealed(self):
        old = self.entry()
        del old["gate"]["prompt_lengths"], old["timing"]["binary_sha256"]
        with self.assertRaisesRegex(ValueError, "v2 promotion evidence"):
            validate(old)
        with mock.patch("check_promotion_manifest.PRE_SCOPE_BANDS", frozenset({old["id"]})):
            self.assertGreater(validate(old), 1.02)
            with self.assertRaisesRegex(ValueError, "binary differs|requires paired"):
                validate({**old, "gate": {**old["gate"], "prompt_lengths": [1024, 2048]}})

    def test_gate_length_and_timed_binary_are_bound(self):
        for lengths in ([512], [1024], [1024, 2032], [1024, 2048, 4096]):
            entry = self.entry()
            entry["gate"]["prompt_lengths"] = lengths
            with self.subTest(lengths=lengths), self.assertRaisesRegex(ValueError, "held-out prompt lengths"):
                validate(entry)
        entry = self.entry()
        entry["timing"]["binary_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "binary differs"):
            validate(entry)

    def test_speculative_decode_uses_time_per_accepted_token(self):
        reference = self.draft["reference"]
        with self.assertRaisesRegex(ValueError, "requires drafter"):
            validate(self.entry(phase="decode"))
        reference = reference.replace("|ranks=1;", "|ranks=1|drafter=" + "d" * 64 + ";")
        entry = self.entry(phase="decode", reference=reference)
        with self.assertRaisesRegex(ValueError, "accepted tokens"):
            validate(entry)
        for sample in entry["timing"]["samples"]:
            sample["abba_accepted"] = [32, 16, 16, 32]
        with self.assertRaisesRegex(ValueError, "gain beyond noise"):
            validate(entry)
        for sample in entry["timing"]["samples"]:
            sample["abba_accepted"] = [32, 32, 32, 32]
        self.assertGreater(validate(entry), 1.02)

    def test_historical_allowances_only_shrink(self):
        validate_legacy_limits({"file": {"band": 1}}, {"file": {"band": 2}})
        with self.assertRaisesRegex(ValueError, "only shrink"):
            validate_legacy_limits({"file": {"band": 2}}, {"file": {"band": 1}})


if __name__ == "__main__":
    unittest.main()
