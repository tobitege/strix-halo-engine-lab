"""Host check for the scalar capture and eager status-clear ownership."""

from pathlib import Path
import re
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "src"


class ScalarStepPrologue(unittest.TestCase):
    def test_graph_records_the_append_prologue_once(self):
        programs = (SOURCE / "serve/resident_forward_programs.hpp").read_text(encoding="utf-8")
        scalar = programs.split("bool try_step_graph(", 1)[1].split("bool abandon_capture()", 1)[0]
        capture = scalar.split("model_.prepare_route(", 1)[1].split("step_replayed_ = true;", 1)[0]
        self.assertNotIn("model_.clear_flags()", capture)
        self.assertRegex(capture, r"\{chunk\.first_position, \*step_token_\},\s*work,\s*capture_upload")

        decoder = (SOURCE / "serve/resident_decoder_impl.hpp").read_text(encoding="utf-8")
        embed = decoder.split("::embed(std::span<const unsigned>", 1)[1]
        self.assertIn("backend_.start_chunk(rows, kind, decode_cohort_width);", embed.split("bool staged_ids", 1)[0])
        self.assertRegex(decoder, r"embed\(ids, embeddings, rows, kind, 0U, position\)")

        binding = (SOURCE / "inkling2/inkling2_mini_forward_backend.hpp").read_text(encoding="utf-8")
        start = binding.split("void start_chunk(", 1)[1].split("void prepare_route(", 1)[0]
        self.assertEqual(len(re.findall(r"\bclear_flags\(\)", start)), 1)

    def test_eager_declines_clear_status_before_checkpoint_work(self):
        programs = (SOURCE / "serve/resident_forward_programs.hpp").read_text(encoding="utf-8")
        scalar = programs.split("bool try_step_graph(", 1)[1].split("bool abandon_capture()", 1)[0]
        pre_graph = scalar.split("model_.prepare_route(", 1)[0]
        after_graph = scalar.split("step_replayed_ = true;", 1)[1]
        self.assertRegex(pre_graph, r"if \(!step_token_\)\s*\{\s*model_\.clear_flags\(\);\s*return false;")
        self.assertRegex(after_graph, r"model_\.clear_flags\(\);\s*return false;")


if __name__ == "__main__":
    unittest.main()
