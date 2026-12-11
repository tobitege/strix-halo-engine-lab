# Shared slot bookkeeping (strix/session/slot_book.hpp) and the packed cohort's per-lane MTP drafts
# (strix/serve/slot_mtp_drafts.hpp) over a fake slot engine: each lane's drafts, in the round or alone, equal a lone
# chain fed the lane's committed rows, whatever shares the packed forward.
strix_servespec_host_test(NAME strix-slot-mtp-drafts-tests
    SOURCES tests/slot_mtp_drafts_tests.cpp
    LIBS strix_serve)
# PackedSlotCohort prompt passes of their own (set_prompt_passes): wider lone prompt passes, the verify row limit kept.
strix_servespec_host_test(NAME strix-packed-prompt-passes-tests
    SOURCES tests/packed_prompt_passes_tests.cpp
    LIBS strix_serve)
# Row map of a multi-slot batch (strix/session/slot_row_map.hpp): one-launch slot-walking kernels.
strix_servespec_host_test(NAME strix-slot-row-map-tests SOURCES tests/slot_row_map_tests.cpp)
