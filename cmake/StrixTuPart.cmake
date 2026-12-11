# Build time only: copy a source that compiles as several TUs (one per part macro) into the build tree.
# The copy starts with #line 1 "<source>", so diagnostics and __FILE__ name the real file.
# Usage: cmake -DIN=<source> -DOUT=<copy> -P StrixTuPart.cmake
file(READ "${IN}" strix_tu_part_body)
file(WRITE "${OUT}.tmp" "#line 1 \"${IN}\"\n${strix_tu_part_body}")
file(COPY_FILE "${OUT}.tmp" "${OUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUT}.tmp")
