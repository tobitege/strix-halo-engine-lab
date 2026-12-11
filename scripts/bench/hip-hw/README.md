# gfx1151 hardware prototypes

Build the no-model benchmark with an installed ROCm SDK.

```sh
bash scripts/bench/hip-hw/run.sh build /tmp/strix-hip-hw
bash scripts/bench/hip-hw/run.sh smoke /tmp/strix-hip-hw
bash scripts/bench/hip-hw/run.sh timing /tmp/strix-hip-hw
```

Run the device commands on one quiet gfx1151. A GPU guard can wrap the last two
commands. The binary accepts `q4`, `copy` or `moe` to run one arm family.
Each family checks byte-for-byte output before timing. Keep all paired samples
and the device clocks. A failed identity check invalidates that family's timing.
The build prints kernel resource remarks and retains the GPU ISA for inspection.

- **Q4** compares the shared packed-ALU decoder against point-sampled RGBA32
  microtiles and a global-load control using the same expanded image. Each
  input uses its original q4_g64 scale and FP32 multiply. The image uses
  16 bytes per 16 weights versus 8 bytes of packed codes. Its setup time
  includes allocation and upload. This is an explicit shared operand source
  in the benchmark. A native BC4 resource and model binding need separate
  qualification.
- **Copy** compares one pinned H2D queue against two for independent tickets
  and checks ordered overlapping writes. `STRIX_HIP_WEIGHT_DUAL_COPY_QUEUE=1`
  admits the same candidate in the shared loader on gfx1151 with at least
  two advertised asynchronous engines. Device queue allocation alone cannot
  establish physical SDMA overlap. Inspect a copy trace before making that
  claim. The default uses a single copy queue.
- **MoE** compares a capacity grid with a capped grid whose CTAs consume
  stream-ordered device tile descriptors. It verifies active and inactive rows,
  zero and oversize counts, and failure status. The
  `STRIX_HIP_MOE_BOUNDED_GRID=1` option enables the same traversal for
  device-planned grouped BF16 launches on gfx1151. Each tile uses the same
  WMMA core and output location. The default launches the capacity grid.
