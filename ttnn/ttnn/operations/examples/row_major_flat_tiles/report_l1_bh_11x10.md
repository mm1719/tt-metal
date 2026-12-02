# row_major_flat_tiles — l1_sharded reduce (x - mean_row), tilize_untilize vs flat_tiles

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10  clock=1350 MHz  N=3 (median)  kernel-iters=1 (per-launch latency)

HEIGHT_SHARDED L1 ROW_MAJOR bf16 [H, W] in and out, S sticks per Tensix core, H / S Tensix cores. Baseline: stage each shard into 32-stick tile-rows (zero rows past S, zero columns past W), tilize, REDUCE_ROW mean, subtract, untilize, copy back. Lever: flat tiles in the mode W picks.

| H | W | S | Tensix cores | flat mode | tilize_untilize ns | flat_tiles ns | speedup |
|---:|---:|---:|---:|---|---:|---:|---:|
| 32 | 4096 | 1 | 32 | whole | 18741 | 1225 | 15.30x |
| 64 | 8192 | 1 | 64 | whole | 32874 | 1362 | 24.14x |
| 256 | 4096 | 4 | 64 | whole | 18969 | 2524 | 7.52x |
| 512 | 2048 | 8 | 64 | whole | 12145 | 2969 | 4.09x |
| 2048 | 2048 | 32 | 64 | whole | 13446 | 9204 | 1.46x |
| 8192 | 1024 | 128 | 64 | whole | 21632 | 19398 | 1.12x |
| 8192 | 8 | 128 | 64 | narrow | 6067 | 6622 | 0.92x |
| 32768 | 8 | 512 | 64 | narrow | 18581 | 7071 | 2.63x |
| 65536 | 8 | 1024 | 64 | narrow | 35312 | 7688 | 4.59x |
| 4096 | 16 | 64 | 64 | narrow | 3900 | 11448 | 0.34x |
| 8192 | 16 | 128 | 64 | narrow | 6019 | 11596 | 0.52x |
| 32768 | 16 | 512 | 64 | narrow | 18572 | 12509 | 1.48x |
| 131072 | 16 | 2048 | 64 | narrow | 68919 | 16361 | 4.21x |
| 64 | 544 | 1 | 64 | padded | 5224 | 1328 | 3.93x |
| 256 | 544 | 4 | 64 | padded | 5333 | 2213 | 2.41x |
| 512 | 544 | 8 | 64 | padded | 5491 | 3384 | 1.62x |
| 1024 | 544 | 16 | 64 | padded | 5757 | 5759 | 1.00x |
| 2048 | 544 | 32 | 64 | padded | 6247 | 10464 | 0.60x |
| 64 | 1056 | 1 | 64 | padded | 7580 | 1598 | 4.74x |
| 512 | 1056 | 8 | 64 | padded | 7855 | 5429 | 1.45x |
| 2048 | 1056 | 32 | 64 | padded | 8681 | 14027 | 0.62x |
| 64 | 96 | 1 | 64 | padded | 2250 | 1293 | 1.74x |
| 512 | 96 | 8 | 64 | padded | 2362 | 3368 | 0.70x |
| 2048 | 96 | 32 | 64 | padded | 3119 | 10481 | 0.30x |
