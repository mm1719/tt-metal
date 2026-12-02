# retile_face_regroup — via_row_major vs face_rows vs runs

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10  clock=1350 MHz  N=3 (median)  kernel-iters=1 (per-launch latency)

Interleaved DRAM bf16 TILE [H, W] with [th_in, 32] tiles in, [th_out, 32] tiles out. Units of max(th_in, th_out) rows x CW tile-columns over min(units, grid) Tensix cores, identical for all variants.

| H | W | th_in -> th_out | Tensix cores | via_row_major ns | face_rows ns | runs ns | runs vs via_row_major |
|---:|---:|---|---:|---:|---:|---:|---:|
| 32 | 64 | 16 -> 32 | 1 | 4114 | 4104 | 1120 | 3.67x |
| 32 | 64 | 32 -> 16 | 1 | 4312 | 3610 | 1089 | 3.96x |
| 32 | 64 | 1 -> 32 | 1 | 5828 | 5405 | 5414 | 1.08x |
| 32 | 64 | 32 -> 1 | 1 | 7895 | 5713 | 5697 | 1.39x |
| 32 | 64 | 8 -> 4 | 4 | 1981 | 1582 | 1144 | 1.73x |
| 32 | 256 | 16 -> 32 | 1 | 12042 | 14113 | 2199 | 5.48x |
| 32 | 256 | 32 -> 16 | 1 | 12859 | 11825 | 2067 | 6.22x |
| 128 | 512 | 16 -> 32 | 8 | 12270 | 14301 | 2394 | 5.13x |
| 128 | 512 | 1 -> 32 | 8 | 18352 | 18863 | 18819 | 0.98x |
| 2048 | 2048 | 16 -> 32 | 110 | 69759 | 82387 | 40070 | 1.74x |
| 2048 | 2048 | 32 -> 16 | 110 | 68404 | 66851 | 39832 | 1.72x |
| 2048 | 2048 | 1 -> 32 | 110 | 271619 | 274193 | 275374 | 0.99x |
