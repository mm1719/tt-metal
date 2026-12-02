# width_split — Layout::ROW_MAJOR → TILE conversion, no combine: k column groups per tile-row

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10  clock=1350 MHz  N=3 (median)  kernel-iters=1 (per-launch latency)

Interleaved DRAM ROW_MAJOR bf16 [32 R_t, W] in, interleaved DRAM TILE out. k = 1: whole tile-rows per Tensix core; k > 1: each tile-row split into k column groups (pieces of 2W/k bytes per stick). ns per k (helper defaults); best = fastest k and its speedup over k = 1. trim = the tilize helper with NoReconfigure + InitOnly (no reconfig after compute_kernel_hw_startup, no trailing uninit), re-measured interleaved against the default at k = 1 and at the best k.

| R_t | W | stick B | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 | best k | trim at k=1: default -> trimmed ns | trim at best k | k=1 default -> best k trimmed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| 1 | 64 | 128 | 1804 | 1773 |  |  |  |  |  | k=2 (1.02x, 64 B pieces, 2 Tensix cores) | 1812 -> 1828 (0.99x) | 1752 -> 1766 (0.99x) | 1.03x |
| 1 | 128 | 256 | 1927 | 1850 | 1744 |  |  |  |  | k=4 (1.10x, 64 B pieces, 4 Tensix cores) | 1910 -> 1961 (0.97x) | 1762 -> 1724 (1.02x) | 1.11x |
| 1 | 256 | 512 | 2216 | 1973 | 1881 | 1808 |  |  |  | k=8 (1.23x, 64 B pieces, 8 Tensix cores) | 2129 -> 2130 (1.00x) | 1783 -> 1804 (0.99x) | 1.18x |
| 1 | 512 | 1024 | 2552 | 2174 | 1984 | 1921 | 1914 |  |  | k=16 (1.33x, 64 B pieces, 16 Tensix cores) | 2561 -> 2546 (1.01x) | 1918 -> 1921 (1.00x) | 1.33x |
| 1 | 2048 | 4096 | 4691 | 3462 | 2652 | 2379 | 2244 | 2711 | 4393 | k=16 (2.09x, 256 B pieces, 16 Tensix cores) | 4704 -> 4702 (1.00x) | 2245 -> 2264 (0.99x) | 2.08x |
| 1 | 8192 | 16384 | 12168 | 7272 | 4804 | 4716 | 4221 | 4568 | 5213 | k=16 (2.88x, 1024 B pieces, 16 Tensix cores) | 12241 -> 12204 (1.00x) | 4133 -> 4208 (0.98x) | 2.91x |
| 2 | 64 | 128 | 1820 | 1766 |  |  |  |  |  | k=2 (1.03x, 64 B pieces, 4 Tensix cores) | 1850 -> 1819 (1.02x) | 1794 -> 1767 (1.02x) | 1.05x |
| 2 | 128 | 256 | 1948 | 1832 | 1839 |  |  |  |  | k=2 (1.06x, 128 B pieces, 4 Tensix cores) | 1932 -> 1944 (0.99x) | 1881 -> 1884 (1.00x) | 1.03x |
| 2 | 256 | 512 | 2150 | 2003 | 1911 | 1942 |  |  |  | k=4 (1.13x, 128 B pieces, 8 Tensix cores) | 2144 -> 2156 (0.99x) | 1887 -> 1906 (0.99x) | 1.12x |
| 2 | 1024 | 2048 | 3440 | 2630 | 2365 | 2256 | 2698 | 4379 |  | k=8 (1.52x, 256 B pieces, 16 Tensix cores) | 3437 -> 3467 (0.99x) | 2224 -> 2250 (0.99x) | 1.53x |
| 4 | 64 | 128 | 1827 | 1822 |  |  |  |  |  | k=2 (1.00x, 64 B pieces, 8 Tensix cores) | 1816 -> 1833 (0.99x) | 1797 -> 1796 (1.00x) | 1.01x |
| 4 | 256 | 512 | 2232 | 2067 | 2028 | 2624 |  |  |  | k=4 (1.10x, 128 B pieces, 16 Tensix cores) | 2215 -> 2204 (1.00x) | 2025 -> 2019 (1.00x) | 1.10x |
| 4 | 2048 | 4096 | 4841 | 4581 | 4213 | 4589 | 5261 |  |  | k=4 (1.15x, 1024 B pieces, 16 Tensix cores) | 4819 -> 4834 (1.00x) | 4168 -> 4133 (1.01x) | 1.17x |
| 16 | 128 | 256 | 2263 | 2725 | 4336 |  |  |  |  | k=1 (1.00x, 256 B pieces, 16 Tensix cores) | 2231 -> 2226 (1.00x) | 2304 -> 2250 (1.02x) | 0.99x |
| 16 | 512 | 1024 | 4176 | 4527 | 5419 |  |  |  |  | k=1 (1.00x, 1024 B pieces, 16 Tensix cores) | 4103 -> 4187 (0.98x) | 4210 -> 4124 (1.02x) | 0.99x |
| 16 | 2048 | 4096 | 11619 | 12099 | 11007 |  |  |  |  | k=4 (1.06x, 1024 B pieces, 64 Tensix cores) | 11873 -> 11678 (1.02x) | 11053 -> 10845 (1.02x) | 1.09x |
| 47 | 256 | 512 | 5396 | 7350 |  |  |  |  |  | k=1 (1.00x, 512 B pieces, 47 Tensix cores) | 5596 -> 5639 (0.99x) | 5421 -> 5687 (0.95x) | 0.98x |
| 64 | 256 | 512 | 6876 |  |  |  |  |  |  | k=1 (1.00x, 512 B pieces, 64 Tensix cores) | 6713 -> 6893 (0.97x) | 6956 -> 6839 (1.02x) | 0.98x |
| 64 | 2048 | 4096 | 41363 |  |  |  |  |  |  | k=1 (1.00x, 4096 B pieces, 64 Tensix cores) | 41196 -> 41343 (1.00x) | 40887 -> 41541 (0.98x) | 0.99x |
