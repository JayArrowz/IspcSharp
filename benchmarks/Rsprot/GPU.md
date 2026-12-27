# Dense GPU control

This control keeps the original visibility kernels and changes the submission path. Both stages now use one synchronous command list with pooled staging and a partial readback. Auto measures each stage independently during warm-up.

2,000 players and 10,000 NPCs on Ryzen 9 5900X and RTX 3080. Two JVMs per configuration, 192 warm-up ticks and 64 measured ticks each, reversing the order on the second run. The pre/post packet, list and radius captures matched stock RSProt. All timed payload sizes matched. [Timings](results/gpu/results.csv), [choices](results/gpu/selection.csv), [compilation](results/gpu/compilation.csv) and [density](results/gpu/density.csv).

Run `./compare.sh --gpu --cpus 4,1,2,3 --workers 1 4` using the [benchmark prerequisites](README.md#reproduce).

## Single thread

Times are median / p95 in milliseconds. Ratios compare medians.

| Workload | Stage | Stock | SIMD | GPU | Auto | GPU vs SIMD | SIMD vs stock | GPU vs stock | Auto vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 77.642 / 82.273 | 21.941 / 24.123 | 23.564 / 28.207 | 20.901 / 21.880 | 0.93× | 3.54× | 3.29× | 3.71× |
| Packed | NPCs | 30.122 / 31.298 | 3.337 / 3.793 | 4.018 / 6.100 | 3.293 / 3.539 | 0.83× | 9.03× | 7.50× | 9.15× |
| Packed | Combined | 107.795 / 112.870 | 25.250 / 28.120 | 27.734 / 33.829 | 24.148 / 25.378 | 0.91× | 4.27× | 3.89× | 4.46× |
| Resize | Players | 104.416 / 110.301 | 34.600 / 37.077 | 33.617 / 36.359 | 34.180 / 38.531 | 1.03× | 3.02× | 3.11× | 3.05× |
| Resize | NPCs | 34.663 / 35.656 | 4.541 / 4.865 | 5.139 / 6.749 | 4.491 / 5.106 | 0.88× | 7.63× | 6.75× | 7.72× |
| Resize | Combined | 139.091 / 145.917 | 39.168 / 41.768 | 38.775 / 42.599 | 38.648 / 43.549 | 1.01× | 3.55× | 3.59× | 3.60× |
| Mixed | Players | 40.294 / 40.915 | 4.061 / 4.480 | 4.526 / 6.141 | 4.338 / 5.143 | 0.90× | 9.92× | 8.90× | 9.29× |
| Mixed | NPCs | 20.660 / 21.245 | 3.121 / 3.396 | 3.740 / 4.855 | 3.065 / 3.983 | 0.83× | 6.62× | 5.52× | 6.74× |
| Mixed | Combined | 60.964 / 62.465 | 7.191 / 7.897 | 8.279 / 10.905 | 7.389 / 8.962 | 0.87× | 8.48× | 7.36× | 8.25× |
| Churn | Players | 69.637 / 75.550 | 14.237 / 14.927 | 13.834 / 16.500 | 14.111 / 18.204 | 1.03× | 4.89× | 5.03× | 4.93× |
| Churn | NPCs | 47.869 / 51.515 | 11.279 / 12.086 | 12.102 / 14.679 | 11.761 / 14.011 | 0.93× | 4.24× | 3.96× | 4.07× |
| Churn | Combined | 118.805 / 127.065 | 25.529 / 27.085 | 26.068 / 31.239 | 25.978 / 31.292 | 0.98× | 4.65× | 4.56× | 4.57× |

## Parallel (4 workers)

Times are median / p95 in milliseconds. Ratios compare medians.

| Workload | Stage | Stock | SIMD | GPU | Auto | GPU vs SIMD | SIMD vs stock | GPU vs stock | Auto vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 26.999 / 31.484 | 8.753 / 10.384 | 9.714 / 12.795 | 8.259 / 13.407 | 0.90× | 3.08× | 2.78× | 3.27× |
| Packed | NPCs | 8.370 / 11.432 | 2.529 / 3.257 | 3.560 / 5.482 | 2.546 / 4.082 | 0.71× | 3.31× | 2.35× | 3.29× |
| Packed | Combined | 35.478 / 41.406 | 11.389 / 13.177 | 13.470 / 17.648 | 10.861 / 17.090 | 0.85× | 3.12× | 2.63× | 3.27× |
| Resize | Players | 32.859 / 40.257 | 12.080 / 17.712 | 12.441 / 17.151 | 11.747 / 17.486 | 0.97× | 2.72× | 2.64× | 2.80× |
| Resize | NPCs | 9.686 / 14.516 | 3.196 / 4.804 | 4.001 / 5.815 | 3.138 / 4.562 | 0.80× | 3.03× | 2.42× | 3.09× |
| Resize | Combined | 42.736 / 54.047 | 15.258 / 21.430 | 16.635 / 22.369 | 14.891 / 21.707 | 0.92× | 2.80× | 2.57× | 2.87× |
| Mixed | Players | 19.182 / 21.298 | 1.904 / 2.349 | 3.251 / 5.099 | 2.051 / 3.766 | 0.59× | 10.08× | 5.90× | 9.35× |
| Mixed | NPCs | 7.270 / 10.000 | 2.424 / 2.862 | 3.764 / 4.915 | 2.791 / 4.429 | 0.64× | 3.00× | 1.93× | 2.61× |
| Mixed | Combined | 26.509 / 30.422 | 4.351 / 4.895 | 7.129 / 9.707 | 4.871 / 8.332 | 0.61× | 6.09× | 3.72× | 5.44× |
| Churn | Players | 25.998 / 31.056 | 6.173 / 7.784 | 6.857 / 10.056 | 6.398 / 7.820 | 0.90× | 4.21× | 3.79× | 4.06× |
| Churn | NPCs | 14.968 / 18.847 | 7.395 / 9.430 | 9.078 / 12.266 | 6.986 / 8.947 | 0.81× | 2.02× | 1.65× | 2.14× |
| Churn | Combined | 41.056 / 49.510 | 13.465 / 17.592 | 15.949 / 20.699 | 13.423 / 16.476 | 0.84× | 3.05× | 2.57× | 3.06× |
