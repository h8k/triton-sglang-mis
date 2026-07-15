# RunPod L40S US-TX-4 variance study — 2026-07-12

This study measured three successful ephemeral Pods after pinning Secure Cloud
on-demand placement to `US-TX-4` with minimum CPU, RAM, disk, and network
requirements. The three Pods landed on two unique physical GPUs.

- GPU: NVIDIA L40S, 46,068 MiB
- Driver: 580.126.20
- Observed state: P0, 350 W power limit, 2,520 MHz SM, 9,001 MHz memory
- Client: Triton HTTP binary, BF16-bits, 300 items/request
- Sample: 10 warmups and 100 measured requests per concurrency per Pod

## Throughput observations

| Concurrency | Minimum | Maximum | Mean | Population CV | Min-to-max range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10,873 | 11,091 | 10,956 | 0.88% | 2.01% |
| 2 | 12,619 | 13,248 | 13,020 | 2.18% | 4.99% |
| 4 | 24,375 | 25,256 | 24,774 | 1.47% | 3.62% |
| 8 | 35,947 | 37,179 | 36,485 | 1.41% | 3.43% |

Throughput is expressed in items/second. Before placement pinning, the two
comparable concurrency-1 observations spanned 10,406 to 11,087 items/second,
a 6.54% min-to-max range. The pinned sample reduced that observed range to
2.01%, though the sample remains small.

## Availability trade-off

The three runs all succeeded. Runs #19 and #20 passed on their first Pod.
Run #21 rejected two infrastructure attempts with retryable exit status 75 and
passed on attempt 3. Across the study there were five Pod allocations, three
successful test environments, and two infrastructure failures. The stricter
placement envelope improved measured performance consistency but did not
eliminate host reliability variance; fresh-Pod retry remains necessary.
