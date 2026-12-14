# The map: what is in each row

One row is one step of the plan in one direction. Under each row, the second level lists all operations of the step, in the order they run. All numbers are for one micro-batch on one chip, summed over the calls of the step.

The examples are from `fc1` backward in Hassan's profile of 8 December (job 15976116, old training code).

## Above the rows

| Field | Meaning | Example |
|---|---|---|
| Profile | path of the raw profile, for all details of an operation | /p/project1/training2661/jbara2/profiles/15976116/reports/2026_12_08_14_57_03/ops_perf_results_2026_12_08_14_57_03.csv |
| Cache misses | operations that were compiled again in the measured step | 0 |
| Clock | clock of each chip | chip 0: 1350 MHz |
| Roof of the matrix unit | measured limit of the chip for FLOPs | 105 TFLOP/s |
| Roof of data movement | measured limit of the chip for bytes read and written | 445 GB/s |
| Balance point | arithmetic intensity where the two roofs meet | 236 FLOP/byte |

## Main row: one step in one direction

| Field | Meaning | Example |
|---|---|---|
| Step | name of the plan entry | fc1 |
| Eq. | equation of the step on the math page | (9) |
| Direction | forward or backward | backward |
| Calls | how often the step runs in one micro-batch | 12 |
| Implementation | baseline, or the change file that claims the step | baseline |
| Time | measured time on the chip | 22.1 ms |
| Share | time divided by the time of the micro-batch | 10.0% |
| **Roofline** (the step as one ideal operation) | | |
| FLOPs | FLOPs of the step, from the math | 812 G |
| Bytes | inputs and outputs of the step, each counted once | 1.62 GB |
| Arithmetic intensity | FLOPs divided by Bytes | 503 FLOP/byte |
| Roof | above the balance point the matrix unit, below it data movement | matrix unit, 105 TFLOP/s |
| Speed | FLOPs or Bytes divided by Time, in the unit of the roof | 36.7 TFLOP/s |
| Reached | Speed divided by Roof | 35% |

## Second level: one operation of the step

The examples are from the matmul for $\partial \ell / \partial X$.

| Field | Meaning | Example |
|---|---|---|
| **What** | | |
| Operation | name of the operation, as the profile reports it | Matmul |
| Compute kernel files | code that runs on the math processors | mcast_tail_reservation.cpp; bmm_large_block_zm_fused_bias_activation_metal2.cpp |
| Data movement kernel files | code that reads and writes the data | mcast_tail_reservation.cpp; reader_bmm_tile_layout_in1_receiver_writer_padding_metal2.cpp; ... |
| Kernel folder | where these files are | ttnn/cpp/ttnn/operations/matmul/device/kernels |
| **Where the data lives** | | |
| Input shapes | one per input | 28672x1536; 1536x384 |
| Input dtypes | one per input | bf16; bf16 |
| Input memory | DRAM or SRAM, interleaved or sharded, one per input | DRAM interleaved; DRAM interleaved |
| Input size per core | size if the input were spread over all cores, against the free SRAM per core | 734 kB; 10 kB of 1460 kB |
| Output shape | | 28672x384 |
| Output dtype | | bf16 |
| Output memory | DRAM or SRAM, interleaved or sharded | DRAM interleaved |
| Output size per core | as for the inputs | 183 kB of 1460 kB |
| **Settings** | | |
| Math fidelity | passes of the multiplier: LoFi 1, HiFi2 2, HiFi4 4 | HiFi4 |
| fp32 accumulation | sums inside the core in 32 bits | on |
| Cores | cores the operation uses | 120 |
| Cores available | cores it could use | 120 |
| **Time** | | |
| Time | first kernel start to last kernel end | 10.9 ms |
| Gap before | time between the end of the operation before and the start of this one | 0.00 ms |
| Host time | time the host spends in the call | 0.03 ms |
| Fastest core | shortest time of one core | 0.0 ms |
| Slowest core | longest time of one core | 10.9 ms |
| **Roofline** | | |
| FLOPs | FLOPs of the operation | 406 G |
| Bytes | bytes the operation reads and writes | 1.34 GB |
| Arithmetic intensity | FLOPs divided by Bytes | 304 FLOP/byte |
| Roof | above the balance point the matrix unit, below it data movement | matrix unit, 105 TFLOP/s |
| Speed | FLOPs or Bytes divided by Time, in the unit of the roof | 37.4 TFLOP/s |
| Reached | Speed divided by Roof | 36% |
| **Inside the core** | | |
| Matrix unit busy | share of the time the matrix unit works | not measured |
| Vector unit busy | share of the time the vector unit works | not measured |
| **Links between the cores (NoC)** | | |
| Link use | average load of the links | not measured |
| Link use by multicast | load from sending one tensor to many cores | not measured |
| DRAM use | share of the DRAM bandwidth | not measured |
| Time lost to congestion | share of the time lost because links are full | not measured |
