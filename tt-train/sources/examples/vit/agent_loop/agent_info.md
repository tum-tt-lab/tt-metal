# The map: what is in each row

One row is one step of the plan in one direction. Under each row, the second level lists all operations of the step, in the order they run. All numbers are for one micro-batch on one chip, summed over the calls of the step.

## Above the rows

| Field | Meaning |
|---|---|
| Profile | path of the raw profile, for all details of an operation |
| Cache misses | operations that were compiled again in the measured step |
| Clock | clock of each chip |
| Roof of the matrix unit | measured limit of the chip for FLOPs |
| Roof of data movement | measured limit of the chip for bytes read and written |
| Balance point | arithmetic intensity where the two roofs meet |

## Main row: one step in one direction

| Field | Meaning |
|---|---|
| Step | name of the plan entry |
| Eq. | equation of the step on the math page |
| Direction | forward or backward |
| Calls | how often the step runs in one micro-batch |
| Implementation | baseline, or the change file that claims the step |
| Time | measured time on the chip |
| Share | time divided by the time of the micro-batch |
| **Roofline** (the step as one ideal operation) | |
| FLOPs | FLOPs of the step, from the math |
| Bytes | inputs and outputs of the step, each counted once |
| Arithmetic intensity | FLOPs divided by Bytes |
| Roof | above the balance point the matrix unit, below it data movement |
| Speed | FLOPs or Bytes divided by Time, in the unit of the roof |
| Reached | Speed divided by Roof |

## Second level: one operation of the step

| Field | Meaning |
|---|---|
| **What** | |
| Operation | name of the operation, as the profile reports it |
| Compute kernel files | code that runs on the math processors |
| Data movement kernel files | code that reads and writes the data |
| Kernel folder | where these files are |
| **Where the data lives** | |
| Input shapes | one per input |
| Input dtypes | one per input |
| Input memory | DRAM or SRAM, interleaved or sharded, one per input |
| Input size per core | size if the input were spread over all cores, against the free SRAM per core |
| Output shape | |
| Output dtype | |
| Output memory | DRAM or SRAM, interleaved or sharded |
| Output size per core | as for the inputs |
| **Settings** | |
| Math fidelity | passes of the multiplier: LoFi 1, HiFi2 2, HiFi4 4 |
| fp32 accumulation | sums inside the core in 32 bits |
| Cores | cores the operation uses |
| Cores available | cores it could use |
| **Time** | |
| Time | first kernel start to last kernel end |
| Gap before | time between the end of the operation before and the start of this one |
| Host time | time the host spends in the call |
| Fastest core | shortest time of one core |
| Slowest core | longest time of one core |
| **Roofline** | |
| FLOPs | FLOPs of the operation |
| Bytes | bytes the operation reads and writes |
| Arithmetic intensity | FLOPs divided by Bytes |
| Roof | above the balance point the matrix unit, below it data movement |
| Speed | FLOPs or Bytes divided by Time, in the unit of the roof |
| Reached | Speed divided by Roof |
| **Inside the core** | |
| Matrix unit busy | share of the time the matrix unit works |
| Vector unit busy | share of the time the vector unit works |
| **Links between the cores (NoC)** | |
| Link use | average load of the links |
| Link use by multicast | load from sending one tensor to many cores |
| DRAM use | share of the DRAM bandwidth |
| Time lost to congestion | share of the time lost because links are full |
