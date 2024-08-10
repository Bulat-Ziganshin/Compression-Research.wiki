LZ match finders can be classified into two types:
1. Fast (for greedy/lazy parsing), where we skip over match contents, so they are more latency-bound
2. Full (for optimal parsing), where we can (and should) make it throughput-bound, 
and since they make the most sense with large dictionaries, this means memory bandwidth-bound

To optimize computations, we should use the following (usual) techniques:
1. ILP and MLP (instruction/memory parallelism). Note that a compiler mostly handles it, 
except that compilers assume L1 hits, so we have to prefetch larger tables.
2. Branchless (thus, lots of CMOVs).
3. SIMD commands and thus SIMD-optimized match search structures.

Today, all but the fastest match finders are constructed from multiple layers that handle different match sizes, e.g.
1. 2-byte MF with a single cell per hash value
2. 3/4-byte MF with 4 cells/HV
3. 5+-byte MF with 16 cells/HV

These layers, except for the last one, are almost uniform, parameterized only by two values:
1. Range of match lengths handled (usually of 1-2 values).
2. Single or many cells per HV. Multiple cells case is better handled by SIMD,
and actually, SIMD makes using more cells per HV much more desirable.

We can write pretty generic code for 3 typical cases (single cell per multiple lengths is meaningless),
plus another generic code for the last layer, and thus count the number of CPU commands in the entire MF.

And now, all we have to do is to properly order the commands (and prefetch the data in time).

It's easy for a modern compiler to intermix commands from MF layers to handle dependency chains
and even L1 cache delays. But we still have to help it by prefetching from L2+ cache layers,
as well as writing branchless code to allow the compiler to intermix commands between MF layers.

We can start by prefetching data for larger layers first and processing them last, e.g.:
1. Prefetch for 5+-byte layer
2. Prefetch for 3/4-byte layer
3. Process 2-byte layer
4. Process 3/4-byte layer
5. Process 5+-byte layer

But prefetching from L3$/memory requires special caution...

