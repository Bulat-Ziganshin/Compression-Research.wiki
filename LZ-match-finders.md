LZ match finders can be classified into two types:
1. Fast (for greedy/lazy parsing), where we skip over match contents, so they are more latency-bound
2. Full (for optimal parsing), where we can (and should) make it throughput-bound, 
and since they make the most sense with large dictionaries, this means memory bandwidth-bound

To optimize computations, we should use the following (usual) techniques:
1. ILP and MLP (instruction/memory parallelism). Note that a compiler mostly handles it, 
except that compilers assume L1 hits, so we have to prefetch larger tables.
2. Branchless (thus, lots of CMOVs).
3. SIMD and SIMD-optimized match search structures.



