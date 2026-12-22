# Ubu

Ubu is a header-only C++20 library for writing parallel algorithms, primarily for NVIDIA GPUs.

The goal is to be as fast as [CUB](https://github.com/NVIDIA/cccl) with very compact and readable code. What CUB hard-codes with loops, Ubu aims to achieve with tensor compositions.

The library has three main kinds of components:

* **Executors** execute functions on the current thread, on a new thread, or on the threads of a GPU kernel.
* **Tensors** are multidimensional arrays. Most tensors are non-owning views, such as a matrix view of a vector, a row of a matrix, or a lazy transformation of another tensor. A *layout* maps the coordinates of a tensor to the locations of its elements, which makes it easy to run the same algorithm with different memory access patterns.
* **Cooperators** are groups of threads which execute together, such as the warps, blocks, and grid of a CUDA kernel. A *collective* is a function such as `coop_reduce` that the threads of a group call together to compute a result.

# Hello, world

`bulk_execute` invokes a function once for each coordinate of a shape. With a GPU executor, each invocation runs on a different GPU thread:

```cpp
#include <cstdio>
#include <ubu/ubu.hpp>

int main()
{
  // this executor executes functions on the GPU
  ubu::cuda::device_executor gpu;

  // launch 2 blocks of 4 threads
  ubu::int2 shape(4, 2);

  ubu::bulk_execute(gpu, shape, [](ubu::int2 coord)
  {
    std::printf("Hello, world from thread %d of block %d\n", coord.x, coord.y);
  });

  return 0;
}
```

    $ ./hello_world
    Hello, world from thread 0 of block 0
    Hello, world from thread 1 of block 0
    Hello, world from thread 2 of block 0
    Hello, world from thread 3 of block 0
    Hello, world from thread 0 of block 1
    Hello, world from thread 1 of block 1
    Hello, world from thread 2 of block 1
    Hello, world from thread 3 of block 1

To run the same function on the CPU, use a different executor, such as `ubu::inline_executor` or `ubu::new_thread_executor`.

# Views and layouts

Views rearrange data without copying it. This program views the same vector as a row-major matrix and as a column-major matrix, and then transforms a row of each:

```cpp
#include <iostream>
#include <numeric>
#include <ubu/ubu.hpp>
#include <vector>

int main()
{
  using namespace ubu;

  // create a vector of 12 numbers
  std::vector<int> numbers(12);
  std::iota(numbers.begin(), numbers.end(), 0);

  // view the vector as 3x4 matrices with two different layouts
  matrix auto by_rows = compose(numbers, row_major_layout(3, 4));
  matrix auto by_columns = compose(numbers, column_major_layout(3, 4));

  std::cout << "row-major:\n" << format_matrix(by_rows) << "\n";
  std::cout << "column-major:\n" << format_matrix(by_columns) << "\n";

  // print the squares of the second row of each matrix
  auto square = [](int x){ return x * x; };

  for(int x : transform(row(by_rows, 1), square)) std::cout << x << " ";
  std::cout << "\n";

  for(int x : transform(row(by_columns, 1), square)) std::cout << x << " ";
  std::cout << "\n";

  return 0;
}
```

    $ ./matrix
    row-major:
    +---+---+----+----+
    | 0 | 1 |  2 |  3 |
    +---+---+----+----+
    | 4 | 5 |  6 |  7 |
    +---+---+----+----+
    | 8 | 9 | 10 | 11 |
    +---+---+----+----+

    column-major:
    +---+---+---+----+
    | 0 | 3 | 6 |  9 |
    +---+---+---+----+
    | 1 | 4 | 7 | 10 |
    +---+---+---+----+
    | 2 | 5 | 8 | 11 |
    +---+---+---+----+

    16 25 36 49 
    1 16 49 100 

# A parallel sum

Cooperators allow the threads of a kernel to work together. In this program, each thread sums its portion of the input, and then `coop_reduce` combines those sums across the grid:

```cpp
#include <cstddef>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

int main()
{
  using namespace ubu;

  // allocate the input and the result in memory accessible to both the CPU and GPU
  std::vector<int, cuda::managed_allocator<int>> numbers(1 << 20, 1);
  std::vector<int, cuda::managed_allocator<int>> sum(1, 0);

  std::span input(numbers);
  int* result = sum.data();

  // launch 64 blocks of 256 threads
  cuda::coop_executor gpu;
  ubu::int2 grid_shape(256, 64);

  // collectives communicate through a workspace
  // each block gets shared memory and the grid gets global memory
  // coop_reduce needs a std::optional<int> for each warp of a block and for each block of the grid
  std::pair workspace_shape(dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<int>) * (grid_shape.x / cuda::warp_size)),
                            dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<int>) * grid_shape.y));

  bulk_execute_with_workspace(gpu, cuda::device_allocator<std::byte>(), grid_shape, workspace_shape, [=](ubu::int2 coord, auto workspace)
  {
    // create a cooperator for the grid
    basic_cooperator grid(coord, grid_shape, workspace);

    // sum this thread's portion of the input
    std::optional thread_sum = reduce(cyclic_share(grid, input), std::plus{});

    // combine the sums of all threads in the grid
    // only one thread receives the result
    if(std::optional grid_sum = coop_reduce(grid, thread_sum, std::plus{}))
    {
      *result = *grid_sum;
    }
  });

  std::cout << "sum: " << sum[0] << std::endl;

  return 0;
}
```

    $ ./sum
    sum: 1048576

# Performance

This inclusive scan from [tests/zippyness/inclusive_scan_after](tests/zippyness/inclusive_scan_after/inclusive_scan_after.cpp) uses the same decoupled look-back algorithm as `cub::DeviceScan`.

A scan is not usually thought of as a three-dimensional problem. But a layout can fold the linear input into a 3D tensor: elements per thread, by threads per block, by blocks. Mapping that tensor onto the hierarchy of the GPU yields an efficient traversal of memory. Each block takes a 2D slice of the tensor, a tile which is contiguous in memory, and loads and stores it cooperatively. Each thread takes a column of its block's tile and scans it sequentially. The kernel is a short sequence of collectives:

```cpp
// postcondition: is_injective(result)
constexpr ubu::layout_of_rank<3> auto layout_for_scan(std::size_t n)
{
  using namespace ubu;

  // these parameters have been tuned for sm_80 on RTX 3070
  auto num_elements_per_thread = 17_c;
  auto num_threads_per_block = 128_c;

  auto tile_size = num_elements_per_thread * num_threads_per_block;
  auto num_blocks = ceil_div(n, tile_size);

  std::tuple shape(num_elements_per_thread, num_threads_per_block, num_blocks);

  return strided_layout(shape);
}

template<ubu::sized_vector_like I, ubu::sized_vector_like R, class BinaryFunction>
ubu::cuda::event inclusive_scan_after(ubu::cuda::device_executor gpu, ubu::cuda::device_allocator<std::byte> alloc, const ubu::cuda::event& before, I input, R result, ubu::tensor_element_t<I> init, BinaryFunction op)
{
  using namespace ubu;
  using T = tensor_element_t<I>;

  // arrange the input and result into 3D tensors
  layout_of_rank<3> auto layout = layout_for_scan(std::size(input));
  tensor_of_rank<3> auto input_tiles  = compose(input, layout);
  tensor_of_rank<3> auto result_tiles = compose(result, layout);

  // configure kernel launch
  auto [max_num_elements_per_thread, block_size, num_blocks] = shape(layout);
  auto tile_size = max_num_elements_per_thread * block_size;

  std::pair shape(block_size, num_blocks);
  std::pair workspace_shape(dynamic_size_in_bytes_of_coop_alloca(sizeof(T) * tile_size), cuda::dynamic_size_in_bytes_of_lookback_array<T>(num_blocks));

  return bulk_execute_with_workspace_after(gpu, alloc,
                                           before,
                                           shape, workspace_shape,
                                           [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, shape, workspace);

    // this array implements the Merrill-Garland 2016 "decoupled lookback" algorithm
    cuda::lookback_array tile_sums(grid, num_blocks, init);

    auto [block, block_idx] = subgroup_and_id(grid);

    // tiles of the input and result are two-dimensional
    matrix auto input_mtx  = slice(input_tiles, std::tuple(_, _, block_idx));
    matrix auto result_mtx = slice(result_tiles, std::tuple(_, _, block_idx));

    // cooperatively load and sequentially scan each thread's column of the input
    inplace_vector thread_values = coop_load_columns(block, input_mtx);
    inplace_inclusive_scan(thread_values, op);

    // scan across the block to compute each thread's carry-in and the sum of the tile
    auto [thread_carry_in, tile_sum] = coop_exclusive_scan_and_fold(block, thread_values.maybe_back(), op);

    // warp 0 stores the tile sum and loads the tile's carry-in; broadcast back from lane 0
    std::optional tile_carry_in = invoke_in_subgroup_and_broadcast(block, 0, 0, [&](auto warp_0)
    {
      return tile_sums.coop_store_sum_and_load_carry_in(warp_0, block_idx, tile_sum, op);
    });

    // accumulate the tile's carry-in into each thread's carry-in
    thread_carry_in = maybe_add(tile_carry_in, thread_carry_in, op);

    // accumulate the thread's carry-in
    inplace_transform(hide(thread_values, not thread_carry_in), [&](auto value)
    {
      return op(*thread_carry_in, value);
    });

    // store each thread's column of the result
    coop_store_columns(block, thread_values, result_mtx);
  });
}
```

Scanning 193 million `int`s on an RTX A5000:

| | GB/s | % of peak memory bandwidth |
|-|-|-|
| `inclusive_scan_after` | 663 | 88.4 |
| `cub::DeviceScan::InclusiveScanInit` (CUB 3.5) | 671 | 89.5 |

# Tests

See [tests/README.md](tests/README.md).

# Building

Add the root of this repository to the include path and include `<ubu/ubu.hpp>`.

GPU programs require the [Circle](https://www.circle-lang.org/) compiler and the CUDA Toolkit:

    $ circle --cuda-path=/usr/local/cuda -std=c++20 -I<path to ubu> -I/usr/local/cuda/include -sm_75 hello_world.cpp -lstdc++ -lpthread -o hello_world

CPU-only programs can also be built with Clang:

    $ clang -std=c++20 -I<path to ubu> -I/usr/local/cuda/include matrix.cpp -lstdc++ -lpthread -L/usr/local/cuda/lib64 -lcudart -o matrix
