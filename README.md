# Ubu

Ubu is a header-only C++20 library for writing parallel algorithms, primarily for NVIDIA GPUs.

The library has three main kinds of components:

* **Executors** execute functions on the current thread, on a new thread, or on the threads of a GPU kernel.
* **Tensors** are multidimensional arrays. Most tensors are non-owning views, such as a matrix view of a vector, a row of a matrix, or a lazy transformation of another tensor. A *layout* maps the coordinates of a tensor to the locations of its elements, which makes it easy to run the same algorithm with different memory access patterns.
* **Cooperators** are groups of threads which execute together, such as the warps, blocks, and grid of a CUDA kernel. A *collective* is a function such as `coop_reduce` that the threads of a group call together to compute a result.

# Building

Add the root of this repository to the include path and include `<ubu/ubu.hpp>`.

GPU programs require the Circle compiler and the CUDA Toolkit:

    $ circle --cuda-path=/usr/local/cuda -std=c++20 -I<path to ubu> -I/usr/local/cuda/include -sm_75 hello_world.cpp -lstdc++ -lpthread -o hello_world

CPU-only programs can also be built with Clang:

    $ clang -std=c++20 -I<path to ubu> -I/usr/local/cuda/include matrix.cpp -lstdc++ -lpthread -L/usr/local/cuda/lib64 -lcudart -o matrix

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
  std::pair workspace_shape(dynamic_size_in_bytes_of_coop_alloca(sizeof(int) * cuda::warp_size),
                            dynamic_size_in_bytes_of_coop_alloca(sizeof(int) * grid_shape.x));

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

# Tests

See [tests/README.md](tests/README.md).
