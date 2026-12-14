#include <cassert>
#include <cstdint>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

void test_coop_alloca()
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = 64;
  int num_blocks = 2;

  int n = block_size * num_blocks;

  device_vector<std::int64_t> result(n, -1);
  std::span result_view(result.data(), result.size());

  ubu::int2 grid_shape(block_size, num_blocks);

  // one byte, then one 64-bit integer per thread
  int grid_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(char)) + dynamic_size_in_bytes_of_coop_alloca(sizeof(std::int64_t) * n);

  cuda::coop_executor ex;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(ex);

  cuda::event after = bulk_execute_with_workspace_after(ex, alloc, before, grid_shape, ubu::int2(0, grid_workspace_size), [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator grid(coord, grid_shape, ws);

    uninitialized_coop_array<char, decltype(grid)> narrow(grid, 1);
    uninitialized_coop_array<std::int64_t, decltype(grid)> wide(grid, n);

    // each thread writes a value that needs all 64 bits
    wide[id(grid)] = (std::int64_t(1) << 40) + id(grid);

    synchronize(grid);

    // each thread reads its neighbor's value
    result_view[id(grid)] = wide[(id(grid) + 1) % n];
  });

  wait(after);

  for(int i = 0; i < n; ++i)
  {
    assert((std::int64_t(1) << 40) + (i + 1) % n == result[i]);
  }
#endif
}

