#include <cassert>
#include <cstddef>
#include <iostream>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// tests an array of n elements which a grid fills, one which it copies from n numbers, and one which each of its blocks fills:
// as soon as each array is made, each thread reads every element of it
void test_coop_array(int block_size, int num_blocks, int n)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int num_threads = block_size * num_blocks;

  device_vector<int> numbers(n);
  for(int i = 0; i < n; ++i)
  {
    numbers[i] = 3 * i + 1;
  }

  std::span numbers_view(numbers.data(), numbers.size());

  // the number of things each thread found wrong
  device_vector<int> num_wrong(num_threads, -1);
  std::span num_wrong_view(num_wrong.data(), num_wrong.size());

  ubu::int2 grid_shape(block_size, num_blocks);

  // room in each block's shared memory for an array of n elements
  int block_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(int) * n);

  // room in the grid's memory for two arrays of n elements
  int grid_workspace_size = 2 * dynamic_size_in_bytes_of_coop_alloca(sizeof(int) * n);

  cuda::coop_executor ex;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(ex);

  cuda::event after = bulk_execute_with_workspace_after(ex, alloc, before, grid_shape, ubu::int2(block_workspace_size, grid_workspace_size), [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator grid(coord, grid_shape, ws);

    int wrong = 0;

    // n sevens of the grid
    coop_array<int, decltype(grid)> sevens(grid, n, 7);

    if(sevens.size() != n) ++wrong;

    for(int i = 0; i < n; ++i)
    {
      if(sevens[i] != 7) ++wrong;
    }

    // a copy of the numbers
    coop_array copy(grid, numbers_view);

    if(copy.size() != numbers_view.size()) ++wrong;

    for(int i = 0; i < n; ++i)
    {
      if(copy[i] != numbers_view[i]) ++wrong;
    }

    {
      // each block has n of its own number
      auto [block, block_idx] = subgroup_and_id(grid);

      coop_array<int, decltype(block)> block_numbers(block, n, int(block_idx));

      for(int i = 0; i < n; ++i)
      {
        if(block_numbers[i] != int(block_idx)) ++wrong;
      }
    }

    // the later arrays did not disturb the first
    for(int i = 0; i < n; ++i)
    {
      if(sevens[i] != 7) ++wrong;
    }

    num_wrong_view[id(grid)] = wrong;
  });

  wait(after);

  for(int i = 0; i < num_threads; ++i)
  {
    if(num_wrong[i] != 0)
    {
      std::cerr << "test_coop_array(" << block_size << ", " << num_blocks << ", " << n << ") failed" << std::endl;
      assert(false);
    }
  }
#endif
}

void test_coop_array()
{
  for(ubu::int2 grid_shape : {ubu::int2(32, 1), ubu::int2(32, 7), ubu::int2(96, 5), ubu::int2(1024, 2)})
  {
    for(int n : {1, 31, 33, 1000})
    {
      test_coop_array(grid_shape.x, grid_shape.y, n);
    }
  }
}
