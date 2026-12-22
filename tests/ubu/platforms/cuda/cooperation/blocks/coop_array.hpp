#include <cassert>
#include <concepts>
#include <cstddef>
#include <iostream>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// tests an array of n elements which a block fills, and one which it copies from n numbers:
// as soon as each array is made, each thread reads every element of it
void test_coop_array(int num_warps_per_block, int n)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> numbers(n);
  for(int i = 0; i < n; ++i)
  {
    numbers[i] = 3 * i + 1;
  }

  std::span numbers_view(numbers.data(), numbers.size());

  // the number of things each thread found wrong
  device_vector<int> num_wrong(block_size, -1);
  std::span num_wrong_view(num_wrong.data(), num_wrong.size());

  // room in the block's shared memory for two arrays of n elements
  int block_workspace_size = 2 * dynamic_size_in_bytes_of_coop_alloca(sizeof(int) * n);

  cuda::device_executor ex;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(ex);

  cuda::event after = bulk_execute_with_workspace_after(ex, alloc, before, ubu::int2(block_size, 1), ubu::int2(block_workspace_size, 0), [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, block_size, get_local_workspace(ws));

    int wrong = 0;

    // n sevens
    coop_array<int, decltype(block)> sevens(block, n, 7);

    if(sevens.size() != n) ++wrong;

    for(int i = 0; i < n; ++i)
    {
      if(sevens[i] != 7) ++wrong;
    }

    // a copy of the numbers
    coop_array copy(block, numbers_view);

    static_assert(std::same_as<coop_array<int, decltype(block), std::size_t>, decltype(copy)>);

    if(copy.size() != numbers_view.size()) ++wrong;

    for(int i = 0; i < n; ++i)
    {
      if(copy[i] != numbers_view[i]) ++wrong;
    }

    // the copy did not disturb the first array
    for(int i = 0; i < n; ++i)
    {
      if(sevens[i] != 7) ++wrong;
    }

    num_wrong_view[id(block)] = wrong;
  });

  wait(after);

  for(int i = 0; i < block_size; ++i)
  {
    if(num_wrong[i] != 0)
    {
      std::cerr << "test_coop_array(" << num_warps_per_block << ", " << n << ") failed" << std::endl;
      assert(false);
    }
  }
#endif
}

void test_coop_array()
{
  for(int num_warps_per_block : {1, 3, 32})
  {
    for(int n : {1, 31, 32, 33, 1000})
    {
      test_coop_array(num_warps_per_block, n);
    }
  }
}
