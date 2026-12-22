#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// mixes the bits of x
constexpr std::uint32_t mix(std::uint32_t x)
{
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}

// the function x -> a * x + b on 32 bit numbers
// composing two of them is associative, and the order of the two matters
struct affine
{
  std::uint32_t a;
  std::uint32_t b;

  constexpr bool operator==(const affine&) const = default;
};

// then(f, g) is the function which applies f and then g
struct then
{
  constexpr affine operator()(affine f, affine g) const
  {
    return {g.a * f.a, g.a * f.b + g.b};
  }
};

// each thread of a grid of num_blocks blocks gives the value value_of(its position in the grid)
// and stores what coop_exclusive_scan returns to it
//
// this checks every thread's result against the host's scan in the order of the threads,
// and that the grid's workspace is whole again when the scan returns
template<class T, class F, class V>
void test_coop_exclusive_scan(int block_size, int num_blocks, T init, F binary_op, V value_of)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int num_threads = block_size * num_blocks;

  device_vector<T> results(num_threads, init);
  std::span results_view(results.data(), results.size());

  // each thread records whether the number it left in the grid's workspace before the scan is there after it
  device_vector<int> kept(num_threads, 0);
  std::span kept_view(kept.data(), kept.size());

  std::pair shape(block_size, num_blocks);

  // each block's workspace and the grid's have the bytes the scan takes, and the grid's has room for one number more
  std::pair workspace_shape = cuda::dynamic_size_in_bytes_of_coop_exclusive_scan<T>(block_size, num_blocks);
  workspace_shape.second += dynamic_size_in_bytes_of_coop_alloca(sizeof(std::uint32_t));

  cuda::coop_executor gpu;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(gpu);

  cuda::event after = bulk_execute_with_workspace_after(gpu, alloc, before, shape, workspace_shape, [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, shape, workspace);

    // a grid scans with its own coop_exclusive_scan
    static_assert(requires { cuda::coop_exclusive_scan(grid, init, init, binary_op); });

    auto [block, block_idx] = subgroup_and_id(grid);
    int position = block_idx * block_size + id(block);

    // a number in the grid's workspace, below what the scan allocates
    uninitialized_coop_array<std::uint32_t,decltype(grid)> number(grid, 1);
    if(position == 0)
    {
      number[0] = 0xDEADBEEF;
    }
    synchronize(grid);

    results_view[position] = coop_exclusive_scan(grid, init, value_of(position), binary_op);

    kept_view[position] = number[0] == 0xDEADBEEF;

    // every thread has read the number before it is released
    synchronize(grid);
  });

  wait(after);

  // the expected results are the host's
  bool succeeded = true;
  T expected = init;
  for(int i = 0; i < num_threads; ++i)
  {
    succeeded = succeeded and results[i] == expected and kept[i] == 1;
    expected = binary_op(expected, value_of(i));
  }

  if(not succeeded)
  {
    std::cerr << "test_coop_exclusive_scan<" << sizeof(T) << " bytes>(" << block_size << ", " << num_blocks << ", ...) failed" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_exclusive_scan()
{
  for(int block_size : {32, 64, 128, 256, 1024})
  {
    for(int num_blocks : {1, 2, 3, 31, 32, 33, 64, 100})
    {
      // the launch is cooperative, so the grid has no more threads than the device runs at once
      if(block_size * num_blocks > 32 * 1024) continue;

      // sums of 32 bit numbers, whose sum and status fit in a word of the look-back array
      test_coop_exclusive_scan(block_size, num_blocks, std::uint32_t(13), std::plus{}, [](int position)
      {
        return mix(position);
      });

      // sums of 64 bit numbers
      test_coop_exclusive_scan(block_size, num_blocks, std::uint64_t(13), std::plus{}, [](int position)
      {
        return (std::uint64_t(mix(position)) << 32) | mix(position + 1);
      });

      // compositions of functions, where the order of the threads matters
      test_coop_exclusive_scan(block_size, num_blocks, affine{3, 7}, then(), [](int position)
      {
        return affine{2 * mix(position) + 1, mix(position + 1)};
      });
    }
  }
}
