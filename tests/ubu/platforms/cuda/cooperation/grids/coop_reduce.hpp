#include <cassert>
#include <cstdint>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <ubu/cooperators/algorithms/coop_reduce.hpp>
#include <ubu/cooperators/basic_cooperator.hpp>
#include <ubu/cooperators/containers/uninitialized_coop_array.hpp>
#include <ubu/cooperators/primitives/is_leader.hpp>
#include <ubu/cooperators/primitives/synchronize.hpp>
#include <ubu/places/execution/executors/bulk_execute_with_workspace.hpp>
#include <ubu/platforms/cuda/device_allocator.hpp>
#include <ubu/platforms/cuda/coop_executor.hpp>
#include <ubu/platforms/cuda/managed_allocator.hpp>
#include <ubu/tensors/coordinates/point.hpp>
#include <type_traits>
#include <vector>

namespace ns = ubu;

template<class T>
using device_vector = std::vector<T, ns::cuda::managed_allocator<T>>;

void test(int num_warps_per_block, int num_blocks)
{
#if defined(__CUDACC__)
  using namespace ns;

  int block_size = num_warps_per_block * cuda::warp_size;

  int n = block_size * num_blocks;

  device_vector<int> input(n, 1);
  std::span input_view(input.data(), input.size());

  device_vector<int> result(1, -1);
  std::span result_view(result.data(), result.size());

  ubu::int2 grid_shape(block_size, num_blocks);

  // each block needs a std::optional<int> for each of its warps in its workspace, and the grid needs one for each of its blocks
  auto inner_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<int>) * num_warps_per_block);
  auto outer_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<int>) * num_blocks);
  ubu::int2 workspace_shape(inner_workspace_size, outer_workspace_size);

  bulk_execute_with_workspace(cuda::coop_executor(),
                              cuda::device_allocator<std::byte>(),
                              grid_shape,
                              workspace_shape,
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator grid(coord, grid_shape, ws);

    std::optional value = input_view[id(grid)];

    std::optional result = coop_reduce(grid, value, std::plus{});

    if(result)
    {
      assert(is_leader(grid));
      result_view[0] = *result;
    }
    else
    {
      assert(not is_leader(grid));
    }
  });

  int expected = n;

  assert(expected == result[0]);
#endif
}

void test_cooperative_grid_like_coop_reduce()
{
  int max_num_blocks_per_grid = 16; // this number was arbitrarily chosen
  int max_num_warps_per_block = 32;

  for(int num_blocks = 1; num_blocks <= max_num_blocks_per_grid; ++num_blocks)
  {
    for(int num_warps = 1; num_warps <= max_num_warps_per_block; ++num_warps)
    {
      test(num_warps, num_blocks);
    }
  }
}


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

// which threads of a grid give a value
enum which_threads
{
  every_thread,
  no_thread,
  three_threads_of_four,
  one_thread_of_sixteen,
  the_first_thread,
  the_last_thread,
  the_blocks_at_even_positions,
  the_blocks_at_odd_positions,
  the_first_block,
  the_last_block,
  num_which_threads
};

constexpr bool has_value(which_threads which, int position, int block_size, int num_blocks)
{
  int block = position / block_size;

  switch(which)
  {
    case every_thread:                 return true;
    case no_thread:                    return false;
    case three_threads_of_four:        return mix(position) % 4 != 0;
    case one_thread_of_sixteen:        return mix(position) % 16 == 0;
    case the_first_thread:             return position == 0;
    case the_last_thread:              return position == block_size * num_blocks - 1;
    case the_blocks_at_even_positions: return block % 2 == 0;
    case the_blocks_at_odd_positions:  return block % 2 == 1;
    case the_first_block:              return block == 0;
    case the_last_block:               return block == num_blocks - 1;
    default:                           return false;
  }
}

// some threads of a grid of num_blocks blocks give the value value_of(their position in the grid), and the others give nothing
//
// this checks that the grid's leader receives the host's reduction of the values in the order of the threads,
// that no other thread receives anything, and that the grid's workspace is whole again when the reduction returns
template<class F, class V>
void test_some_threads_give_nothing(int block_size, int num_blocks, which_threads which, F binary_op, V value_of)
{
#if defined(__CUDACC__)
  using namespace ns;

  using T = std::invoke_result_t<V,int>;

  int num_threads = block_size * num_blocks;

  device_vector<T> result(1, value_of(0));
  std::span result_view(result.data(), result.size());

  // each thread records whether it received something
  device_vector<int> received(num_threads, -1);
  std::span received_view(received.data(), received.size());

  // each thread records whether the number it left in the grid's workspace before the reduction is there after it
  device_vector<int> kept(num_threads, 0);
  std::span kept_view(kept.data(), kept.size());

  ubu::int2 grid_shape(block_size, num_blocks);

  // each block needs a std::optional<T> for each of its warps in its workspace, and the grid needs one for each of its blocks
  // the grid's workspace has room for one number more
  int num_warps_per_block = block_size / cuda::warp_size;
  auto inner_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<T>) * num_warps_per_block);
  auto outer_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<T>) * num_blocks) + dynamic_size_in_bytes_of_coop_alloca(sizeof(std::uint32_t));
  ubu::int2 workspace_shape(inner_workspace_size, outer_workspace_size);

  bulk_execute_with_workspace(cuda::coop_executor(),
                              cuda::device_allocator<std::byte>(),
                              grid_shape,
                              workspace_shape,
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator grid(coord, grid_shape, ws);

    int position = coord.y * block_size + coord.x;

    // a number in the grid's workspace, below what the reduction allocates
    uninitialized_coop_array<std::uint32_t,decltype(grid)> number(grid, 1);
    if(position == 0)
    {
      number[0] = 0xDEADBEEF;
    }

    {
      // each block leaves a value where the reduction will allocate,
      // so that an element the reduction does not store is not empty by chance
      uninitialized_coop_array<std::optional<T>,decltype(grid)> stale(grid, num_blocks);
      if(coord.x == 0)
      {
        stale.construct_at(coord.y, value_of(position));
      }
    }

    synchronize(grid);

    std::optional<T> value = has_value(which, position, block_size, num_blocks) ? std::make_optional(value_of(position)) : std::nullopt;

    std::optional<T> sum = coop_reduce(grid, value, binary_op);

    received_view[position] = sum.has_value();

    if(sum)
    {
      result_view[0] = *sum;
    }

    kept_view[position] = number[0] == 0xDEADBEEF;

    // every thread has read the number before it is released
    synchronize(grid);
  });

  // the expected sum is the host's
  std::optional<T> expected;
  for(int i = 0; i < num_threads; ++i)
  {
    if(has_value(which, i, block_size, num_blocks))
    {
      expected = expected ? binary_op(*expected, value_of(i)) : value_of(i);
    }
  }

  bool succeeded = received[0] == expected.has_value() and (not expected or result[0] == *expected) and kept[0] == 1;
  for(int i = 1; i < num_threads; ++i)
  {
    succeeded = succeeded and received[i] == 0 and kept[i] == 1;
  }

  if(not succeeded)
  {
    std::cerr << "test_some_threads_give_nothing<" << sizeof(T) << " bytes>(" << block_size << ", " << num_blocks << ", " << which << ", ...) failed" << std::endl;
    assert(false);
  }
#endif
}

void test_some_threads_give_nothing()
{
  for(int block_size : {32, 64, 256})
  {
    // some of these grids have more blocks than a block has threads
    for(int num_blocks : {1, 2, 3, 31, 32, 33, 64, 65, 100, 200})
    {
      // the launch is cooperative, so the grid has no more threads than the device runs at once
      if(block_size * num_blocks > 32 * 1024) continue;

      for(int which = 0; which < num_which_threads; ++which)
      {
        // sums of 32 bit numbers
        test_some_threads_give_nothing(block_size, num_blocks, which_threads(which), std::plus{}, [](int position)
        {
          return mix(position);
        });

        // sums of 64 bit numbers
        test_some_threads_give_nothing(block_size, num_blocks, which_threads(which), std::plus{}, [](int position)
        {
          return (std::uint64_t(mix(position)) << 32) | mix(position + 1);
        });

        // compositions of functions, where the order of the threads matters
        test_some_threads_give_nothing(block_size, num_blocks, which_threads(which), then(), [](int position)
        {
          return affine{2 * mix(position) + 1, mix(position + 1)};
        });
      }
    }
  }
}


void test_coop_reduce()
{
  test_cooperative_grid_like_coop_reduce();
  test_some_threads_give_nothing();
}

