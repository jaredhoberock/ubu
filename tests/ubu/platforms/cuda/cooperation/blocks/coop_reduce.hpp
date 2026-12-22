#include <cassert>
#include <cstdint>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <ubu/cooperators/algorithms/coop_reduce.hpp>
#include <ubu/cooperators/basic_cooperator.hpp>
#include <ubu/cooperators/containers/uninitialized_coop_array.hpp>
#include <ubu/cooperators/primitives/id.hpp>
#include <ubu/cooperators/primitives/is_leader.hpp>
#include <ubu/cooperators/primitives/synchronize.hpp>
#include <ubu/places/execution/executors/bulk_execute_with_workspace.hpp>
#include <ubu/platforms/cuda/device_allocator.hpp>
#include <ubu/platforms/cuda/device_executor.hpp>
#include <ubu/platforms/cuda/managed_allocator.hpp>
#include <ubu/tensors/coordinates/point.hpp>
#include <type_traits>
#include <vector>

namespace ns = ubu;

template<class T>
using device_vector = std::vector<T, ns::cuda::managed_allocator<T>>;

void test(int num_warps)
{
#if defined(__CUDACC__)
  using namespace ns;

  int block_size = num_warps * cuda::warp_size;

  device_vector<int> input(block_size, 1);
  std::span input_view(input.data(), input.size());

  device_vector<int> result(1, -1);
  std::span result_view(result.data(), result.size());

  // the block needs a std::optional<int> for each of its warps in its workspace
  auto workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<int>) * num_warps);

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              ubu::int2(block_size, 1),
                              std::pair(workspace_size, 0),
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, block_size, get_local_workspace(ws));

    std::optional value = input_view[id(block)];

    std::optional result = coop_reduce(block, value, std::plus{});

    if(result)
    {
      assert(is_leader(block));
      result_view[0] = *result;
    }
    else
    {
      assert(not is_leader(block));
    }
  });

  int expected = block_size;

  assert(expected == result[0]);
#endif
}

void test_block_like_coop_reduce()
{
  int max_num_warps_per_block = 32;

  for(int num_warps = 1; num_warps < max_num_warps_per_block; ++num_warps)
  {
    test(num_warps);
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

// which threads of a block give a value
enum which_threads
{
  every_thread,
  no_thread,
  three_threads_of_four,
  one_thread_of_sixteen,
  the_first_thread,
  the_last_thread,
  the_warps_at_even_positions,
  the_warps_at_odd_positions,
  the_first_warp,
  the_last_warp,
  num_which_threads
};

constexpr bool has_value(which_threads which, int position, int block_size)
{
  int warp = position / 32;
  int num_warps = block_size / 32;

  switch(which)
  {
    case every_thread:                return true;
    case no_thread:                   return false;
    case three_threads_of_four:       return mix(position) % 4 != 0;
    case one_thread_of_sixteen:       return mix(position) % 16 == 0;
    case the_first_thread:            return position == 0;
    case the_last_thread:             return position == block_size - 1;
    case the_warps_at_even_positions: return warp % 2 == 0;
    case the_warps_at_odd_positions:  return warp % 2 == 1;
    case the_first_warp:              return warp == 0;
    case the_last_warp:               return warp == num_warps - 1;
    default:                          return false;
  }
}

// some threads of a block of num_warps warps give the value value_of(their position in the block), and the others give nothing
//
// this checks that the block's leader receives the host's reduction of the values in the order of the threads,
// and that no other thread receives anything
template<class F, class V>
void test_some_threads_give_nothing(int num_warps, which_threads which, F binary_op, V value_of)
{
#if defined(__CUDACC__)
  using namespace ns;

  using T = std::invoke_result_t<V,int>;

  int block_size = num_warps * cuda::warp_size;

  device_vector<T> result(1, value_of(0));
  std::span result_view(result.data(), result.size());

  // each thread records whether it received something
  device_vector<int> received(block_size, -1);
  std::span received_view(received.data(), received.size());

  // the block needs a std::optional<T> for each of its warps in its workspace
  auto workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<T>) * num_warps);

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              ubu::int2(block_size, 1),
                              std::pair(workspace_size, 0),
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, block_size, get_local_workspace(ws));

    {
      // each warp leaves a value where the reduction will allocate,
      // so that an element the reduction does not store is not empty by chance
      uninitialized_coop_array<std::optional<T>,decltype(block)> stale(block, num_warps);
      if(id(block) % cuda::warp_size == 0)
      {
        stale.construct_at(id(block) / cuda::warp_size, value_of(id(block)));
      }
    }

    synchronize(block);

    std::optional<T> value = has_value(which, id(block), block_size) ? std::make_optional(value_of(id(block))) : std::nullopt;

    // a block reduces with its own coop_reduce
    static_assert(requires { cuda::coop_reduce(block, value, binary_op); });

    std::optional<T> sum = coop_reduce(block, value, binary_op);

    received_view[id(block)] = sum.has_value();

    if(sum)
    {
      result_view[0] = *sum;
    }
  });

  // the expected sum is the host's
  std::optional<T> expected;
  for(int i = 0; i < block_size; ++i)
  {
    if(has_value(which, i, block_size))
    {
      expected = expected ? binary_op(*expected, value_of(i)) : value_of(i);
    }
  }

  bool succeeded = received[0] == expected.has_value() and (not expected or result[0] == *expected);
  for(int i = 1; i < block_size; ++i)
  {
    succeeded = succeeded and received[i] == 0;
  }

  if(not succeeded)
  {
    std::cerr << "test_some_threads_give_nothing<" << sizeof(T) << " bytes>(" << num_warps << ", " << which << ", ...) failed" << std::endl;
    assert(false);
  }
#endif
}

void test_some_threads_give_nothing()
{
  for(int num_warps : {1, 2, 3, 8, 17, 32})
  {
    for(int which = 0; which < num_which_threads; ++which)
    {
      // sums of 32 bit numbers
      test_some_threads_give_nothing(num_warps, which_threads(which), std::plus{}, [](int position)
      {
        return mix(position);
      });

      // sums of 64 bit numbers
      test_some_threads_give_nothing(num_warps, which_threads(which), std::plus{}, [](int position)
      {
        return (std::uint64_t(mix(position)) << 32) | mix(position + 1);
      });

      // compositions of functions, where the order of the threads matters
      test_some_threads_give_nothing(num_warps, which_threads(which), then(), [](int position)
      {
        return affine{2 * mix(position) + 1, mix(position + 1)};
      });
    }
  }
}


void test_coop_reduce()
{
  test_block_like_coop_reduce();
  test_some_threads_give_nothing();
}

