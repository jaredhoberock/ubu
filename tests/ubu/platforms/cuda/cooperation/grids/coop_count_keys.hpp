#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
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

// a grid of num_blocks blocks counts the keys of keys_of(input), where input is a span of n numbers of type T
// each number is at least lowest and less than lowest + num_different, so a number may be a key which has no count
//
// this checks the counts, the memory after the counts, and that each thread may read every count when the grid returns
template<class T, class F>
void test_coop_count_keys(int n, int lowest, int num_different, int num_counts, int block_size, int num_blocks, F keys_of)
{
#if defined(__CUDACC__)
  using namespace ubu;

  device_vector<T> input(n);
  for(int i = 0; i < n; ++i)
  {
    input[i] = T(lowest + int(mix(i) % num_different));
  }

  // the counts begin with numbers which are not kept
  // they are followed by guards which no thread may store to
  std::uint32_t guard = 0xDEADBEEF;
  int num_guards = 64;
  device_vector<std::uint32_t> counts(num_counts + num_guards, guard);

  // each thread records the sum of the counts it reads when the grid returns
  // the sums begin at a value no right answer has
  int num_threads = block_size * num_blocks;
  device_vector<std::uint32_t> sums(num_threads, n + 1);

  std::span input_view(input.data(), input.size());
  std::span counts_view(counts.data(), num_counts);
  std::span sums_view(sums.data(), sums.size());

  auto keys = keys_of(input_view);

  std::pair shape(block_size, num_blocks);

  // each block's workspace and the grid's have the bytes coop_count_keys takes
  std::pair workspace_shape = cuda::dynamic_size_in_bytes_of_coop_count_keys(num_counts);

  cuda::coop_executor gpu;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(gpu);

  cuda::event after = bulk_execute_with_workspace_after(gpu, alloc, before, shape, workspace_shape, [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, shape, workspace);

    // a grid counts with its own coop_count_keys
    static_assert(requires { cuda::coop_count_keys(grid, keys, counts_view); });

    {
      // each block's workspace begins with numbers which are not zero
      auto block = subgroup(grid);
      uninitialized_coop_array<std::uint32_t,decltype(block)> numbers(block, num_counts);
      coop_fill(block, numbers.all(), guard);
    }

    coop_count_keys(grid, keys, counts_view);

    std::uint32_t sum = 0;
    for(int k = 0; k < num_counts; ++k)
    {
      sum += counts_view[k];
    }

    auto [block, block_idx] = subgroup_and_id(grid);
    sums_view[block_idx * block_size + id(block)] = sum;
  });

  wait(after);

  // the expected counts are the host's
  std::vector<std::uint32_t> expected(num_counts + num_guards, guard);
  std::fill_n(expected.begin(), num_counts, 0);
  for(int i = 0; i < ubu::shape(keys); ++i)
  {
    if(element_exists(keys, i))
    {
      std::size_t key = keys[i];

      if(key < std::size_t(num_counts))
      {
        ++expected[key];
      }
    }
  }

  std::uint32_t expected_sum = std::accumulate(expected.begin(), expected.begin() + num_counts, std::uint32_t(0));

  bool succeeded = std::equal(expected.begin(), expected.end(), counts.begin());

  for(int i = 0; i < num_threads; ++i)
  {
    succeeded = succeeded and sums[i] == expected_sum;
  }

  if(not succeeded)
  {
    std::cerr << "test_coop_count_keys<" << sizeof(T) << " bytes>(" << n << ", " << lowest << ", " << num_different << ", " << num_counts << ", " << block_size << ", " << num_blocks << ", ...) failed" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_count_keys()
{
  using namespace ubu;

  auto all_of_them = [](auto input)
  {
    return input;
  };

  // grids of one block and of many, with fewer keys than threads and with many keys for each thread
  for(auto [block_size, num_blocks] : {std::pair(32, 1), std::pair(128, 3), std::pair(512, 64)})
  {
    for(int n : {0, 1, 1000, 100000})
    {
      // every key has a count
      test_coop_count_keys<std::uint32_t>(n, 0, 256, 256, block_size, num_blocks, all_of_them);

      // every key is the same
      test_coop_count_keys<std::uint32_t>(n, 7, 1, 16, block_size, num_blocks, all_of_them);

      // some keys are too large to have a count
      test_coop_count_keys<std::uint32_t>(n, 0, 3000, 2048, block_size, num_blocks, all_of_them);
      test_coop_count_keys<std::uint8_t>(n, 0, 256, 16, block_size, num_blocks, all_of_them);

      // some keys are negative, and others are too large to have a count
      test_coop_count_keys<int>(n, -5, 30, 16, block_size, num_blocks, all_of_them);
      test_coop_count_keys<std::int64_t>(n, -5, 30, 16, block_size, num_blocks, all_of_them);

      // there is a single count
      test_coop_count_keys<int>(n, -1, 3, 1, block_size, num_blocks, all_of_them);
    }
  }

  // the keys are a view which is not a span of memory
  for(int n : {0, 1, 1000, 100000})
  {
    // a key is a function of a number
    test_coop_count_keys<std::uint32_t>(n, 0, 100000, 256, 128, 3, [](auto input)
    {
      return transform(input, [](std::uint32_t x)
      {
        return x >> 4;
      });
    });

    // some keys do not exist
    test_coop_count_keys<std::uint32_t>(n, 0, 256, 256, 128, 3, [](auto input)
    {
      return filter(input, [](std::uint32_t x)
      {
        return x % 3 == 0;
      });
    });

    // a key is a function of a number, and some numbers do not exist
    test_coop_count_keys<std::uint32_t>(n, 0, 100000, 256, 128, 3, [](auto input)
    {
      return transform(filter(input, [](std::uint32_t x)
      {
        return x % 3 != 0;
      }),
      [](std::uint32_t x)
      {
        return 255 - (x & 0xFF);
      });
    });

    // only the keys in the middle are counted
    test_coop_count_keys<std::uint32_t>(n, 0, 256, 256, 128, 3, [](auto input)
    {
      return trim(drop(input, 3), 500);
    });

    // a key is a function of a number of one vector followed by another, and some numbers do not exist
    test_coop_count_keys<std::uint32_t>(n, 0, 100000, 256, 128, 3, [](auto input)
    {
      auto numbers = concat(trim(input, 100), drop(input, 300));

      return transform(filter(numbers, [](std::uint32_t x)
      {
        return x % 3 != 0;
      }),
      [](std::uint32_t x)
      {
        return 255 - (x & 0xFF);
      });
    });
  }
}
