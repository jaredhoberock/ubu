#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>
#include <ubu/ubu.hpp>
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

// the expected counts of keys are the host's, followed by guards
template<class K>
std::vector<std::uint32_t> expected_counts(K keys, int num_counts, int num_guards, std::uint32_t guard)
{
  std::vector<std::uint32_t> result(num_counts + num_guards, guard);
  std::fill_n(result.begin(), num_counts, 0);

  for(int i = 0; i < ubu::shape(keys); ++i)
  {
    if(ubu::element_exists(keys, i))
    {
      std::size_t key = keys[i];

      if(key < std::size_t(num_counts))
      {
        ++result[key];
      }
    }
  }

  return result;
}

// a block counts the keys of keys_of(input), where input is a span of n numbers of type T
// each number is at least lowest and less than lowest + num_different, so a number may be a key which has no count
//
// the counts are in global memory
// this checks the counts, the memory after the counts, and that each thread may read every count when the block returns
template<class T, class F>
void test_coop_count_keys(int n, int lowest, int num_different, int num_counts, int block_size, F keys_of)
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

  // each thread records the sum of the counts it reads when the block returns
  // the sums begin at a value no right answer has
  device_vector<std::uint32_t> sums(block_size, n + 1);

  std::span input_view(input.data(), input.size());
  std::span counts_view(counts.data(), num_counts);
  std::span sums_view(sums.data(), sums.size());

  auto keys = keys_of(input_view);

  bulk_execute(cuda::device_executor(), ubu::int2(block_size, 1), [=](ubu::int2 coord)
  {
    cuda::block_workspace workspace;
    basic_cooperator block(coord.x, block_size, workspace);

    coop_count_keys(block, keys, counts_view);

    std::uint32_t sum = 0;
    for(int k = 0; k < num_counts; ++k)
    {
      sum += counts_view[k];
    }

    sums_view[id(block)] = sum;
  });

  std::vector<std::uint32_t> expected = expected_counts(keys, num_counts, num_guards, guard);
  std::uint32_t expected_sum = std::accumulate(expected.begin(), expected.begin() + num_counts, std::uint32_t(0));

  bool succeeded = std::equal(expected.begin(), expected.end(), counts.begin());

  for(int i = 0; i < block_size; ++i)
  {
    succeeded = succeeded and sums[i] == expected_sum;
  }

  if(not succeeded)
  {
    std::cerr << "test_coop_count_keys<" << sizeof(T) << " bytes>(" << n << ", " << lowest << ", " << num_different << ", " << num_counts << ", " << block_size << ", ...) failed" << std::endl;
    assert(false);
  }
#endif
}

// a block counts n keys in its own shared memory, and then copies the counts to global memory
// this checks the counts copied and the memory after them
void test_coop_count_keys_in_shared_memory(int n, int num_counts, int block_size)
{
#if defined(__CUDACC__)
  using namespace ubu;

  device_vector<std::uint32_t> input(n);
  for(int i = 0; i < n; ++i)
  {
    input[i] = mix(i) % (num_counts + 3);
  }

  std::uint32_t guard = 0xDEADBEEF;
  int num_guards = 64;
  device_vector<std::uint32_t> result(num_counts + num_guards, guard);

  std::span keys(input.data(), input.size());
  std::span result_view(result.data(), num_counts);

  // the block's workspace has room for the counts
  ubu::int2 shape(block_size, 1);
  ubu::int2 workspace_shape(dynamic_size_in_bytes_of_coop_alloca(num_counts * sizeof(std::uint32_t)), 0);

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              shape,
                              workspace_shape,
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, block_size, get_local_workspace(ws));

    uninitialized_coop_array<std::uint32_t,decltype(block)> counts(block, num_counts);

    coop_count_keys(block, keys, counts.all());

    coop_copy(block, counts.all(), result_view);
  });

  std::vector<std::uint32_t> expected = expected_counts(keys, num_counts, num_guards, guard);

  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_coop_count_keys_in_shared_memory(" << n << ", " << num_counts << ", " << block_size << ") failed" << std::endl;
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

  // blocks of one warp and of many, with fewer keys than threads and with many keys for each thread
  for(int block_size : {32, 96, 1024})
  {
    for(int n : {0, 1, 31, 1000, 100000})
    {
      // every key has a count
      test_coop_count_keys<std::uint32_t>(n, 0, 256, 256, block_size, all_of_them);

      // every key is the same
      test_coop_count_keys<std::uint32_t>(n, 7, 1, 16, block_size, all_of_them);

      // some keys are too large to have a count
      test_coop_count_keys<std::uint32_t>(n, 0, 3000, 2048, block_size, all_of_them);
      test_coop_count_keys<std::uint8_t>(n, 0, 256, 16, block_size, all_of_them);

      // some keys are negative, and others are too large to have a count
      test_coop_count_keys<int>(n, -5, 30, 16, block_size, all_of_them);
      test_coop_count_keys<std::int64_t>(n, -5, 30, 16, block_size, all_of_them);

      // there is a single count
      test_coop_count_keys<int>(n, -1, 3, 1, block_size, all_of_them);

      // the counts are in the block's shared memory
      test_coop_count_keys_in_shared_memory(n, 16, block_size);
      test_coop_count_keys_in_shared_memory(n, 256, block_size);
    }
  }

  // the keys are a view which is not a span of memory
  for(int n : {0, 1, 1000, 100000})
  {
    // a key is a function of a number
    test_coop_count_keys<std::uint32_t>(n, 0, 100000, 256, 96, [](auto input)
    {
      return transform(input, [](std::uint32_t x)
      {
        return x >> 4;
      });
    });

    // some keys do not exist
    test_coop_count_keys<std::uint32_t>(n, 0, 256, 256, 96, [](auto input)
    {
      return filter(input, [](std::uint32_t x)
      {
        return x % 3 == 0;
      });
    });

    // a key is a function of a number, and some numbers do not exist
    test_coop_count_keys<std::uint32_t>(n, 0, 100000, 256, 96, [](auto input)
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
    test_coop_count_keys<std::uint32_t>(n, 0, 256, 256, 96, [](auto input)
    {
      return trim(drop(input, 3), 500);
    });
  }
}
