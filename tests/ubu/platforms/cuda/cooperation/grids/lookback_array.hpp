#include <cassert>
#include <cstdint>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// the sum of block b is b + 1, so block b's carry-in is carry_in plus 1 + 2 + ... + b
template<class T>
void test_lookback_array(int num_blocks, std::optional<T> carry_in)
{
#if defined(__CUDACC__)
  using namespace ubu;

  auto block_size = 64_c;
  int n = block_size * num_blocks;

  // each thread records whether its block received a carry-in, the carry-in, and its block's cumulative sum
  device_vector<int> has_carry_in(n, -1);
  device_vector<T> carry_ins(n, -1);
  device_vector<T> cumulative_sums(n, -1);

  std::span has_carry_in_view(has_carry_in.data(), has_carry_in.size());
  std::span carry_ins_view(carry_ins.data(), carry_ins.size());
  std::span cumulative_sums_view(cumulative_sums.data(), cumulative_sums.size());

  std::pair shape(block_size, num_blocks);

  // each block broadcasts one optional, and the grid holds the array
  std::pair workspace_shape(dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<T>)), cuda::dynamic_size_in_bytes_of_lookback_array<T>(num_blocks));

  cuda::device_executor gpu;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(gpu);

  cuda::event after = bulk_execute_with_workspace_after(gpu, alloc, before, shape, workspace_shape, [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, shape, workspace);

    // this grid cannot synchronize, so the array relies on the zeros of the workspace
    static_assert(not cooperator<decltype(grid)>);

    cuda::lookback_array<T, decltype(grid), int> sums(grid, num_blocks, carry_in);

    auto [block, block_idx] = subgroup_and_id(grid);

    std::optional<T> sum = T(block_idx + 1);

    // warp 0 stores the block's sum and loads the block's carry-in, which thread 0 broadcasts to the block
    std::optional<T> block_carry_in = invoke_in_subgroup_and_broadcast(block, 0, 0, [&](auto warp_0)
    {
      return sums.coop_store_sum_and_load_carry_in(warp_0, block_idx, sum, std::plus{});
    });

    int i = block_idx * block_size + id(block);

    has_carry_in_view[i] = block_carry_in.has_value();
    carry_ins_view[i] = block_carry_in.value_or(T(0));

    // the block's cumulative sum was stored before the call above returned
    cumulative_sums_view[i] = *sums.load_cumulative_sum(block_idx);

    // the cumulative sum before the first block is the carry-in
    assert(carry_in == sums.load_cumulative_sum(-1));
  });

  wait(after);

  for(int b = 0; b < num_blocks; ++b)
  {
    // the sum of the blocks before b
    T sum_before = T(b) * T(b + 1) / 2;

    bool expected_has_carry_in = carry_in.has_value() or b > 0;
    T expected_carry_in = carry_in.value_or(T(0)) + sum_before;
    T expected_cumulative_sum = expected_carry_in + T(b + 1);

    for(int t = 0; t < block_size; ++t)
    {
      int i = b * block_size + t;

      if(expected_has_carry_in != has_carry_in[i] or expected_carry_in != carry_ins[i] or expected_cumulative_sum != cumulative_sums[i])
      {
        std::cerr << "test_lookback_array(" << num_blocks << ", " << (carry_in ? "a carry-in" : "no carry-in") << ") failed at block " << b << ", thread " << t << std::endl;
        assert(false);
      }
    }
  }
#endif
}

// a grid which can synchronize uses an array, and then a second array which is allocated from the same memory
// in the first array, the sum of block b is 100 * (b + 1), and in the second, it is b + 1
template<class T>
void test_lookback_array_twice(int num_blocks, std::optional<T> carry_in)
{
#if defined(__CUDACC__)
  using namespace ubu;

  auto block_size = 64_c;
  int n = block_size * num_blocks;

  // each thread records whether its block received a carry-in from the second array, and the carry-in
  device_vector<int> has_carry_in(n, -1);
  device_vector<T> carry_ins(n, -1);

  std::span has_carry_in_view(has_carry_in.data(), has_carry_in.size());
  std::span carry_ins_view(carry_ins.data(), carry_ins.size());

  std::pair shape(block_size, num_blocks);

  // each block broadcasts one optional, and the grid holds one array at a time
  std::pair workspace_shape(dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<T>)), cuda::dynamic_size_in_bytes_of_lookback_array<T>(num_blocks));

  cuda::coop_executor gpu;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(gpu);

  cuda::event after = bulk_execute_with_workspace_after(gpu, alloc, before, shape, workspace_shape, [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, shape, workspace);

    // this grid can synchronize, so each array marks its indices
    static_assert(cooperator<decltype(grid)>);

    auto [block, block_idx] = subgroup_and_id(grid);

    for(int use = 0; use < 2; ++use)
    {
      cuda::lookback_array<T, decltype(grid), int> sums(grid, num_blocks, carry_in);

      std::optional<T> sum = T((use == 0 ? 100 : 1) * (block_idx + 1));

      // warp 0 stores the block's sum and loads the block's carry-in, which thread 0 broadcasts to the block
      std::optional<T> block_carry_in = invoke_in_subgroup_and_broadcast(block, 0, 0, [&](auto warp_0)
      {
        return sums.coop_store_sum_and_load_carry_in(warp_0, block_idx, sum, std::plus{});
      });

      int i = block_idx * block_size + id(block);

      has_carry_in_view[i] = block_carry_in.has_value();
      carry_ins_view[i] = block_carry_in.value_or(T(0));

      // every block has finished with the array before its memory is released
      synchronize(grid);
    }
  });

  wait(after);

  for(int b = 0; b < num_blocks; ++b)
  {
    // the sum of the blocks before b in the second array
    T sum_before = T(b) * T(b + 1) / 2;

    bool expected_has_carry_in = carry_in.has_value() or b > 0;
    T expected_carry_in = carry_in.value_or(T(0)) + sum_before;

    for(int t = 0; t < block_size; ++t)
    {
      int i = b * block_size + t;

      if(expected_has_carry_in != has_carry_in[i] or expected_carry_in != carry_ins[i])
      {
        std::cerr << "test_lookback_array_twice(" << num_blocks << ", " << (carry_in ? "a carry-in" : "no carry-in") << ") failed at block " << b << ", thread " << t << std::endl;
        assert(false);
      }
    }
  }
#endif
}

void test_lookback_array()
{
  for(int num_blocks : {1, 2, 31, 32, 33, 100, 1000})
  {
    // an int and its status fit in a word
    test_lookback_array<int>(num_blocks, 13);
    test_lookback_array<int>(num_blocks, std::nullopt);

    // a 64-bit integer and its status do not
    test_lookback_array<std::int64_t>(num_blocks, std::int64_t(1) << 40);
    test_lookback_array<std::int64_t>(num_blocks, std::nullopt);
  }

  for(int num_blocks : {1, 2, 31, 32, 33, 100, 500})
  {
    test_lookback_array_twice<int>(num_blocks, 13);
    test_lookback_array_twice<int>(num_blocks, std::nullopt);

    test_lookback_array_twice<std::int64_t>(num_blocks, std::int64_t(1) << 40);
    test_lookback_array_twice<std::int64_t>(num_blocks, std::nullopt);
  }
}
