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

// a grid of num_blocks blocks accumulates num_values values at their coordinates, twice
// each thread gives its share of the values and of the coordinates
// first each block accumulates its threads' shares into a table in its shared memory, which begins with fives,
// and copies the table out to block_sums
// then the grid accumulates the same shares into sums, which begin at 1000 + k
//
// this checks block_sums, sums, the memory after sums, and that each thread may read every sum when the grid returns
void test_coop_accumulate_by_coord(int num_values, int num_sums, int block_size, int num_blocks)
{
#if defined(__CUDACC__)
  using namespace ubu;

  // some coordinates are negative and others are too large to have an element, and some values are zero
  device_vector<std::uint32_t> values(num_values);
  device_vector<int> coords(num_values);
  for(int i = 0; i < num_values; ++i)
  {
    values[i] = i % 5;
    coords[i] = (i * 7) % (num_sums + 2) - 1;
  }

  // the sums begin with numbers which are kept
  // they are followed by guards which no thread may store to
  std::uint32_t guard = 0xDEADBEEF;
  int num_guards = 64;
  device_vector<std::uint32_t> sums(num_sums + num_guards, guard);
  for(int k = 0; k < num_sums; ++k)
  {
    sums[k] = 1000 + k;
  }

  std::vector<std::uint32_t> expected(sums.begin(), sums.end());

  // each block copies its table here
  device_vector<std::uint32_t> block_sums(num_blocks * num_sums, 0);

  // each thread records the total of the sums it reads when the grid returns
  // no right total is 0, because the sums begin at 1000 + k
  int num_threads = block_size * num_blocks;
  device_vector<std::uint32_t> totals(num_threads, 0);

  std::span values_view(values.data(), values.size());
  std::span coords_view(coords.data(), coords.size());
  std::span sums_view(sums.data(), num_sums);
  std::span block_sums_view(block_sums.data(), block_sums.size());
  std::span totals_view(totals.data(), totals.size());

  std::pair shape(block_size, num_blocks);

  // each block's workspace holds a table of num_sums, and the grid's holds nothing
  std::pair workspace_shape(dynamic_size_in_bytes_of_coop_alloca(sizeof(std::uint32_t) * num_sums), 0);

  cuda::coop_executor gpu;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(gpu);

  cuda::event after = bulk_execute_with_workspace_after(gpu, alloc, before, shape, workspace_shape, [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, shape, workspace);
    auto [block, block_idx] = subgroup_and_id(grid);

    // each thread of the grid gives its share of the values and of their coordinates
    auto my_values = cyclic_share(grid, values_view);
    auto my_coords = cyclic_share(grid, coords_view);

    {
      // the block is the group: the destination is a table in its shared memory, which begins with fives
      coop_array<std::uint32_t, decltype(block)> table(block, num_sums, 5);

      coop_accumulate_by_coord(block, my_values, my_coords, table.all());

      coop_copy(block, table.all(), std::span(block_sums_view.data() + block_idx * num_sums, num_sums));
    }

    // the grid is the group: the destination is in global memory
    coop_accumulate_by_coord(grid, my_values, my_coords, sums_view);

    std::uint32_t total = 0;
    for(int k = 0; k < num_sums; ++k)
    {
      total += sums_view[k];
    }

    totals_view[block_idx * block_size + id(block)] = total;
  });

  wait(after);

  // the expected sums are the host's
  // the thread which gives element number i is thread number i % num_threads of the grid
  std::vector<std::uint32_t> expected_block_sums(num_blocks * num_sums, 5);
  for(int i = 0; i < num_values; ++i)
  {
    int block_idx = (i % num_threads) / block_size;
    int c = coords[i];

    if(0 <= c and c < num_sums)
    {
      expected[c] += values[i];
      expected_block_sums[block_idx * num_sums + c] += values[i];
    }
  }

  std::uint32_t expected_total = std::accumulate(expected.begin(), expected.begin() + num_sums, std::uint32_t(0));

  bool succeeded = std::equal(expected.begin(), expected.end(), sums.begin());
  succeeded = succeeded and std::equal(expected_block_sums.begin(), expected_block_sums.end(), block_sums.begin());

  for(int i = 0; i < num_threads; ++i)
  {
    succeeded = succeeded and totals[i] == expected_total;
  }

  if(not succeeded)
  {
    std::cerr << "test_coop_accumulate_by_coord(" << num_values << ", " << num_sums << ", " << block_size << ", " << num_blocks << ") failed" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_accumulate_by_coord()
{
  // grids of one block and of many
  for(auto [block_size, num_blocks] : {std::pair(32, 1), std::pair(128, 3), std::pair(512, 64)})
  {
    // no values, fewer values than threads, and several values for each thread with a last column which is incomplete
    for(int num_values : {0, 17, 3 * block_size * num_blocks + 5})
    {
      // a single sum, fewer sums than threads, and more sums than the threads of a small block
      for(int num_sums : {1, 16, 256})
      {
        test_coop_accumulate_by_coord(num_values, num_sums, block_size, num_blocks);
      }
    }
  }
}
