#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <tuple>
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

// the group which finds the keys is the grid
struct the_grid
{
  constexpr auto operator()(auto grid) const
  {
    return grid;
  }

  // each block's workspace and the grid's have the bytes a grid's coop_nth_key takes
  static constexpr std::pair<std::size_t,std::size_t> workspace_shape(std::size_t num_counts, std::size_t block_size, std::size_t num_blocks)
  {
    return ubu::cuda::dynamic_size_in_bytes_of_coop_nth_key(num_counts, block_size, num_blocks);
  }
};

// the group which finds the keys is each block of the grid
struct each_block
{
  constexpr auto operator()(auto grid) const
  {
    return ubu::subgroup(grid);
  }

  // each block's workspace holds the counts and their cumulative counts beside what the block's scan takes
  // the grid's holds nothing
  static constexpr std::pair<std::size_t,std::size_t> workspace_shape(std::size_t num_counts, std::size_t block_size, std::size_t num_blocks)
  {
    std::size_t block_size_in_bytes = 2 * ubu::dynamic_size_in_bytes_of_coop_alloca(num_counts * sizeof(std::uint32_t))
                                    + ubu::cuda::dynamic_size_in_bytes_of_coop_exclusive_scan<std::uint32_t>(block_size, num_blocks).first;

    return {block_size_in_bytes, 0};
  }
};

// the grid's workspace and each block's have this many bytes after the bytes the group needs
inline constexpr std::size_t num_guard_bytes = 256;

// the group group_of gives each thread of a grid of num_blocks blocks finds the keys at several positions of
// keys_of(input), where input is a span of n numbers of type T
// each number is at least lowest and less than lowest + num_different, so a number may be a key which is not counted
//
// this checks what each thread receives for each position against the host's, and the guard bytes of the workspaces
template<class T, class F, class G>
void test_coop_nth_key(int n, int lowest, int num_different, int num_counts, int block_size, int num_blocks, F keys_of, G group_of)
{
#if defined(__CUDACC__)
  using namespace ubu;

  device_vector<T> input(n);
  for(int i = 0; i < n; ++i)
  {
    input[i] = T(lowest + int(mix(i) % num_different));
  }

  std::span input_view(input.data(), input.size());
  auto keys = keys_of(input_view);

  // the host counts the keys
  std::vector<std::uint32_t> counts(num_counts, 0);
  std::uint32_t num_counted = 0;
  for(int i = 0; i < ubu::shape(keys); ++i)
  {
    if(element_exists(keys, i))
    {
      std::size_t key = keys[i];

      if(key < std::size_t(num_counts))
      {
        ++counts[key];
        ++num_counted;
      }
    }
  }

  // no position has a key when no key is counted
  if(num_counted == 0) return;

  // the first position, the last, and positions between them
  device_vector<std::uint32_t> positions = {0, num_counted - 1, num_counted / 2, num_counted / 3, 2 * (num_counted / 3), (num_counted - 1) / 2, num_counted - (num_counted + 1) / 2};
  int num_positions = positions.size();

  // each thread records what it receives for each position
  // the records begin at values no right answer has
  int num_threads = block_size * num_blocks;
  device_vector<int> received_keys(num_threads * num_positions, -1);
  device_vector<std::uint32_t> received_num_less(num_threads * num_positions, num_counted + 1);
  device_vector<std::uint32_t> received_num_equal(num_threads * num_positions, num_counted + 1);

  std::span positions_view(positions.data(), positions.size());
  std::span keys_view(received_keys.data(), received_keys.size());
  std::span num_less_view(received_num_less.data(), received_num_less.size());
  std::span num_equal_view(received_num_equal.data(), received_num_equal.size());

  std::pair shape(block_size, num_blocks);

  // guard bytes follow the bytes of each block's workspace and of the grid's that the group needs
  std::pair workspace_shape = G::workspace_shape(num_counts, block_size, num_blocks);
  std::size_t num_needed_block_bytes = workspace_shape.first;
  std::size_t num_needed_grid_bytes = workspace_shape.second;
  workspace_shape.first += num_guard_bytes;
  workspace_shape.second += num_guard_bytes;

  // after the keys are found, the kernel copies the grid's guard bytes here,
  // and each thread records whether a guard byte of its block was changed
  device_vector<std::byte> grid_guard_bytes(num_guard_bytes, std::byte(0));
  device_vector<int> block_guard_changed(num_threads, 1);

  std::span grid_guard_bytes_view(grid_guard_bytes.data(), grid_guard_bytes.size());
  std::span block_guard_changed_view(block_guard_changed.data(), block_guard_changed.size());

  cuda::coop_executor gpu;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(gpu);

  cuda::event after = bulk_execute_with_workspace_after(gpu, alloc, before, shape, workspace_shape, [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, shape, workspace);

    auto [block, block_idx] = subgroup_and_id(grid);
    int thread = block_idx * block_size + id(block);

    {
      // every byte of the grid's workspace and of each block's is ones
      uninitialized_coop_array<std::byte,decltype(grid)> grid_bytes(grid, workspace_shape.second);
      coop_fill(grid, grid_bytes.all(), std::byte(0xff));

      uninitialized_coop_array<std::byte,decltype(block)> block_bytes(block, workspace_shape.first);
      coop_fill(block, block_bytes.all(), std::byte(0xff));
    }

    auto group = group_of(grid);

    // the group's workspace is as it was after each position
    for(int i = 0; i < num_positions; ++i)
    {
      std::tuple<int,std::uint32_t,std::uint32_t> result = coop_nth_key(group, keys, num_counts, positions_view[i]);

      auto [key, num_less, num_equal] = result;
      keys_view[thread * num_positions + i] = key;
      num_less_view[thread * num_positions + i] = num_less;
      num_equal_view[thread * num_positions + i] = num_equal;
    }

    {
      // the guard bytes are the last bytes of the grid's workspace and of each block's
      uninitialized_coop_array<std::byte,decltype(grid)> grid_bytes(grid, workspace_shape.second);
      coop_copy(grid, drop(grid_bytes.all(), num_needed_grid_bytes), grid_guard_bytes_view);

      uninitialized_coop_array<std::byte,decltype(block)> block_bytes(block, workspace_shape.first);

      bool changed = false;
      for(std::size_t i = num_needed_block_bytes; i < workspace_shape.first; ++i)
      {
        changed = changed or block_bytes[i] != std::byte(0xff);
      }

      block_guard_changed_view[thread] = changed;
    }
  });

  wait(after);

  bool succeeded = true;

  // no guard byte was changed
  for(std::size_t i = 0; i < num_guard_bytes; ++i)
  {
    succeeded = succeeded and grid_guard_bytes[i] == std::byte(0xff);
  }

  for(int thread = 0; thread < num_threads; ++thread)
  {
    succeeded = succeeded and block_guard_changed[thread] == 0;
  }

  for(int i = 0; i < num_positions; ++i)
  {
    // the key at a position is the first whose count, added to the counts of the keys before it, is past the position
    int expected_key = 0;
    std::uint32_t expected_num_less = 0;
    while(expected_num_less + counts[expected_key] <= positions[i])
    {
      expected_num_less += counts[expected_key];
      ++expected_key;
    }

    for(int thread = 0; thread < num_threads; ++thread)
    {
      succeeded = succeeded and received_keys[thread * num_positions + i] == expected_key;
      succeeded = succeeded and received_num_less[thread * num_positions + i] == expected_num_less;
      succeeded = succeeded and received_num_equal[thread * num_positions + i] == counts[expected_key];
    }
  }

  if(not succeeded)
  {
    std::cerr << "test_coop_nth_key<" << sizeof(T) << " bytes>(" << n << ", " << lowest << ", " << num_different << ", " << num_counts << ", " << block_size << ", " << num_blocks << ", ...) failed" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_nth_key()
{
  using namespace ubu;

  auto all_of_them = [](auto input)
  {
    return input;
  };

  // grids of one block and of many, with fewer keys than threads and with many keys for each thread
  for(auto [block_size, num_blocks] : {std::pair(32, 1), std::pair(128, 3), std::pair(512, 64)})
  {
    for(int n : {0, 1, 2, 1000, 100000})
    {
      // every key is counted: a thread has a count or none, or several
      test_coop_nth_key<std::uint32_t>(n, 0, 256, 256, block_size, num_blocks, all_of_them, the_grid());
      test_coop_nth_key<std::uint32_t>(n, 0, 2048, 2048, block_size, num_blocks, all_of_them, the_grid());
      test_coop_nth_key<std::uint32_t>(n, 0, 100, 100, block_size, num_blocks, all_of_them, the_grid());

      // every key is the same
      test_coop_nth_key<std::uint32_t>(n, 7, 1, 16, block_size, num_blocks, all_of_them, the_grid());

      // some keys are too large to be counted
      test_coop_nth_key<std::uint32_t>(n, 0, 3000, 2048, block_size, num_blocks, all_of_them, the_grid());
      test_coop_nth_key<std::uint8_t>(n, 0, 256, 16, block_size, num_blocks, all_of_them, the_grid());

      // some keys are negative, and others are too large to be counted
      test_coop_nth_key<int>(n, -5, 30, 16, block_size, num_blocks, all_of_them, the_grid());
      test_coop_nth_key<std::int64_t>(n, -5, 30, 16, block_size, num_blocks, all_of_them, the_grid());

      // there is a single count
      test_coop_nth_key<int>(n, -1, 3, 1, block_size, num_blocks, all_of_them, the_grid());

      // each block finds the keys
      test_coop_nth_key<std::uint32_t>(n, 0, 256, 256, block_size, num_blocks, all_of_them, each_block());
      test_coop_nth_key<std::uint32_t>(n, 0, 3000, 2048, block_size, num_blocks, all_of_them, each_block());
      test_coop_nth_key<int>(n, -5, 30, 16, block_size, num_blocks, all_of_them, each_block());
    }
  }

  // the keys are a view which is not a span of memory
  for(int n : {0, 1, 1000, 100000})
  {
    // a key is a function of a number
    test_coop_nth_key<std::uint32_t>(n, 0, 100000, 256, 128, 3, [](auto input)
    {
      return transform(input, [](std::uint32_t x)
      {
        return x >> 4;
      });
    }, the_grid());

    // some keys do not exist
    test_coop_nth_key<std::uint32_t>(n, 0, 256, 256, 128, 3, [](auto input)
    {
      return filter(input, [](std::uint32_t x)
      {
        return x % 3 == 0;
      });
    }, the_grid());

    // a key is a function of a number, and some numbers do not exist
    test_coop_nth_key<std::uint32_t>(n, 0, 100000, 256, 128, 3, [](auto input)
    {
      return transform(filter(input, [](std::uint32_t x)
      {
        return x % 3 != 0;
      }),
      [](std::uint32_t x)
      {
        return 255 - (x & 0xFF);
      });
    }, the_grid());

    // a key is a function of a number of one vector followed by another, and some numbers do not exist
    test_coop_nth_key<std::uint32_t>(n, 0, 100000, 256, 128, 3, [](auto input)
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
    }, the_grid());
  }
}
