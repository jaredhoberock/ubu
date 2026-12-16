#include <cassert>
#include <cstdint>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// a collective called with the grid that allocates from its block's workspace
template<ubu::cooperator C>
constexpr void fill_scratch_of_block(C grid)
{
  using namespace ubu;

  auto block = subgroup(grid);

  uninitialized_coop_array<int, decltype(block)> scratch(block, size(block));
  scratch[id(block)] = -1;
  synchronize(block);
}

void test_subgroup_coop_alloca()
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = 64;
  int num_blocks = 2;
  int n = block_size * num_blocks;

  // whether two blocks of two calls of subgroup(grid) got the same memory
  device_vector<int> two_subgroups_same(n, -1);

  // whether a block and its copy got the same memory
  device_vector<int> copy_same(n, -1);

  // whether a block and a reshape of it got the same memory
  device_vector<int> reshape_same(n, -1);

  // what a block's array holds after a collective called with the grid
  device_vector<int> held_after(n, -1);

  std::span two_subgroups_same_view(two_subgroups_same.data(), n);
  std::span copy_same_view(copy_same.data(), n);
  std::span reshape_same_view(reshape_same.data(), n);
  std::span held_after_view(held_after.data(), n);

  ubu::int2 grid_shape(block_size, num_blocks);

  // room in each block's shared memory for two arrays of the block's size
  int block_workspace_size = 2 * dynamic_size_in_bytes_of_coop_alloca(sizeof(int) * block_size);

  cuda::coop_executor ex;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(ex);

  cuda::event after = bulk_execute_with_workspace_after(ex, alloc, before, grid_shape, ubu::int2(block_workspace_size, 0), [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator grid(coord, grid_shape, ws);

    // two blocks from two calls of subgroup(grid) allocate
    {
      auto block = subgroup(grid);
      auto same_block = subgroup(grid);

      uninitialized_coop_array<int, decltype(block)> first(block, size(block));
      uninitialized_coop_array<int, decltype(same_block)> second(same_block, size(same_block));

      two_subgroups_same_view[id(grid)] = first.data() == second.data();
    }

    // a block and its copy allocate
    {
      auto block = subgroup(grid);
      auto copy = block;

      uninitialized_coop_array<int, decltype(block)> first(block, size(block));
      uninitialized_coop_array<int, decltype(copy)> second(copy, size(copy));

      copy_same_view[id(grid)] = first.data() == second.data();
    }

    // a block and a reshape of it allocate
    {
      auto block = subgroup(grid);
      auto reshaped = block.reshape(ubu::int2(block_size / 2, 2));

      uninitialized_coop_array<int, decltype(block)> first(block, size(block));
      uninitialized_coop_array<int, decltype(reshaped)> second(reshaped, size(reshaped));

      reshape_same_view[id(grid)] = first.data() == second.data();
    }

    // a block holds an array across a collective called with the grid
    {
      auto block = subgroup(grid);

      uninitialized_coop_array<int, decltype(block)> held(block, size(block));
      held[id(block)] = 7;
      synchronize(block);

      fill_scratch_of_block(grid);

      held_after_view[id(grid)] = held[id(block)];
    }
  });

  wait(after);

  for(int i = 0; i < n; ++i)
  {
    assert(0 == two_subgroups_same[i]);
    assert(0 == copy_same[i]);
    assert(0 == reshape_same[i]);
    assert(7 == held_after[i]);
  }
#endif
}
