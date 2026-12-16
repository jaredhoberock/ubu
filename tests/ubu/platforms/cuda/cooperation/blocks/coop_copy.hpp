#include <cassert>
#include <iostream>
#include <numeric>
#include <ubu/ubu.hpp>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

void test_coop_copy(int num_warps_per_block, int num_elements_per_thread)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> input(num_elements_per_thread * block_size);
  std::iota(input.begin(), input.end(), 0);
  std::span input_view(input.data(), input.size());

  device_vector<int> result(input.size());
  std::span result_view(result.begin(), result.size());

  bulk_execute(cuda::device_executor(), ubu::int2(block_size, 1), [=](ubu::int2 coord)
  {
    cuda::block_workspace workspace;
    basic_cooperator block(coord.x, block_size, workspace);

    coop_copy(block, input_view, result_view);
  });

  std::vector<int> expected(input.begin(), input.end());
  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_coop_copy(" << num_warps_per_block << ", " << num_elements_per_thread << ") failed" << std::endl;
    assert(false);
  }
#endif
}

// an element that can be moved and cannot be copied
struct move_only
{
  move_only() = default;
  move_only(move_only&&) = default;
  move_only& operator=(move_only&&) = default;

  int value;
};

void test_coop_copy_of_rvalues()
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = 2 * cuda::warp_size;

  device_vector<move_only> input(3 * block_size);
  for(int i = 0; i < int(input.size()); ++i)
  {
    input[i].value = i;
  }
  std::span input_view(input.data(), input.size());

  device_vector<move_only> result(input.size());
  std::span result_view(result.data(), result.size());

  bulk_execute(cuda::device_executor(), ubu::int2(block_size, 1), [=](ubu::int2 coord)
  {
    cuda::block_workspace workspace;
    basic_cooperator block(coord.x, block_size, workspace);

    // the elements of the source are rvalue references, so each is moved to result
    coop_copy(block, as_rvalue(input_view), result_view);
  });

  for(int i = 0; i < int(result.size()); ++i)
  {
    assert(i == result[i].value);
  }
#endif
}

void test_coop_copy()
{
  for(int num_warps_per_block = 1; num_warps_per_block <= 32; ++num_warps_per_block)
  {
    for(int num_elements_per_thread = 1; num_elements_per_thread < 32; ++num_elements_per_thread)
    {
      test_coop_copy(num_warps_per_block, num_elements_per_thread);
    }
  }

  test_coop_copy_of_rvalues();
}
