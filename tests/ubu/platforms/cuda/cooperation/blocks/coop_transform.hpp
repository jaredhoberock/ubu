#include <algorithm>
#include <cassert>
#include <iostream>
#include <ubu/ubu.hpp>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

void test_coop_transform(int num_warps_per_block, int num_elements_per_thread)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<ubu::int2> input(num_elements_per_thread * block_size);
  for(int i = 0; i < int(input.size()); ++i)
  {
    input[i] = ubu::int2(i, 2 * i);
  }
  std::span input_view(input.data(), input.size());

  device_vector<int> result(input.size());
  std::span result_view(result.data(), result.size());

  bulk_execute(cuda::device_executor(), ubu::int2(block_size, 1), [=](ubu::int2 coord)
  {
    cuda::block_workspace workspace;
    basic_cooperator block(coord.x, block_size, workspace);

    // the function's result can be assigned to an element of result, but its argument cannot
    coop_transform(block, input_view, result_view, [](ubu::int2 element)
    {
      return element.x + element.y;
    });
  });

  std::vector<int> expected(input.size());
  std::transform(input.begin(), input.end(), expected.begin(), [](ubu::int2 element)
  {
    return element.x + element.y;
  });

  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_coop_transform(" << num_warps_per_block << ", " << num_elements_per_thread << ") failed" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_transform()
{
  for(int num_warps_per_block = 1; num_warps_per_block <= 32; ++num_warps_per_block)
  {
    for(int num_elements_per_thread = 1; num_elements_per_thread < 32; ++num_elements_per_thread)
    {
      test_coop_transform(num_warps_per_block, num_elements_per_thread);
    }
  }
}

