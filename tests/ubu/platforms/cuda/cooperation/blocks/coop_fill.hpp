#include <algorithm>
#include <cassert>
#include <iostream>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

void test_coop_fill(int num_warps_per_block, int n)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> result(n, 0);
  std::span result_view(result.data(), result.size());

  bulk_execute(cuda::device_executor(), ubu::int2(block_size, 1), [=](ubu::int2 coord)
  {
    cuda::block_workspace workspace;
    basic_cooperator block(coord.x, block_size, workspace);

    coop_fill(block, result_view, 7);
  });

  if(not std::all_of(result.begin(), result.end(), [](int x) { return x == 7; }))
  {
    std::cerr << "test_coop_fill(" << num_warps_per_block << ", " << n << ") failed" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_fill()
{
  for(int num_warps_per_block : {1, 3, 32})
  {
    for(int n : {1, 31, 32, 33, 1000, 4097})
    {
      test_coop_fill(num_warps_per_block, n);
    }
  }
}

