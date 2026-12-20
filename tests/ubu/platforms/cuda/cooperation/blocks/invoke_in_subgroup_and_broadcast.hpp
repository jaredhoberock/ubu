#include <algorithm>
#include <cassert>
#include <iostream>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

void test_invoke_in_subgroup_and_broadcast(int num_warps_per_block, int which_warp, int broadcaster)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> result(block_size, -1);
  std::span result_view(result.data(), result.size());

  // each thread of which_warp counts the times the function is invoked
  device_vector<int> num_invocations(1, 0);
  std::span num_invocations_view(num_invocations.data(), num_invocations.size());

  bulk_execute(cuda::device_executor(), ubu::int2(block_size, 1), [=](ubu::int2 coord)
  {
    cuda::block_workspace workspace;
    basic_cooperator block(coord.x, block_size, workspace);

    result_view[id(block)] = invoke_in_subgroup_and_broadcast(block, which_warp, broadcaster, [=](auto warp)
    {
      if(synchronize_and_count(warp, true) == size(warp) and is_leader(warp))
      {
        num_invocations_view[0] += size(warp);
      }

      // each thread of the warp returns a different result
      return 100 + int(id(warp));
    });
  });

  // the function was invoked by each thread of one warp
  assert(cuda::warp_size == num_invocations[0]);

  // each thread of the block received the result of the broadcaster, when the broadcaster is in which_warp
  // otherwise, each thread received a value-initialized result
  int expected = (broadcaster / cuda::warp_size == which_warp) ? 100 + broadcaster % cuda::warp_size : 0;

  if(not std::all_of(result.begin(), result.end(), [=](int x) { return x == expected; }))
  {
    std::cerr << "test_invoke_in_subgroup_and_broadcast(" << num_warps_per_block << ", " << which_warp << ", " << broadcaster << ") failed" << std::endl;
    assert(false);
  }
#endif
}

void test_invoke_in_subgroup_and_broadcast()
{
  // the first warp and its first thread
  test_invoke_in_subgroup_and_broadcast(1, 0, 0);
  test_invoke_in_subgroup_and_broadcast(4, 0, 0);

  // a later warp and a later thread of it
  test_invoke_in_subgroup_and_broadcast(4, 2, 2 * 32 + 6);
  test_invoke_in_subgroup_and_broadcast(32, 31, 31 * 32 + 31);

  // a broadcaster outside the warp
  test_invoke_in_subgroup_and_broadcast(4, 2, 5);
}
