#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

void test(int block_size)
{
#if defined(__CUDACC__)
  using namespace ubu;

  device_vector<std::uint32_t> input(block_size);
  std::generate(input.begin(), input.end(), std::default_random_engine());
  std::span input_view(input.data(), input.size());

  // each thread records both of its results
  device_vector<std::uint32_t> scan(block_size);
  std::span scan_view(scan.data(), scan.size());

  device_vector<std::uint32_t> fold(block_size);
  std::span fold_view(fold.data(), fold.size());

  int num_warps = block_size / cuda::warp_size;
  int block_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::uint32_t) * num_warps);

  std::uint32_t init = 13;

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              ubu::int2(block_size, 1),
                              ubu::int2(block_workspace_size, 0),
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, block_size, get_local_workspace(ws));

    std::uint32_t value = input_view[coord.x];

    auto [scan_result, fold_result] = coop_exclusive_scan_and_fold(block, init, value, std::plus{});

    scan_view[coord.x] = scan_result;
    fold_view[coord.x] = fold_result;
  });

  std::vector<std::uint32_t> expected_scan(block_size);
  std::uint32_t cumulative_sum = init;
  for(int i = 0; i < block_size; ++i)
  {
    expected_scan[i] = cumulative_sum;
    cumulative_sum += input[i];
  }

  if(not std::equal(expected_scan.begin(), expected_scan.end(), scan.begin()))
  {
    std::cerr << "test(" << block_size << ") failed: scan" << std::endl;
    assert(false);
  }

  // every thread receives the same fold
  std::vector<std::uint32_t> expected_fold(block_size, cumulative_sum);

  if(not std::equal(expected_fold.begin(), expected_fold.end(), fold.begin()))
  {
    std::cerr << "test(" << block_size << ") failed: fold" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_exclusive_scan_and_fold()
{
  for(int num_warps = 1; num_warps <= 32; ++num_warps)
  {
    test(num_warps * ubu::cuda::warp_size);
  }
}
