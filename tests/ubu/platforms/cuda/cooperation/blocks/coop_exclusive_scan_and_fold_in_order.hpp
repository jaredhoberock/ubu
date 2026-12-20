#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

// the map x -> a*x + b, with unsigned arithmetic
struct affine
{
  std::uint32_t a, b;

  friend bool operator==(const affine&, const affine&) = default;
};

// the map that applies f and then g
struct then
{
  constexpr affine operator()(affine f, affine g) const
  {
    return {f.a * g.a, f.b * g.a + g.b};
  }
};

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// a different map for each element
std::vector<affine> make_input(int n)
{
  std::vector<affine> result(n);

  std::default_random_engine g;
  for(int i = 0; i < n; ++i)
  {
    result[i] = {2u*i + 3u, std::uint32_t(g())};
  }

  return result;
}

void test(int block_size)
{
#if defined(__CUDACC__)
  using namespace ubu;

  std::vector<affine> h_input = make_input(block_size);
  device_vector<affine> input(h_input.begin(), h_input.end());
  std::span input_view(input.data(), input.size());

  // each thread records both of its results
  device_vector<affine> scan(block_size);
  std::span scan_view(scan.data(), scan.size());

  device_vector<affine> fold(block_size);
  std::span fold_view(fold.data(), fold.size());

  int num_warps = block_size / cuda::warp_size;
  int block_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(affine) * num_warps);

  affine init{7, 11};

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              ubu::int2(block_size, 1),
                              ubu::int2(block_workspace_size, 0),
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, block_size, get_local_workspace(ws));

    affine value = input_view[coord.x];

    auto [scan_result, fold_result] = coop_exclusive_scan_and_fold(block, init, value, then{});

    scan_view[coord.x] = scan_result;
    fold_view[coord.x] = fold_result;
  });

  // the maps do not commute, so these results depend on the order in which the operands are combined
  std::vector<affine> expected_scan(block_size);
  affine accumulated = init;
  for(int i = 0; i < block_size; ++i)
  {
    expected_scan[i] = accumulated;
    accumulated = then{}(accumulated, h_input[i]);
  }

  if(not std::equal(expected_scan.begin(), expected_scan.end(), scan.begin()))
  {
    std::cerr << "test(" << block_size << ") failed: scan" << std::endl;
    assert(false);
  }

  // every thread receives the same fold
  std::vector<affine> expected_fold(block_size, accumulated);

  if(not std::equal(expected_fold.begin(), expected_fold.end(), fold.begin()))
  {
    std::cerr << "test(" << block_size << ") failed: fold" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_exclusive_scan_and_fold_in_order()
{
  for(int num_warps = 1; num_warps <= 32; ++num_warps)
  {
    test(num_warps * ubu::cuda::warp_size);
  }
}
