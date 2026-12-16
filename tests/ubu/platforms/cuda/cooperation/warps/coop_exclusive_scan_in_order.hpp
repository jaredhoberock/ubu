#include <algorithm>
#include <cassert>
#include <cstdint>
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

void test_coop_exclusive_scan_in_order()
{
#if defined(__CUDACC__)
  using namespace ubu;

  std::vector<affine> h_input = make_input(cuda::warp_size);
  device_vector<affine> input(h_input.begin(), h_input.end());
  std::span input_view(input.data(), input.size());

  device_vector<affine> result(cuda::warp_size);
  std::span result_view(result.data(), result.size());

  affine init{7, 11};

  bulk_execute(cuda::device_executor(), ubu::int2(cuda::warp_size, 1), [=](ubu::int2 coord)
  {
    cuda::warp_workspace workspace;
    basic_cooperator warp(coord.x, cuda::warp_size, workspace);

    affine value = input_view[coord.x];
    result_view[coord.x] = coop_exclusive_scan(warp, init, value, then{});
  });

  std::vector<affine> expected(cuda::warp_size);
  affine accumulated = init;
  for(int i = 0; i < cuda::warp_size; ++i)
  {
    expected[i] = accumulated;
    accumulated = then{}(accumulated, h_input[i]);
  }

  assert(std::equal(expected.begin(), expected.end(), result.begin()));
#endif
}
