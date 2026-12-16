#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <optional>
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

std::vector<int> choose_unique_numbers(int n)
{
  using namespace std;

  vector<int> result(32);
  iota(result.begin(), result.end(), 0);

  // shuffle randomly
  default_random_engine g;
  std::shuffle(result.begin(), result.end(), g);

  // return n numbers
  result.resize(n);

  return result;
}

void test_values()
{
#if defined(__CUDACC__)
  using namespace ubu;

  std::vector<affine> h_input = make_input(cuda::warp_size);
  device_vector<affine> input(h_input.begin(), h_input.end());
  std::span input_view(input.data(), input.size());

  device_vector<affine> result(cuda::warp_size);
  std::span result_view(result.data(), result.size());

  bulk_execute(cuda::device_executor(), ubu::int2(cuda::warp_size, 1), [=](ubu::int2 coord)
  {
    cuda::warp_workspace workspace;
    basic_cooperator warp(coord.x, cuda::warp_size, workspace);

    affine value = input_view[coord.x];
    result_view[coord.x] = coop_inclusive_scan(warp, value, then{});
  });

  std::vector<affine> expected(cuda::warp_size);
  affine accumulated = h_input[0];
  expected[0] = accumulated;
  for(int i = 1; i < cuda::warp_size; ++i)
  {
    accumulated = then{}(accumulated, h_input[i]);
    expected[i] = accumulated;
  }

  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_values() failed" << std::endl;
    assert(false);
  }
#endif
}

void test_optionals(int num_holes)
{
#if defined(__CUDACC__)
  using namespace ubu;

  std::vector<affine> values = make_input(cuda::warp_size);
  device_vector<std::optional<affine>> input(values.begin(), values.end());
  std::span input_view(input.data(), input.size());

  // randomly create missing input
  for(auto i : choose_unique_numbers(num_holes))
  {
    input[i] = std::nullopt;
  }

  device_vector<std::optional<affine>> result(cuda::warp_size);
  std::span result_view(result.data(), result.size());

  bulk_execute(cuda::device_executor(), ubu::int2(cuda::warp_size, 1), [=](ubu::int2 coord)
  {
    cuda::warp_workspace workspace;
    basic_cooperator warp(coord.x, cuda::warp_size, workspace);

    std::optional value = input_view[coord.x];
    result_view[coord.x] = coop_inclusive_scan(warp, value, then{});
  });

  std::vector<std::optional<affine>> expected(cuda::warp_size);
  std::optional<affine> accumulated;
  for(int i = 0; i < cuda::warp_size; ++i)
  {
    if(input[i])
    {
      accumulated = accumulated ? then{}(*accumulated, *input[i]) : input[i];
    }

    expected[i] = accumulated;
  }

  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_optionals(" << num_holes << ") failed" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_inclusive_scan_in_order()
{
  test_values();

  for(int num_holes = 0; num_holes < ubu::cuda::warp_size; ++num_holes)
  {
    test_optionals(num_holes);
  }
}

