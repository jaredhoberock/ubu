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

// for each of many warps, a word whose bit i says whether thread i of the warp has a value
std::vector<std::uint32_t> choose_threads_with_values()
{
  std::vector<std::uint32_t> result = {0x00000000, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA, 0x0000FFFF, 0xFFFF0000, 0x80000001, 0x00018000};

  for(int i = 0; i < 32; ++i)
  {
    // only thread i has a value, only thread i has none, the threads up to i have one, and the threads from i on have one
    result.push_back(std::uint32_t(1) << i);
    result.push_back(~(std::uint32_t(1) << i));
    result.push_back(0xFFFFFFFF >> i);
    result.push_back(0xFFFFFFFF << i);
  }

  std::mt19937 g;
  for(int i = 0; i < 1000; ++i)
  {
    result.push_back(g());
  }

  return result;
}

// many warps scan at once, each with its own threads which have a value
void test_optionals_of_many_warps()
{
#if defined(__CUDACC__)
  using namespace ubu;

  std::vector<std::uint32_t> h_has_value = choose_threads_with_values();
  int num_warps = h_has_value.size();

  device_vector<std::uint32_t> has_value(h_has_value.begin(), h_has_value.end());
  std::span has_value_view(has_value.data(), has_value.size());

  std::vector<affine> h_input = make_input(cuda::warp_size * num_warps);
  device_vector<affine> input(h_input.begin(), h_input.end());
  std::span input_view(input.data(), input.size());

  device_vector<std::optional<affine>> result(cuda::warp_size * num_warps);
  std::span result_view(result.data(), result.size());

  bulk_execute(cuda::device_executor(), ubu::int2(cuda::warp_size, num_warps), [=](ubu::int2 coord)
  {
    cuda::warp_workspace workspace;
    basic_cooperator warp(coord.x, cuda::warp_size, workspace);

    int i = coord.y * cuda::warp_size + coord.x;

    std::optional<affine> value;
    if((has_value_view[coord.y] >> coord.x) & 1)
    {
      value = input_view[i];
    }

    result_view[i] = coop_inclusive_scan(warp, value, then{});
  });

  for(int w = 0; w < num_warps; ++w)
  {
    std::optional<affine> accumulated;
    for(int lane = 0; lane < cuda::warp_size; ++lane)
    {
      int i = w * cuda::warp_size + lane;

      if((h_has_value[w] >> lane) & 1)
      {
        accumulated = accumulated ? then{}(*accumulated, h_input[i]) : h_input[i];
      }

      if(result[i] != accumulated)
      {
        std::cerr << "test_optionals_of_many_warps() failed at thread " << lane << " of a warp whose threads with a value are " << std::hex << h_has_value[w] << std::endl;
        assert(false);
      }
    }
  }
#endif
}

void test_coop_inclusive_scan_in_order()
{
  test_values();

  for(int num_holes = 0; num_holes <= ubu::cuda::warp_size; ++num_holes)
  {
    test_optionals(num_holes);
  }

  test_optionals_of_many_warps();
}

