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

// n different numbers in [0, size)
std::vector<int> choose_unique_numbers(int size, int n)
{
  using namespace std;

  vector<int> result(size);
  iota(result.begin(), result.end(), 0);

  // shuffle randomly
  default_random_engine g;
  std::shuffle(result.begin(), result.end(), g);

  // return n numbers
  result.resize(n);

  return result;
}

void test_values(int block_size)
{
#if defined(__CUDACC__)
  using namespace ubu;

  std::vector<affine> h_input = make_input(block_size);
  device_vector<affine> input(h_input.begin(), h_input.end());
  std::span input_view(input.data(), input.size());

  device_vector<affine> result(block_size);
  std::span result_view(result.data(), result.size());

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
    result_view[coord.x] = coop_exclusive_scan(block, init, value, then{});
  });

  std::vector<affine> expected(block_size);
  affine accumulated = init;
  for(int i = 0; i < block_size; ++i)
  {
    expected[i] = accumulated;
    accumulated = then{}(accumulated, h_input[i]);
  }

  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_values(" << block_size << ") failed" << std::endl;
    assert(false);
  }
#endif
}

void test_optionals(int block_size, int num_holes, bool with_init)
{
#if defined(__CUDACC__)
  using namespace ubu;

  std::vector<affine> values = make_input(block_size);
  device_vector<std::optional<affine>> input(values.begin(), values.end());
  std::span input_view(input.data(), input.size());

  // randomly create missing input
  for(auto i : choose_unique_numbers(block_size, num_holes))
  {
    input[i] = std::nullopt;
  }

  device_vector<std::optional<affine>> result(block_size);
  std::span result_view(result.data(), result.size());

  int num_warps = block_size / cuda::warp_size;
  int block_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<affine>) * num_warps);

  std::optional<affine> init = with_init ? std::optional(affine{7, 11}) : std::nullopt;

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              ubu::int2(block_size, 1),
                              ubu::int2(block_workspace_size, 0),
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, block_size, get_local_workspace(ws));

    std::optional value = input_view[coord.x];
    result_view[coord.x] = coop_exclusive_scan(block, init, value, then{});
  });

  std::vector<std::optional<affine>> expected(block_size);
  std::optional<affine> accumulated = init;
  for(int i = 0; i < block_size; ++i)
  {
    expected[i] = accumulated;

    if(input[i])
    {
      accumulated = accumulated ? then{}(*accumulated, *input[i]) : input[i];
    }
  }

  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_optionals(" << block_size << ", " << num_holes << ", " << with_init << ") failed" << std::endl;
    assert(false);
  }
#endif
}

// whole warps of the block have no value: bit w of warps_with_values says whether threads of warp w have values
void test_optionals_of_some_warps(int block_size, std::uint32_t warps_with_values, bool with_init)
{
#if defined(__CUDACC__)
  using namespace ubu;

  std::vector<affine> values = make_input(block_size);
  device_vector<std::optional<affine>> input(values.begin(), values.end());
  std::span input_view(input.data(), input.size());

  for(int i = 0; i < block_size; ++i)
  {
    int warp = i / cuda::warp_size;

    // a warp with values still has some threads without one
    if(not ((warps_with_values >> warp) & 1) or i % 3 == 0)
    {
      input[i] = std::nullopt;
    }
  }

  device_vector<std::optional<affine>> result(block_size);
  std::span result_view(result.data(), result.size());

  int num_warps = block_size / cuda::warp_size;
  int block_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<affine>) * num_warps);

  std::optional<affine> init = with_init ? std::optional(affine{7, 11}) : std::nullopt;

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              ubu::int2(block_size, 1),
                              ubu::int2(block_workspace_size, 0),
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, block_size, get_local_workspace(ws));

    std::optional value = input_view[coord.x];
    result_view[coord.x] = coop_exclusive_scan(block, init, value, then{});
  });

  std::vector<std::optional<affine>> expected(block_size);
  std::optional<affine> accumulated = init;
  for(int i = 0; i < block_size; ++i)
  {
    expected[i] = accumulated;

    if(input[i])
    {
      accumulated = accumulated ? then{}(*accumulated, *input[i]) : input[i];
    }
  }

  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_optionals_of_some_warps(" << block_size << ", " << std::hex << warps_with_values << std::dec << ", " << with_init << ") failed" << std::endl;
    assert(false);
  }
#endif
}

void test_coop_exclusive_scan_in_order()
{
  for(int num_warps = 1; num_warps <= 32; ++num_warps)
  {
    int block_size = num_warps * ubu::cuda::warp_size;

    test_values(block_size);

    test_optionals(block_size, 0, false);
    test_optionals(block_size, 0, true);
    for(int num_holes = 1; num_holes <= block_size; num_holes *= 2)
    {
      test_optionals(block_size, num_holes, false);
      test_optionals(block_size, num_holes, true);
    }
  }

  for(int num_warps : {2, 5, 16, 32})
  {
    int block_size = num_warps * ubu::cuda::warp_size;

    std::vector<std::uint32_t> some_warps = {0x00000000, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA, 0x00FF00FF, 0xFF00FF00};

    for(int w = 0; w < num_warps; ++w)
    {
      // only warp w has values, and only warp w has none
      some_warps.push_back(std::uint32_t(1) << w);
      some_warps.push_back(~(std::uint32_t(1) << w));
    }

    std::mt19937 g;
    for(int i = 0; i < 20; ++i)
    {
      some_warps.push_back(g());
    }

    for(std::uint32_t warps_with_values : some_warps)
    {
      test_optionals_of_some_warps(block_size, warps_with_values, false);
      test_optionals_of_some_warps(block_size, warps_with_values, true);
    }
  }
}

