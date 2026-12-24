// make simple_top_k_after.out
//
// calls simple_top_k_after for k of 1 to 4096 on keys of 8, 16, 32 and 64 bits, and compares each element of
// its result with the host's; gives each input to coop_top_k in a workspace that holds ones and ends in guard
// bytes, compares what it copies with the host's and the guard bytes with what they held, and does so in a grid of
// small blocks and in a grid of fewer threads than coop_top_k has buckets
// then measures simple_top_k_after on distinct keys of 32 bits
#include "coop_top_k.hpp"
#include "measure_bandwidth_of_invocation.hpp"
#include "validate.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fmt/core.h>
#include <functional>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <ubu/ubu.hpp>


// this function calculates the dynamic storage requirements of simple_top_k_after outside of a kernel:
// the size in bytes of each block's workspace, and of the grid's
template<class T, ubu::coordinate_of_rank<2> S>
constexpr std::pair<std::size_t,std::size_t> workspace_shape_for_simple_top_k(std::size_t n, std::size_t k, S grid_shape)
{
  auto [block_size, num_blocks] = grid_shape;

  // the kernel needs what its coop_top_k needs
  return dynamic_size_in_bytes_of_coop_top_k<T>(n, k, block_size, num_blocks);
}


// copies the k largest elements of input to result, where k is the size of result:
// in input's order when every element equal to the kth largest is one of them,
// and otherwise the elements greater than the kth largest in input's order, then elements equal to the kth largest
// precondition: 0 < k and k <= the size of input, which meets the preconditions of coop_top_k;
//               the elements are unsigned integers
template<ubu::sized_vector_like I, ubu::sized_vector_like R>
ubu::cuda::event simple_top_k_after(ubu::cuda::coop_executor gpu, ubu::cuda::device_allocator<std::byte> alloc, const ubu::cuda::event& before, I input, R result)
{
  using namespace ubu;
  using T = tensor_element_t<I>;

  // configure kernel launch
  std::pair grid_shape(512_c, 2 * multiprocessor_count(gpu.device()));
  std::pair workspace_shape = workspace_shape_for_simple_top_k<T>(size(input), size(result), grid_shape);

  return bulk_execute_with_workspace_after(gpu, alloc,
                                           before,
                                           grid_shape, workspace_shape,
                                           [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, grid_shape, workspace);

    // copy the largest elements of input to result
    coop_top_k(grid, input, result);
  });
}


template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;


// the host's answer: the k largest in input's order when every element equal to the kth largest is one of them,
// and otherwise the elements greater than the kth largest in input's order, then elements equal to it that make k
template<class T>
std::vector<T> host_top_k(const std::vector<T>& input, std::size_t k)
{
  std::vector<T> sorted(input);
  std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(), std::greater<T>());
  T kth = sorted[k - 1];

  // whether the elements at or above the kth largest are exactly k
  bool no_more_equal = std::size_t(std::ranges::count_if(input, [=](T x)
  {
    return x >= kth;
  })) == k;

  std::vector<T> result;
  for(T x : input)
  {
    if(x > kth or (no_more_equal and x == kth))
    {
      result.push_back(x);
    }
  }

  result.resize(k, kth);

  return result;
}


// a result has this many elements after it, which hold guard before the kernel and after
inline constexpr std::size_t num_guards = 8;

template<class T>
inline constexpr T guard = T(0xa5a5a5a5a5a5a5a5ull);


// throws unless the elements of result are the host's and the elements after them hold guard
template<class T>
void compare_with_host(const std::string& name, const device_vector<T>& result, const std::vector<T>& expected)
{
  for(std::size_t i = 0; i < result.size(); ++i)
  {
    T want = i < expected.size() ? expected[i] : guard<T>;

    if(result[i] != want)
    {
      throw std::runtime_error(fmt::format("{}: element {} of the result is {} and the host's is {}", name, i, result[i], want));
    }
  }
}


// waits for a kernel; when the kernel faults, says which input it had and ends the program
// XXX after a fault the destructors of an event and of a device_vector throw (ubu/platforms/cuda/event.hpp,
//     ubu/platforms/cuda/managed_memory_resource.hpp), which ends the program before main can say anything:
//     nothing is destroyed here
void wait_for(const ubu::cuda::event& kernel, const std::string& name)
{
  try
  {
    kernel.wait();
  }
  catch(std::exception& e)
  {
    std::cout << name << ": " << e.what() << std::endl;
    std::exit(1);
  }
}


// the grid's workspace of in_workspace_of_ones has this many bytes after the bytes coop_top_k needs
inline constexpr std::size_t num_guard_bytes = 4096;


// launches body, which receives the grid, in a grid of the shape given whose workspace holds ones where a launch
// leaves zeros, with room for coop_top_k of n elements of T and a result of k, and guard bytes after that room
// throws when body changes a guard byte
template<class T, ubu::coordinate_of_rank<2> S, class F>
void in_workspace_of_ones(const std::string& name, S grid_shape, std::size_t n, std::size_t k, F body)
{
  using namespace ubu;

  cuda::coop_executor ex;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(ex);

  std::pair workspace_shape = workspace_shape_for_simple_top_k<T>(n, k, grid_shape);

  // the guard bytes follow the bytes of the grid's workspace that coop_top_k needs
  std::size_t num_needed_bytes = workspace_shape.second;
  workspace_shape.second += num_guard_bytes;

  // the kernel copies the guard bytes here after body returns
  device_vector<std::byte> d_guard_bytes(num_guard_bytes, std::byte(0));
  std::span<std::byte> guard_bytes(d_guard_bytes.data(), num_guard_bytes);

  cuda::event after = bulk_execute_with_workspace_after(ex, alloc,
                                                        before,
                                                        grid_shape, workspace_shape,
                                                        [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, grid_shape, workspace);

    {
      // every byte of the grid's workspace is ones
      uninitialized_coop_array<std::byte,decltype(grid)> bytes(grid, workspace_shape.second);

      coop_for_each(grid, bytes.all(), [](std::byte& byte)
      {
        byte = std::byte(0xff);
      });
    }

    body(grid);

    {
      // the guard bytes are the last bytes of the grid's workspace
      uninitialized_coop_array<std::byte,decltype(grid)> bytes(grid, workspace_shape.second);

      coop_copy(grid, drop(bytes.all(), num_needed_bytes), guard_bytes);
    }
  });

  wait_for(after, name);

  for(std::size_t i = 0; i < num_guard_bytes; ++i)
  {
    if(d_guard_bytes[i] != std::byte(0xff))
    {
      throw std::runtime_error(fmt::format("{}: guard byte {} of the grid's workspace was changed", name, i));
    }
  }
}


// runs simple_top_k_after on h_input, compares its result with the host's and counts the input; then gives
// the input to coop_top_k in the kernel's grid with a workspace of ones, and compares what it copies with
// the host's
template<class T>
void test_simple_top_k(const std::vector<T>& h_input, std::size_t k, const std::string& kind, int& num_compared)
{
  using namespace ubu;

  cuda::coop_executor ex;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(ex);

  std::string name = fmt::format("{} of {} {}", k, h_input.size(), kind);
  std::vector<T> expected = host_top_k(h_input, k);

  device_vector<T> d_input(h_input.begin(), h_input.end());
  device_vector<T> d_result(k + num_guards, guard<T>);
  device_vector<T> d_result_of_collective(k + num_guards, guard<T>);

  std::span<const T> input(d_input.data(), d_input.size());
  std::span<T> result(d_result.data(), k);
  std::span<T> result_of_collective(d_result_of_collective.data(), k);

  cuda::event after = simple_top_k_after(ex, alloc, before, input, result);
  wait_for(after, "simple_top_k_after: " + name);

  compare_with_host("simple_top_k_after: " + name, d_result, expected);

  std::string name_of_collective = "coop_top_k in a workspace of ones: " + name;
  std::pair grid_shape(512_c, 2 * multiprocessor_count(ex.device()));

  in_workspace_of_ones<T>(name_of_collective, grid_shape, h_input.size(), k, [=](auto grid)
  {
    coop_top_k(grid, input, result_of_collective);
  });

  compare_with_host(name_of_collective, d_result_of_collective, expected);

  ++num_compared;
}


// a bijection of 32-bit numbers, so that distinct positions give distinct elements
constexpr std::uint32_t mix(std::uint32_t x)
{
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}


// a generator of numbers that needs no <random>
struct generator
{
  std::uint64_t state;

  constexpr std::uint32_t operator()()
  {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return std::uint32_t(state >> 32);
  }
};


// n keys of which num_large, at places a stride of 7919 apart, are large, and the others are below it
// when n is smaller than num_large, every key is large
std::vector<std::uint32_t> keys_with_equal_among_the_largest(std::size_t n, std::size_t num_large, std::uint32_t large, generator& next)
{
  std::vector<std::uint32_t> result(n);
  for(std::size_t i = 0; i < n; ++i) result[i] = next() % large;
  for(std::size_t i = 0, j = 0; j < std::min(n, num_large); i = (i + 7919) % n)
  {
    if(result[i] < large)
    {
      result[i] = large;
      ++j;
    }
  }

  return result;
}


// inputs whose equal keys among the largest are more than the buffer of coop_top_k holds, or just as many
// an input with fewer keys than that has only equal keys
void test_keys_that_fill_the_buffer(std::size_t n, std::size_t k, generator& next, int& num_compared)
{
  std::size_t buffer_size = buffer_size_of_coop_top_k(n, k);

  // equal keys except a few larger ones at random places, fewer than k
  std::vector<std::uint32_t> some_larger(n, 0x12345678u);
  for(std::size_t j = 0; j < k / 2; ++j) some_larger[next() % n] = 0x12345679u + (next() % 3);

  // one more key at or above the kth largest than the buffer holds, and exactly as many; every key when n is smaller
  std::vector<std::uint32_t> one_too_many = keys_with_equal_among_the_largest(n, buffer_size + 1, 0xfff00000u, next);
  std::vector<std::uint32_t> just_enough = keys_with_equal_among_the_largest(n, buffer_size, 0xfff00000u, next);

  test_simple_top_k(some_larger, k, "equal keys except a few larger at random places", num_compared);
  test_simple_top_k(one_too_many, k, "keys with one more equal among the largest than the buffer holds", num_compared);
  test_simple_top_k(just_enough, k, "keys with as many equal among the largest as the buffer holds", num_compared);
}


// inputs whose keys are not 32 bits wide
template<class T>
void test_keys_of_width(std::size_t n, std::size_t k, generator& next, int& num_compared)
{
  std::string width = fmt::format("{}-bit", 8 * sizeof(T));
  T largest = std::numeric_limits<T>::max();

  std::vector<T> random(n), equal(n, T(largest / 3)), ascending(n), two_values(n), narrow_band_at_the_top(n);

  for(std::size_t i = 0; i < n; ++i)
  {
    random[i] = T((std::uint64_t(next()) << 32) | next());
    ascending[i] = T(i);
    two_values[i] = next() % 2 ? largest : T(largest - 1);
    narrow_band_at_the_top[i] = T(largest - next() % 100);
  }

  test_simple_top_k(random, k, width + " uniform random keys", num_compared);
  test_simple_top_k(equal, k, width + " equal keys", num_compared);
  test_simple_top_k(ascending, k, width + " ascending keys", num_compared);
  test_simple_top_k(two_values, k, width + " keys of two values at random places", num_compared);
  test_simple_top_k(narrow_band_at_the_top, k, width + " random keys in a narrow band at the top", num_compared);
}


// coop_top_k of h_input in a grid of the shape given, which is not the kernel's grid
template<class T, ubu::coordinate_of_rank<2> S>
void test_in_grid_of_shape(S grid_shape, const std::vector<T>& h_input, std::size_t k, const std::string& kind, int& num_compared)
{
  using namespace ubu;

  std::size_t n = h_input.size();

  std::vector<T> expected = host_top_k(h_input, k);

  device_vector<T> d_input(h_input.begin(), h_input.end());
  device_vector<T> d_result(k + num_guards, guard<T>);

  std::span<const T> input(d_input.data(), n);
  std::span<T> result(d_result.data(), k);

  auto [block_size, num_blocks] = grid_shape;
  std::string name = fmt::format("coop_top_k in a grid of {} blocks of {} threads: {} of {} {}-bit {}", int(num_blocks), int(block_size), k, n, 8 * sizeof(T), kind);

  in_workspace_of_ones<T>(name, grid_shape, n, k, [=](auto grid)
  {
    coop_top_k(grid, input, result);
  });

  compare_with_host(name, d_result, expected);

  ++num_compared;
}


// coop_top_k in a grid whose blocks have 128 threads, and in a grid of 384 threads, which are fewer than
// coop_top_k has buckets: there each thread scans a run of 6 counts, and the last threads scan fewer or none
template<class T>
void test_other_grids(int& num_compared)
{
  using namespace ubu;

  cuda::coop_executor ex;
  std::pair grid_of_small_blocks(128_c, 2 * multiprocessor_count(ex.device()));
  std::pair grid_of_few_threads(128_c, 3);

  std::size_t n = 1000, k = 37;

  // the leading digit of a small key of 32 or 64 bits is zero, whose counter is the last one
  std::vector<T> distinct(n), small(n);
  for(std::size_t i = 0; i < n; ++i)
  {
    distinct[i] = T(mix(i));
    small[i] = T(mix(i) % 200);
  }

  test_in_grid_of_shape(grid_of_small_blocks, distinct, k, "keys, a bijection of the position", num_compared);
  test_in_grid_of_shape(grid_of_small_blocks, small, k, "keys below 200", num_compared);
  test_in_grid_of_shape(grid_of_few_threads, distinct, k, "keys, a bijection of the position", num_compared);
  test_in_grid_of_shape(grid_of_few_threads, small, k, "keys below 200", num_compared);
}


void test_correctness(bool quick)
{
  std::vector<std::size_t> sizes = {1, 2, 511, 512, 513, 65536, 65537, 100003};
  std::vector<std::size_t> ks = {1, 2, 37, 64, 1000, 1024, 4096};

  if(not quick)
  {
    sizes.insert(sizes.end(), {1048576, 4194309, 16777216});
    ks.insert(ks.end(), {2048, 4095});
  }

  int num_compared = 0;
  std::uint64_t state = 12345;
  auto next = [&]
  {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return std::uint32_t(state >> 32);
  };

  // the kinds after the first twelve take their numbers from a generator of their own
  generator next_of_later_kinds{67890};

  for(std::size_t n : sizes)
  {
    std::vector<std::uint32_t> random(n), distinct(n), ascending(n), descending(n), equal(n, 0x12345678u);
    std::vector<std::uint32_t> below_2_21(n), below_1024(n), narrow_band_at_the_top(n), two_values(n), one_larger(n, 0x12345678u);

    for(std::size_t i = 0; i < n; ++i)
    {
      random[i] = next();
      distinct[i] = mix(i);
      ascending[i] = i;
      descending[i] = n - i;
      below_2_21[i] = next() % (1u << 21);
      below_1024[i] = next() % 1024;
      narrow_band_at_the_top[i] = 0xfffff000u + next() % 1000;
      two_values[i] = next() % 2 ? 0x87654321u : 0x87654320u;
    }

    one_larger[next() % n] = 0x12345679u;

    std::vector<std::size_t> ks_of_n;
    for(std::size_t k : ks) if(k <= n) ks_of_n.push_back(k);
    if(n <= 4096 and std::find(ks_of_n.begin(), ks_of_n.end(), n) == ks_of_n.end()) ks_of_n.push_back(n);

    for(std::size_t k : ks_of_n)
    {
      // about k elements among the largest, of eight values: a little more than k places are drawn at random, and
      // a place may be drawn twice; the others below them
      std::vector<std::uint32_t> ties(n);
      std::size_t num_large = std::min(n, k + std::min(k / 2, n / 256) + 1);
      for(std::size_t i = 0; i < n; ++i) ties[i] = next() % (2047u << 21);
      for(std::size_t j = 0; j < num_large; ++j) ties[next() % n] = 0xfff00000u + (next() % 8);

      // k elements whose first digit is the largest, at places a stride of 7919 apart, and the others below them:
      // the kth largest is the smallest element that survives
      std::vector<std::uint32_t> smallest_survives(n);
      for(std::size_t i = 0; i < n; ++i) smallest_survives[i] = next() % (2047u << 21);
      for(std::size_t i = 0, j = 0; j < k; i = (i + 7919) % n)
      {
        if(smallest_survives[i] < (2047u << 21))
        {
          smallest_survives[i] = (2047u << 21) | (next() & 0x1fffff);
          ++j;
        }
      }

      test_simple_top_k(random, k, "uniform random keys", num_compared);
      test_simple_top_k(distinct, k, "distinct keys, a bijection of the position", num_compared);
      test_simple_top_k(ties, k, "keys with many equal among the largest", num_compared);
      test_simple_top_k(smallest_survives, k, "keys whose kth largest is the smallest survivor", num_compared);
      test_simple_top_k(equal, k, "equal keys", num_compared);
      test_simple_top_k(ascending, k, "ascending keys 0..n-1", num_compared);
      test_simple_top_k(descending, k, "descending keys n..1", num_compared);
      test_simple_top_k(below_2_21, k, "random keys below 2^21", num_compared);
      test_simple_top_k(below_1024, k, "random keys below 1024", num_compared);
      test_simple_top_k(narrow_band_at_the_top, k, "random keys in a narrow band at the top", num_compared);
      test_simple_top_k(two_values, k, "keys of two values at random places", num_compared);
      test_simple_top_k(one_larger, k, "equal keys except one larger at a random place", num_compared);

      test_keys_that_fill_the_buffer(n, k, next_of_later_kinds, num_compared);
      test_keys_of_width<std::uint8_t>(n, k, next_of_later_kinds, num_compared);
      test_keys_of_width<std::uint16_t>(n, k, next_of_later_kinds, num_compared);
      test_keys_of_width<std::uint64_t>(n, k, next_of_later_kinds, num_compared);
    }
  }

  test_other_grids<std::uint8_t>(num_compared);
  test_other_grids<std::uint16_t>(num_compared);
  test_other_grids<std::uint32_t>(num_compared);
  test_other_grids<std::uint64_t>(num_compared);

  fmt::print("simple_top_k_after: {} inputs agree with the host\n", num_compared);
}


// measures simple_top_k_after on distinct keys of 32 bits, a bijection of the position, as the bandwidth of reading
// its input once
double test_performance(std::size_t size, std::size_t k, std::size_t num_trials)
{
  device_vector<std::uint32_t> input(size);
  for(std::size_t i = 0; i < size; ++i)
  {
    input[i] = mix(i);
  }
  device_vector<std::uint32_t> result(k);

  std::span<const std::uint32_t> input_view(input.data(), size);
  std::span<std::uint32_t> result_view(result.data(), k);

  ubu::cuda::coop_executor ex;
  ubu::cuda::device_allocator<std::byte> alloc;

  ubu::cuda::event before = ubu::initial_happening(ex);

  // warmup
  simple_top_k_after(ex, alloc, before, input_view, result_view).wait();

  return measure_bandwidth_of_invocation_in_gigabytes_per_second(num_trials, input_view.size_bytes(), [&]
  {
    simple_top_k_after(ex, alloc, before, input_view, result_view);
  });
}

// these expected performance intervals are in units of percent of theoretical peak bandwidth
// the interval is wide because the quick run's smaller input is read at 0.30 and the full run's at 0.35
performance_expectations_t simple_top_k_after_expectations = {
  {"NVIDIA RTX A5000", {0.28, 0.37}}
};

int main(int argc, char** argv)
{
  // coop_top_k takes a source of fewer than 2^31 elements when rounded up to a whole tile, and 2^28 keys of 32 bits
  // are a gibibyte
  std::size_t performance_size = std::min<std::size_t>(choose_large_problem_size_using_heuristic<std::uint32_t>(1), 1ul << 28);
  std::size_t num_performance_trials = 1000;

  bool quick = false;

  if(argc == 2)
  {
    std::string_view arg(argv[1]);
    if(arg != "quick")
    {
      std::cerr << "Unrecognized argument \"" << arg << "\"" << std::endl;
      return -1;
    }

    quick = true;
    performance_size /= 10;
    num_performance_trials = 30;
  }

  try
  {
    std::cout << "Testing correctness... " << std::flush;
    test_correctness(quick);
    std::cout << "Done." << std::endl;
  }
  catch(std::exception& e)
  {
    std::cout << e.what() << std::endl;
    return 1;
  }

  std::cout << "Testing performance... " << std::flush;
  double bandwidth = test_performance(performance_size, 1024, num_performance_trials);
  std::cout << "Done." << std::endl;

  report_performance(bandwidth_to_performance(bandwidth), simple_top_k_after_expectations);

  std::cout << "OK" << std::endl;

  return 0;
}
