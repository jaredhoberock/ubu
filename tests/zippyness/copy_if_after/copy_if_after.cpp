// circle --verbose -O3 -std=c++20 -I../../.. -sm_80 copy_if_after.cpp -lcudart -lfmt -o copy_if_after
#include "measure_bandwidth_of_invocation.hpp"
#include "validate.hpp"
#include <algorithm>
#include <cstdint>
#include <fmt/core.h>
#include <span>
#include <tuple>
#include <vector>
#include <ubu/ubu.hpp>


// sizes receives two numbers: the number of elements of input which were read, and the number copied to result
template<ubu::sized_vector_like I, ubu::sized_vector_like R, ubu::sized_vector_like S, std::predicate<ubu::tensor_element_t<I>> P>
ubu::cuda::event copy_if_after(ubu::cuda::coop_executor gpu, ubu::cuda::device_allocator<std::byte> alloc, const ubu::cuda::event& before, I input, R result, S sizes, P pred)
{
  using namespace ubu;
  using T = tensor_element_t<I>;

  // configure kernel launch: eight blocks on each multiprocessor take the tiles in turn
  auto block_size = 128_c;
  int num_blocks = 8 * multiprocessor_count(gpu.device());

  std::pair shape(block_size, num_blocks);

  // each block's workspace and the grid's have the bytes coop_copy_if takes
  std::pair workspace_shape = cuda::dynamic_size_in_bytes_of_coop_copy_if<T>(std::size(input), block_size);

  return bulk_execute_with_workspace_after(gpu, alloc,
                                           before,
                                           shape, workspace_shape,
                                           [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, shape, workspace);

    // copy the elements of input which satisfy pred to the beginning of result, until result is full
    auto [num_read, num_copied] = cuda::coop_copy_if(grid, input, result, pred);

    // the grid's first thread stores the two sizes
    if(id(grid) == 0)
    {
      sizes[0] = num_read;
      sizes[1] = num_copied;
    }
  });
}

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// mixes the bits of x; an element is mix of its position without the low bit, so a few positions hold the same element
constexpr std::uint32_t mix(std::uint32_t x)
{
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}

// the elements of input that satisfy pred, until there are result_size of them, followed by fill until result_size;
// the number of elements of input read: those before the first that satisfies pred and did not fit; and the number
// of elements copied
template<class T, class P>
std::tuple<std::vector<T>, std::size_t, std::size_t> sequential_copy_if(const std::vector<T>& input, std::size_t result_size, T fill, P pred)
{
  std::vector<T> result;
  result.reserve(result_size);

  // this loop is std::copy_if into a result that can fill
  std::size_t num_read = input.size();
  for(std::size_t i = 0; i < input.size(); ++i)
  {
    if(pred(input[i]))
    {
      if(result.size() == result_size)
      {
        num_read = i;
        break;
      }

      result.push_back(input[i]);
    }
  }

  std::size_t num_copied = result.size();
  result.resize(result_size, fill);

  return {result, num_read, num_copied};
}

template<class P>
void test_copy_if_after(std::size_t n, std::size_t result_size, P pred, const std::string& pred_name)
{
  using namespace std;
  using namespace ubu;

  int fill = -1;
  device_vector<int> input(n);
  for(std::size_t i = 0; i < n; ++i)
  {
    input[i] = int(mix(i) >> 1);
  }
  // the result is followed by elements that nothing may store to
  std::size_t num_guards = 64;
  device_vector<int> result(result_size + num_guards, fill);
  // the sizes begin at a value no right answer has, so a kernel that stores nothing to them fails
  device_vector<std::size_t> sizes(2, n + 1);

  // compute the expected result on the CPU, from the input as it is before the kernel runs
  vector<int> h_input = to_host(input);
  auto [expected, num_read, num_copied] = sequential_copy_if(h_input, result_size, fill, pred);
  expected.resize(result_size + num_guards, fill);

  cuda::coop_executor ex;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(ex);

  // compute the result on the GPU
  copy_if_after(ex, alloc, before, std::span(input), std::span(result).first(result_size), std::span(sizes), pred).wait();

  // check the elements copied, their order, the elements after the result, and both sizes
  std::string name = fmt::format("test_copy_if_after({}, {}, {})", n, result_size, pred_name);
  validate_result(expected, h_input, to_host(result), name);
  validate_result(std::pair(num_read, num_copied), std::pair(sizes[0], sizes[1]), name);
}

void test_correctness(std::size_t max_size, bool verbose = false)
{
  auto is_multiple_of_3 = [](int x){ return x % 3 == 0; };
  auto none = [](int){ return false; };
  auto all = [](int){ return true; };

  for(auto sz: test_sizes(max_size))
  {
    if(verbose)
    {
      std::cout << "test_copy_if_after(" << sz << ")..." << std::flush;
    }

    // every element that passes fits; the result fills; nothing passes; everything passes into a result that fills
    test_copy_if_after(sz, sz, is_multiple_of_3, "multiple of 3");
    test_copy_if_after(sz, sz / 10, is_multiple_of_3, "multiple of 3");
    test_copy_if_after(sz, sz, none, "none");
    test_copy_if_after(sz, sz / 2, all, "all");

    if(verbose)
    {
      std::cout << "OK" << std::endl;
    }
  }
}

double test_performance(std::size_t size, std::size_t num_trials)
{
  device_vector<int> input(size);
  for(std::size_t i = 0; i < size; ++i)
  {
    input[i] = int(mix(i) >> 1);
  }
  device_vector<int> result(size);
  device_vector<std::size_t> sizes(2);

  std::span input_view(input);
  std::span result_view(result);
  std::span sizes_view(sizes);

  auto is_multiple_of_3 = [](int x){ return x % 3 == 0; };

  ubu::cuda::coop_executor ex;
  ubu::cuda::device_allocator<std::byte> alloc;

  ubu::cuda::event before = ubu::initial_happening(ex);

  // warmup
  copy_if_after(ex, alloc, before, input_view, result_view, sizes_view, is_multiple_of_3).wait();

  // the input is read and the elements that pass are written
  std::size_t num_bytes = input_view.size_bytes() + sizes[1] * sizeof(int);

  return measure_bandwidth_of_invocation_in_gigabytes_per_second(num_trials, num_bytes, [&]
  {
    copy_if_after(ex, alloc, before, input_view, result_view, sizes_view, is_multiple_of_3);
  });
}

// these expected performance intervals are in units of percent of theoretical peak bandwidth
// the interval is wide because the quick run's smaller input is copied at 0.77 to 0.79 and the full run's at 0.85
performance_expectations_t copy_if_after_expectations = {
  {"NVIDIA RTX A5000", {0.76, 0.86}}
};

int main(int argc, char** argv)
{
  // coop_copy_if takes a source of fewer than 2^31 elements when rounded up to a whole tile, and 2^28 ints keep the
  // arrays and their copies on the host small
  std::size_t performance_size = std::min<std::size_t>(choose_large_problem_size_using_heuristic<int>(2), 1ul << 28);
  std::size_t num_performance_trials = 1000;
  std::size_t correctness_size = performance_size;

  if(argc == 2)
  {
    std::string_view arg(argv[1]);
    if(arg != "quick")
    {
      std::cerr << "Unrecognized argument \"" << arg << "\"" << std::endl;
      return -1;
    }

    // large enough that each block takes several tiles and the look-back can leave its first window
    correctness_size = 1 << 22;
    performance_size /= 10;
    num_performance_trials = 30;
  }

  std::cout << "Testing correctness... " << std::flush;
  test_correctness(correctness_size, correctness_size > 23456789);
  std::cout << "Done." << std::endl;

  std::cout << "Testing performance... " << std::flush;
  double bandwidth = test_performance(performance_size, num_performance_trials);
  std::cout << "Done." << std::endl;

  report_performance(bandwidth_to_performance(bandwidth), copy_if_after_expectations);

  std::cout << "OK" << std::endl;

  return 0;
}
