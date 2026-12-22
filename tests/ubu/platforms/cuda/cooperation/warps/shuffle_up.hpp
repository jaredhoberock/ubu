#include <cassert>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// a value with more than one word
struct two_words
{
  std::uint32_t first;
  std::uint64_t second;

  friend bool operator==(const two_words&, const two_words&) = default;
};

constexpr two_words make_value(int i)
{
  return {std::uint32_t(3 * i + 1), std::uint64_t(i) << 33 | 5};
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

// the thread that thread lane receives from
constexpr int source_of(int lane, int offset)
{
  // a thread with no thread offset before it receives from itself
  return lane < offset ? lane : lane - offset;
}

void test_values(int offset)
{
#if defined(__CUDACC__)
  using namespace ubu;

  device_vector<two_words> result(cuda::warp_size);
  std::span result_view(result.data(), result.size());

  bulk_execute(cuda::device_executor(), ubu::int2(cuda::warp_size, 1), [=](ubu::int2 coord)
  {
    cuda::warp_workspace workspace;
    basic_cooperator warp(coord.x, cuda::warp_size, workspace);

    result_view[coord.x] = cuda::shuffle_up(warp, offset, make_value(coord.x));
  });

  for(int lane = 0; lane < cuda::warp_size; ++lane)
  {
    if(result[lane] != make_value(source_of(lane, offset)))
    {
      std::cerr << "test_values(" << offset << ") failed at thread " << lane << std::endl;
      assert(false);
    }
  }
#endif
}

// many warps shuffle at once, each with its own threads which have a value
void test_optionals(int offset)
{
#if defined(__CUDACC__)
  using namespace ubu;

  std::vector<std::uint32_t> h_has_value = choose_threads_with_values();
  int num_warps = h_has_value.size();

  device_vector<std::uint32_t> has_value(h_has_value.begin(), h_has_value.end());
  std::span has_value_view(has_value.data(), has_value.size());

  device_vector<std::optional<two_words>> result(cuda::warp_size * num_warps);
  std::span result_view(result.data(), result.size());

  bulk_execute(cuda::device_executor(), ubu::int2(cuda::warp_size, num_warps), [=](ubu::int2 coord)
  {
    cuda::warp_workspace workspace;
    basic_cooperator warp(coord.x, cuda::warp_size, workspace);

    int i = coord.y * cuda::warp_size + coord.x;

    std::optional<two_words> value;
    if((has_value_view[coord.y] >> coord.x) & 1)
    {
      value = make_value(i);
    }

    result_view[i] = cuda::shuffle_up(warp, offset, value);
  });

  for(int w = 0; w < num_warps; ++w)
  {
    for(int lane = 0; lane < cuda::warp_size; ++lane)
    {
      int source = source_of(lane, offset);

      std::optional<two_words> expected;
      if((h_has_value[w] >> source) & 1)
      {
        expected = make_value(w * cuda::warp_size + source);
      }

      if(result[w * cuda::warp_size + lane] != expected)
      {
        std::cerr << "test_optionals(" << offset << ") failed at thread " << lane << " of a warp whose threads with a value are " << std::hex << h_has_value[w] << std::endl;
        assert(false);
      }
    }
  }
#endif
}

void test_shuffle_up()
{
  for(int offset = 0; offset < ubu::cuda::warp_size; ++offset)
  {
    test_values(offset);
    test_optionals(offset);
  }
}
