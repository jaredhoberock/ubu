#pragma once

// coop_top_k reads a digit at a time with coop_count_keys and coop_exclusive_scan until it finds the k largest elements
// or the kth largest, copies elements with cuda::coop_copy_if, and fills what is left of its result with coop_fill
#include "digits.hpp"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ranges>
#include <utility>
#include <ubu/ubu.hpp>

// the grainsize coop_top_k gives its copies of elements of type T when its caller gives none:
// the number of consecutive elements each thread holds in registers
//
// XXX the kernels of simple_top_k_after.cpp do not spill to local memory with these
//     a kernel which does more than they do may spill, and needs a smaller grainsize
template<class T>
inline constexpr int default_coop_top_k_grainsize_v = sizeof(T) == 8 ? 7 : 13;


// the buffer of a grid's coop_top_k has room for k elements and a 128th of the source
inline constexpr std::size_t coefficient_for_candidate_buffer = 128;

constexpr std::size_t buffer_size_of_coop_top_k(std::size_t n, std::size_t k)
{
  return k + ubu::ceil_div(n, coefficient_for_candidate_buffer);
}


// this function calculates the dynamic storage requirements of a grid's coop_top_k outside of a kernel
// before we have a cooperator
// it returns the number of bytes of each block's workspace, and the number of bytes of the grid's workspace
template<class T>
constexpr std::pair<std::size_t,std::size_t> dynamic_size_in_bytes_of_coop_top_k(std::size_t n, std::size_t k, std::size_t block_size, std::size_t num_blocks, int grainsize = default_coop_top_k_grainsize_v<T>)
{
  std::pair count = ubu::cuda::dynamic_size_in_bytes_of_coop_count_keys(num_buckets);
  std::pair scan = ubu::cuda::dynamic_size_in_bytes_of_coop_exclusive_scan<std::uint32_t>(block_size, num_blocks);
  std::pair copy = ubu::cuda::dynamic_size_in_bytes_of_coop_copy_if<T>(n, block_size, grainsize);

  // a block counts, scans and copies one after the other
  std::size_t block_size_in_bytes = std::max({count.first, scan.first, copy.first});

  // the grid holds the buffer, the counts of a digit and their cumulative counts, and beside them what its count, its scan or its copy takes
  std::size_t grid_size_in_bytes = ubu::dynamic_size_in_bytes_of_coop_alloca(buffer_size_of_coop_top_k(n, k) * sizeof(T))
                                 + 2 * ubu::dynamic_size_in_bytes_of_coop_alloca(num_buckets * sizeof(std::uint32_t))
                                 + std::max({count.second, scan.second, copy.second});

  return {block_size_in_bytes, grid_size_in_bytes};
}


// copies the k largest elements of source to result
//
// when every element of source equal to the kth largest is one of them, they are in source's order
// otherwise the elements greater than the kth largest come first, in source's order, and elements equal to it follow
//
// precondition:
//   * k is the size of result, and 0 < k <= size(source)
//   * every element of source exists
//   * source has fewer than 2^31 elements when its size is rounded up to a whole tile of coop_copy_if
//   * result does not overlap source
//   * the size of each block of grid is a multiple of 32
//   * the workspace of each block of grid and the workspace of grid have the numbers of bytes
//     dynamic_size_in_bytes_of_coop_top_k returns for the same grainsize
template<ubu::cuda::cooperative_grid_like G, ubu::sized_vector_like S, ubu::span_like R, int N = default_coop_top_k_grainsize_v<ubu::tensor_element_t<S>>>
  requires std::unsigned_integral<ubu::tensor_element_t<S>>
[[gnu::always_inline]] constexpr void coop_top_k(G grid, S source, R result, ubu::constant<N> grainsize = {})
{
  using namespace ubu;
  using T = tensor_element_t<S>;

  // source has fewer than 2^31 elements, so 32 bits hold every size, position and count below
  // a std::size_t takes two registers, and the kernel keeps values made from its sizes across every digit
  using size_type = std::uint32_t;

  size_type k = size(result);

  // the elements of source, in a view whose size has 32 bits
  auto elements = trim(source, size_type(size(source)));

  // the buffer has room for k elements and a 128th of source
  uninitialized_coop_array<T,G,size_type> buffer(grid, buffer_size_of_coop_top_k(size(source), k));

  // the survivors are the elements kept in the buffer, then the elements of source not read into it
  // before a digit is read, nothing is kept and no element is read
  auto survivors = concat(trim(buffer.all(), size_type(0)), drop(elements, size_type(0)));

  // the kth largest element is one of the candidates: the survivors whose leading digits are cutoff's
  // before a digit is read, cutoff's digits are zeros, every element is a candidate and none is greater than them all
  T cutoff = 0;
  size_type num_greater = 0;

  // the k largest are found once the greater elements and the candidates are k elements: the digits left would not change them
  bool found_k_largest = false;

  // read digits until then, the leading digit first
  #pragma unroll
  for(int d = 0; d < num_digits<T> and not found_k_largest; ++d)
  {
    uninitialized_coop_array<std::uint32_t,G> counts(grid, num_buckets);
    uninitialized_coop_array<std::uint32_t,G> cumulative_counts(grid, num_buckets);

    // the candidates are the survivors whose digits above digit d are cutoff's
    auto candidates = filter(survivors, [=](T element)
    {
      return digits_above<T>(element, d) == digits_above<T>(cutoff, d);
    });

    // count the candidates by digit d, the largest digit first
    coop_count_keys(grid, transform(candidates, [=](T candidate)
    {
      return largest_first(digit_of<T>(candidate, d));
    }), counts.all());

    // cumulative_counts[b] is the number of candidates in bucket b or a bucket before it
    // each thread of grid takes a run of consecutive counts: one count or none, when grid has a thread for each bucket
    int run = ceil_div(num_buckets, int(size(grid)));
    auto my_counts = crop(counts.all(), id(grid) * run, run);
    auto my_cumulative_counts = crop(cumulative_counts.all(), id(grid) * run, run);

    // this thread sums its run, receives the sum of the runs before its own, and scans its run beginning from it
    std::uint32_t sum = reduce(my_counts, std::plus{}).value_or(0);
    std::uint32_t num_before = coop_exclusive_scan(grid, std::uint32_t(0), sum, std::plus{});
    inclusive_scan(my_counts, my_cumulative_counts, num_before, std::plus{});
    synchronize(grid);

    // the kth largest is in the first bucket where that number reaches its rank among the candidates
    int bucket = *std::ranges::partition_point(std::views::iota(0, num_buckets), [&](int b)
    {
      return cumulative_counts[b] < k - num_greater;
    });

    // that bucket's elements are the candidates now, and the buckets before it hold greater elements
    cutoff = with_digit<T>(cutoff, d, largest_first(bucket));
    num_greater += cumulative_counts[bucket] - counts[bucket];
    found_k_largest = num_greater + counts[bucket] == k;

    // when the survivors do not fit in the buffer and the greater elements and the candidates do, keep those there
    if(shape(survivors) > buffer.size() and num_greater + counts[bucket] <= buffer.size())
    {
      auto [num_read, num_kept] = cuda::coop_copy_if(grid, elements, buffer.all(), [=](T element)
      {
        return element >= cutoff;
      }, grainsize);

      survivors = concat(trim(buffer.all(), size_type(num_kept)), drop(elements, size_type(num_read)));
    }

    // the counters are released once every thread has read them
    synchronize(grid);
  }

  if(found_k_largest)
  {
    // the survivors at or above cutoff are the k largest
    cuda::coop_copy_if(grid, survivors, result, [=](T element)
    {
      return element >= cutoff;
    }, grainsize);
  }
  else
  {
    // every digit was read: cutoff is the kth largest, and num_greater survivors are greater than it
    // copy them to the beginning of result
    if(num_greater > 0)
    {
      cuda::coop_copy_if(grid, survivors, trim(result, num_greater), [=](T element)
      {
        return element > cutoff;
      }, grainsize);
    }

    // the rest of result are elements equal to the kth largest
    coop_fill(grid, drop(result, num_greater), cutoff);
  }
}
