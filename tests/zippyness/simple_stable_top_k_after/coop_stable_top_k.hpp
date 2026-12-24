#pragma once

// coop_stable_top_k finds the kth largest element a digit at a time with coop_nth_key, and
// copies the elements which win with cuda::coop_copy_if
#include "digits.hpp"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <ubu/ubu.hpp>

// the grainsize coop_stable_top_k gives its copies of elements of type T when its caller gives none:
// the number of consecutive elements each thread holds in registers
//
// XXX the kernels of simple_stable_top_k_after.cpp do not spill to local memory with these
//     a kernel which does more than they do may spill, and needs a smaller grainsize
template<class T>
inline constexpr int default_coop_stable_top_k_grainsize_v = sizeof(T) == 8 ? 7 : 9;


// the buffer of a grid's coop_stable_top_k has room for k elements and a 128th of the source
inline constexpr std::size_t coefficient_for_candidate_buffer = 128;

constexpr std::size_t buffer_size_of_coop_stable_top_k(std::size_t n, std::size_t k)
{
  return k + ubu::ceil_div(n, coefficient_for_candidate_buffer);
}


// this function calculates the dynamic storage requirements of a grid's coop_stable_top_k outside of a kernel
// before we have a cooperator
// it returns the number of bytes of each block's workspace, and the number of bytes of the grid's workspace
template<class T>
constexpr std::pair<std::size_t,std::size_t> dynamic_size_in_bytes_of_coop_stable_top_k(std::size_t n, std::size_t k, std::size_t block_size, std::size_t num_blocks, int grainsize = default_coop_stable_top_k_grainsize_v<T>)
{
  std::pair nth_key = ubu::cuda::dynamic_size_in_bytes_of_coop_nth_key(num_buckets, block_size, num_blocks);

  // XXX TODO the elements of the last copy are survivors with their positions, and coop_copy_if's precondition asks for
  //          room to stage a tile of them in each block's workspace
  //          that copy stages nothing, because neither its source nor its destination is a span of memory, and
  //          the kernel is slower when its blocks' workspaces have that room
  //          dynamic_size_in_bytes_of_coop_copy_if ought to be told what a copy stages
  std::pair copy = ubu::cuda::dynamic_size_in_bytes_of_coop_copy_if<T>(n, block_size, grainsize);

  // a block finds a digit and copies one after the other
  std::size_t block_size_in_bytes = std::max(nth_key.first, copy.first);

  // the grid holds the buffer, and beside it what finding a digit or a copy takes
  std::size_t grid_size_in_bytes = ubu::dynamic_size_in_bytes_of_coop_alloca(buffer_size_of_coop_stable_top_k(n, k) * sizeof(T))
                                 + std::max(nth_key.second, copy.second);

  return {block_size_in_bytes, grid_size_in_bytes};
}


// copies the k largest elements of source to result in source's order, the earliest of those equal to the kth
//
// precondition:
//   * k is the size of result, and 0 < k <= size(source)
//   * every element of source exists
//   * source has fewer than 2^31 elements when its size is rounded up to a whole tile of coop_copy_if
//   * result does not overlap source
//   * the size of each block of grid is a multiple of 32
//   * the workspace of each block of grid and the workspace of grid have the numbers of bytes
//     dynamic_size_in_bytes_of_coop_stable_top_k returns for the same grainsize
template<ubu::cuda::cooperative_grid_like G, ubu::sized_vector_like S, ubu::span_like R, int N = default_coop_stable_top_k_grainsize_v<ubu::tensor_element_t<S>>>
  requires std::unsigned_integral<ubu::tensor_element_t<S>>
[[gnu::always_inline]] constexpr void coop_stable_top_k(G grid, S source, R result, ubu::constant<N> grainsize = {})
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
  uninitialized_coop_array<T,G,size_type> buffer(grid, buffer_size_of_coop_stable_top_k(size(source), k));

  // the survivors are the elements kept in the buffer, then the elements of source not read into it
  // before a digit is read, nothing is kept and no element is read
  auto survivors = concat(trim(buffer.all(), size_type(0)), drop(elements, size_type(0)));

  // the kth largest element is one of the candidates: the survivors whose leading digits are cutoff's
  // before a digit is read, cutoff's digits are zeros, every element is a candidate and none is greater than them all
  T cutoff = 0;
  size_type num_greater = 0;

  // read every digit, the leading digit first
  #pragma unroll
  for(int d = 0; d < num_digits<T>; ++d)
  {
    // the candidates are the survivors whose digits above digit d are cutoff's
    auto candidates = filter(survivors, [=](T element)
    {
      return digits_above<T>(element, d) == digits_above<T>(cutoff, d);
    });

    // the kth largest is the candidate at position k - num_greater - 1 when the candidates are ordered from the largest
    // find the bucket of its digit d, the number of candidates in the buckets before it, and the number in it
    auto [bucket, num_before, num_in_bucket] = coop_nth_key(grid, transform(candidates, [=](T candidate)
    {
      return largest_first(digit_of<T>(candidate, d));
    }), num_buckets, k - num_greater - 1);

    // that bucket's elements are the candidates now, and the buckets before it hold greater elements
    cutoff = with_digit<T>(cutoff, d, largest_first(bucket));
    num_greater += num_before;

    // when the survivors do not fit in the buffer and the greater elements and the candidates do, keep those there
    if(shape(survivors) > buffer.size() and num_greater + num_in_bucket <= buffer.size())
    {
      auto [num_read, num_kept] = cuda::coop_copy_if(grid, elements, buffer.all(), [=](T element)
      {
        return element >= cutoff;
      }, grainsize);

      survivors = concat(trim(buffer.all(), size_type(num_kept)), drop(elements, size_type(num_read)));
    }
  }

  // cutoff is the kth largest: num_greater survivors are greater than it, and the earliest k - num_greater of those
  // equal to it win
  // find the first loser: where a copy of the survivors equal to cutoff into room for the winners stops reading
  auto [first_loser, _] = cuda::coop_copy_if(grid, survivors, discard(k - num_greater), [=](T element)
  {
    return element == cutoff;
  }, grainsize);

  // copy the survivors greater than the kth largest, and those equal to it before the first loser
  // the source is each survivor with its position, and the destination keeps the survivor and discards its position
  // a position has 64 bits beside a key of 64 bits and 32 bits beside any other, so that a pair of a position and
  // a key of 32 or 64 bits has no padding
  using position_type = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
  auto positioned_survivors = transform(enumerate(survivors), [](auto position_and_element)
  {
    auto [position, element] = position_and_element;
    return std::pair<position_type,T>(position, element);
  });

  cuda::coop_copy_if(grid, positioned_survivors, zip(discard(k), result), [=](std::pair<position_type,T> position_and_element)
  {
    auto [position, element] = position_and_element;
    return element > cutoff or (element == cutoff and position < first_loser);
  }, grainsize);
}
