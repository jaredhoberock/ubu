#pragma once

#include "../../detail/prologue.hpp"

#include "../../tensors/algorithms.hpp"
#include "../../tensors/vectors/vector_like.hpp"
#include "../../tensors/views/crop.hpp"
#include "../../utilities/integrals/ceil_div.hpp"
#include "../concepts/allocating_cooperator.hpp"
#include "../containers/uninitialized_coop_array.hpp"
#include "../primitives/id.hpp"
#include "../primitives/size.hpp"
#include "../primitives/synchronize.hpp"
#include "coop_count_keys.hpp"
#include "coop_exclusive_scan.hpp"
#include <cstdint>
#include <functional>
#include <ranges>
#include <tuple>

namespace ubu
{

// coop_nth_key(group, keys, num_counts, n) finds the key at position n of the keys in ascending order
// each thread of group receives
// 1. that key,
// 2. the number of keys less than it, and
// 3. the number of keys equal to it
//
// the keys are counted as coop_count_keys counts them, with num_counts counters:
// a key which does not exist or has no counter is left out
//
// the group counts the keys with coop_count_keys and scans the counts with coop_exclusive_scan,
// and each thread searches the scanned counts
//
// precondition:
//   * n is less than the number of keys which are counted
//   * the workspace of group has room for two arrays of num_counts counters of 32 bits,
//     each of dynamic_size_in_bytes_of_coop_alloca(num_counts * sizeof(std::uint32_t)) bytes,
//     beside what its coop_count_keys or its coop_exclusive_scan takes, whichever takes more
template<allocating_cooperator C, vector_like K>
[[gnu::always_inline]] constexpr std::tuple<int,std::uint32_t,std::uint32_t> coop_nth_key(C self, K keys, int num_counts, std::uint32_t n)
{
  uninitialized_coop_array<std::uint32_t,C> counts(self, num_counts);
  uninitialized_coop_array<std::uint32_t,C> cumulative_counts(self, num_counts);

  // counts[k] is the number of keys equal to k
  coop_count_keys(self, keys, counts.all());

  // cumulative_counts[k] is the number of keys equal to k or less than it
  // each thread of the group takes a run of consecutive counts: one count or none, when the group has a thread for each count
  int run = ceil_div(num_counts, int(size(self)));
  auto my_counts = ubu::crop(counts.all(), id(self) * run, run);
  auto my_cumulative_counts = ubu::crop(cumulative_counts.all(), id(self) * run, run);

  // this thread sums its run, receives the sum of the runs before its own, and scans its run beginning from it
  std::uint32_t sum = ubu::reduce(my_counts, std::plus{}).value_or(0);
  std::uint32_t num_before = coop_exclusive_scan(self, std::uint32_t(0), sum, std::plus{});
  ubu::inclusive_scan(my_counts, my_cumulative_counts, num_before, std::plus{});
  synchronize(self);

  // the key at position n is the first whose cumulative count is greater than n
  int key = *std::ranges::partition_point(std::views::iota(0, num_counts), [&](int k)
  {
    return cumulative_counts[k] <= n;
  });

  std::tuple<int,std::uint32_t,std::uint32_t> result(key, cumulative_counts[key] - counts[key], counts[key]);

  // the counters are released once every thread has read them
  synchronize(self);

  return result;
}

} // end ubu

#include "../../detail/epilogue.hpp"
