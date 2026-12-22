#pragma once

#include "../../detail/prologue.hpp"
#include "../../utilities/integrals/ceil_div.hpp"
#include "../../utilities/maybe_add.hpp"
#include "../concepts/allocating_cooperator.hpp"
#include "../concepts/hierarchical_cooperator.hpp"
#include "../containers/uninitialized_coop_array.hpp"
#include "../primitives/id.hpp"
#include "../primitives/is_leader.hpp"
#include "../primitives/subgroup.hpp"
#include "../primitives/subgroup_count.hpp"
#include "../primitives/subgroup_id.hpp"
#include "../primitives/subgroup_size.hpp"
#include "../primitives/synchronize.hpp"
#include <algorithm>
#include <concepts>
#include <optional>

namespace ubu
{
namespace detail
{


template<allocating_cooperator C, class T, std::invocable<T,T> F>
  requires hierarchical_cooperator<C>
constexpr std::optional<T> coop_reduce_subgroups(C group, std::optional<T> value, F binary_op)
{
  // each subgroup does a reduction and sends the result to the subgroup leader
  // the result has no value when no thread of the subgroup has one
  value = coop_reduce(subgroup(group), value, binary_op);

  // a shared communication buffer to gather to the 0th subgroup
  // it has an element for each subgroup's result
  uninitialized_coop_array<std::optional<T>,C> buffer(group, subgroup_count(group));

  // each subgroup leader stores its subgroup's result, whether or not the result has a value
  if(is_leader(subgroup(group)))
  {
    buffer[subgroup_id(group)] = value;
  }

  synchronize(group);

  // each thread of subgroup 0 reduces a run of consecutive results,
  // so that the results are combined in the order of their subgroups
  std::optional<T> result;

  if(subgroup_id(group) == 0)
  {
    // the ceil_div is like the parent/child subgroup branching factor ratio
    int run_size = ceil_div(int(subgroup_count(group)), int(subgroup_size(group)));

    // the threads of subgroup 0 are the first threads of the group
    int first = int(id(group)) * run_size;
    int last = std::min(first + run_size, int(subgroup_count(group)));

    for(int i = first; i < last; ++i)
    {
      result = maybe_add(result, buffer[i], binary_op);
    }
  }

  return result;
}


} // end detail


// each thread of self gives a value or nothing
// the leader of self receives the values combined in the order of their threads, and every other thread receives nothing
// the leader receives nothing when no thread gives a value
//
// precondition:
//   * binary_op is associative
//   * the workspace of self has room for a std::optional<T> for each subgroup of self,
//     and so does the workspace of each subgroup which has subgroups of its own
template<allocating_cooperator C, class T, std::invocable<T,T> F>
  requires hierarchical_cooperator<C>
constexpr std::optional<T> coop_reduce(C self, std::optional<T> value, F binary_op)
{
  value = detail::coop_reduce_subgroups(self, value, binary_op);

  if(subgroup_id(self) == 0)
  {
    value = coop_reduce(subgroup(self), value, binary_op);
  }

  return value;
}


} // end ubu

#include "../../detail/epilogue.hpp"

