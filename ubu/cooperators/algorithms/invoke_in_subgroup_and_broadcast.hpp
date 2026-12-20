#pragma once

#include "../../detail/prologue.hpp"

#include "../../utilities/integrals/integral_like.hpp"
#include "../concepts/hierarchical_cooperator.hpp"
#include "../primitives/broadcast.hpp"
#include "../primitives/subgroup_and_id.hpp"
#include <concepts>
#include <type_traits>

namespace ubu
{

// invokes f on the subgroup of self whose id is which_subgroup
// returns, to each thread of self, the result of f in the thread of self whose id is broadcaster
template<hierarchical_cooperator C, integral_like S, integral_like B, std::invocable<child_cooperator_t<C>> F>
constexpr std::invoke_result_t<F, child_cooperator_t<C>> invoke_in_subgroup_and_broadcast(C self, S which_subgroup, B broadcaster, F f)
{
  auto [subgroup, subgroup_id] = subgroup_and_id(self);

  std::invoke_result_t<F, child_cooperator_t<C>> result{};
  if(subgroup_id == which_subgroup)
  {
    result = f(subgroup);
  }

  return broadcast(self, broadcaster, result);
}

} // end ubu

#include "../../detail/epilogue.hpp"

