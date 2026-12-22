#pragma once

#include "../../detail/prologue.hpp"

#include "../../tensors/coordinates/concepts/coordinate.hpp"
#include "../../tensors/shapes/shape.hpp"
#include "../../tensors/traits/tensor_element.hpp"
#include "../../tensors/vectors/span_like.hpp"
#include "../../tensors/vectors/vector_like.hpp"
#include "../../tensors/views/repeat.hpp"
#include "../concepts/cooperator.hpp"
#include "coop_accumulate_by_coord.hpp"
#include "coop_fill.hpp"
#include "cyclic_share.hpp"
#include <concepts>
#include <cstdint>
#include <utility>

namespace ubu
{
namespace detail
{

template<class C, class K, class D>
concept has_coop_count_keys_member_function = requires(C self, K keys, D counts)
{
  std::forward<C>(self).coop_count_keys(std::forward<K>(keys), std::forward<D>(counts));
};

template<class C, class K, class D>
concept has_coop_count_keys_free_function = requires(C self, K keys, D counts)
{
  coop_count_keys(std::forward<C>(self), std::forward<K>(keys), std::forward<D>(counts));
};

template<class C, class K, class D>
concept has_coop_count_keys_customization = has_coop_count_keys_member_function<C,K,D> or has_coop_count_keys_free_function<C,K,D>;

// XXX TODO counts is required to be a contiguous span of 32 bit counters because that is what
//          coop_accumulate_by_coord adds to
template<class C, class K, class D>
concept can_coop_count_keys =
  has_coop_count_keys_customization<C,K,D>
  or (cooperator<C>
      and vector_like<K>
      and span_like<D>
      and std::same_as<tensor_element_t<D>, std::uint32_t>
      and coordinate_for<tensor_element_t<K>, D>)
;


struct dispatch_coop_count_keys
{
  template<class C, class K, class D>
    requires can_coop_count_keys<C,K,D>
  constexpr void operator()(C self, K keys, D counts) const
  {
    if constexpr (has_coop_count_keys_member_function<C,K,D>)
    {
      self.coop_count_keys(keys, counts);
    }
    else if constexpr (has_coop_count_keys_free_function<C,K,D>)
    {
      coop_count_keys(self, keys, counts);
    }
    else
    {
      // the counts begin at zero
      coop_fill(self, counts, 0);

      // each thread adds one to the count of each key of its share
      auto my_keys = ubu::cyclic_share(self, keys);

      ubu::coop_accumulate_by_coord(self, ubu::repeat(std::uint32_t(1), shape(my_keys)), my_keys, counts);
    }
  }
};

} // end detail


// coop_count_keys(group, keys, counts) counts the keys which exist
// when it returns, counts[k] is the number of keys which equal k, and each thread of group may read every count
//
// a key is a coordinate of counts, so the size of counts is the number of different keys which have a count
// a key which has no count is not counted
// what counts held before is not kept
//
// a group customizes coop_count_keys with a member function or a free function
// by default, each thread adds one to the count of each key of its share with coop_accumulate_by_coord
//
// precondition:
//   * counts does not overlap keys
//   * every thread of group reaches the memory of counts
inline constexpr detail::dispatch_coop_count_keys coop_count_keys;


} // end ubu

#include "../../detail/epilogue.hpp"
