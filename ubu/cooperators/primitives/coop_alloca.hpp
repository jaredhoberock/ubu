#pragma once

#include "../../detail/prologue.hpp"

#include "../../places/memory/pointers/pointer_like.hpp"
#include "../../utilities/constant.hpp"
#include "../../utilities/integrals/ceil_div.hpp"
#include "../../utilities/integrals/integral_like.hpp"
#include <cstddef>
#include <utility>

namespace ubu
{


// the number of bytes coop_alloca(self, n) takes from self's workspace
// this is n rounded up to a multiple of alignof(std::max_align_t), in n's type
template<integral_like N>
constexpr integral_like auto dynamic_size_in_bytes_of_coop_alloca(N n)
{
  constexpr constant<int(alignof(std::max_align_t))> alignment;
  return ceil_div(n, alignment) * alignment;
}


namespace detail
{

template<class T, class S>
concept has_coop_alloca_member_function = requires(T arg, S s)
{
  { arg.coop_alloca(s) } -> pointer_like;
};

template<class T, class S>
concept has_coop_alloca_free_function = requires(T arg, S s)
{
  { coop_alloca(arg, s) } -> pointer_like;
};

// this is the type of coop_alloca
struct dispatch_coop_alloca
{
  // this dispatch path tries the member function
  template<class T, integral_like S>
    requires has_coop_alloca_member_function<T&&,S&&>
  constexpr pointer_like auto operator()(T&& arg, S&& s) const
  {
    return std::forward<T>(arg).coop_alloca(dynamic_size_in_bytes_of_coop_alloca(std::forward<S>(s)));
  }

  // this dispatch path tries the free function
  template<class T, integral_like S>
    requires (not has_coop_alloca_member_function<T&&,S&&>
              and has_coop_alloca_free_function<T&&,S&&>)
  constexpr pointer_like auto operator()(T&& arg, S&& s) const
  {
    return coop_alloca(std::forward<T>(arg), dynamic_size_in_bytes_of_coop_alloca(std::forward<S>(s)));
  }
};

} // end detail

// coop_alloca(self, n) returns a pointer to n bytes of self's workspace
// the pointer is aligned to alignof(std::max_align_t) when the workspace begins so aligned
// and everything allocated from it was allocated by coop_alloca
// it takes dynamic_size_in_bytes_of_coop_alloca(n) bytes from the workspace
constexpr detail::dispatch_coop_alloca coop_alloca;

} // end ubu

#include "../../detail/epilogue.hpp"

