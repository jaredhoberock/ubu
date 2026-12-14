#pragma once

#include "../../detail/prologue.hpp"

#include "../../utilities/integrals/integral_like.hpp"
#include "coop_alloca.hpp"
#include <utility>

namespace ubu
{
namespace detail
{

template<class T, class S>
concept has_coop_dealloca_member_function = requires(T arg, S s)
{
  arg.coop_dealloca(s);
};

template<class T, class S>
concept has_coop_dealloca_free_function = requires(T arg, S s)
{
  coop_dealloca(arg, s);
};

// this is the type of coop_dealloca
struct dispatch_coop_dealloca
{
  // this dispatch path tries the member function
  template<class T, integral_like S>
    requires has_coop_dealloca_member_function<T&&,S&&>
  constexpr void operator()(T&& arg, S&& s) const
  {
    std::forward<T>(arg).coop_dealloca(dynamic_size_in_bytes_of_coop_alloca(std::forward<S>(s)));
  }

  // this dispatch path tries the free function
  template<class T, integral_like S>
    requires (not has_coop_dealloca_member_function<T&&,S&&>
              and has_coop_dealloca_free_function<T&&,S&&>)
  constexpr void operator()(T&& arg, S&& s) const
  {
    coop_dealloca(std::forward<T>(arg), dynamic_size_in_bytes_of_coop_alloca(std::forward<S>(s)));
  }
};

} // end detail

// coop_dealloca(self, n) gives back the bytes coop_alloca(self, n) took from self's workspace
// n is the count that was given to coop_alloca
constexpr detail::dispatch_coop_dealloca coop_dealloca;

} // end ubu

#include "../../detail/epilogue.hpp"

