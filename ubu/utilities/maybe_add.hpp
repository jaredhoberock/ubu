#pragma once

#include "../detail/prologue.hpp"

#include <concepts>
#include <functional>
#include <optional>
#include <type_traits>

namespace ubu
{

// returns the result of op on the values of lhs and rhs when each has a value
// otherwise, returns the one of lhs and rhs which has a value, or std::nullopt when neither does
template<class T, std::invocable<T,T> F>
  requires std::convertible_to<T, std::invoke_result_t<F,T,T>>
constexpr std::optional<T> maybe_add(std::optional<T> lhs, std::optional<T> rhs, F op)
{
  if(lhs)
  {
    if(rhs)
    {
      return std::invoke(op, *lhs, *rhs);
    }
    else
    {
      return lhs;
    }
  }

  return rhs;
}

} // end ubu

#include "../detail/epilogue.hpp"

