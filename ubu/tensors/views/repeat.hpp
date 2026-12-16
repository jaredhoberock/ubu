#pragma once

#include "../../detail/prologue.hpp"

#include "../concepts/view.hpp"
#include "../coordinates/concepts/coordinate.hpp"
#include "tabulate.hpp"

namespace ubu
{

// repeat(value, shape) returns a view of the given shape whose every element is value
template<class T, coordinate S>
constexpr view auto repeat(const T& value, const S& shape)
{
  return ubu::tabulate(shape, [=](auto)
  {
    return value;
  });
}

} // end ubu

#include "../../detail/epilogue.hpp"

