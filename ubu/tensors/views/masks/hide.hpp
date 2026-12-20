#pragma once

#include "../../../detail/prologue.hpp"
#include "../../concepts/tensor.hpp"
#include "../../concepts/view.hpp"
#include "mask.hpp"
#include <utility>

namespace ubu
{

// returns a view of tensor in which no element exists when flag is true, and every element of tensor does otherwise
// it is mask with the same flag for every element
template<tensor T>
constexpr view auto hide(T&& tensor, bool flag)
{
  // each element's flag says whether it exists
  bool exists = not flag;

  return mask(std::forward<T>(tensor), [=](const auto&)
  {
    return exists;
  });
}

} // end ubu

#include "../../../detail/epilogue.hpp"
