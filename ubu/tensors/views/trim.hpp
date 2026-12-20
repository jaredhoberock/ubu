#pragma once

#include "../../detail/prologue.hpp"

#include "../concepts/tensor.hpp"
#include "../concepts/view.hpp"
#include "../coordinates/concepts/congruent.hpp"
#include "../coordinates/traits/zeros.hpp"
#include "../traits/tensor_shape.hpp"
#include "crop.hpp"
#include <utility>

namespace ubu
{

// returns the window of tensor which begins at zero and has the given shape
// the window may reach past the elements of tensor: its elements are the ones tensor has
// precondition: no part of shape is negative
template<tensor T, congruent<tensor_shape_t<T&&>> S>
constexpr view auto trim(T&& tensor, const S& shape)
{
  return crop(std::forward<T>(tensor), constant_zeros<S>(), shape);
}

} // end ubu

#include "../../detail/epilogue.hpp"
