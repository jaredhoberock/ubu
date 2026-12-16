#pragma once

#include "../../detail/prologue.hpp"

#include "../../tensors/traits/tensor_reference.hpp"
#include "../../tensors/concepts/tensor.hpp"
#include "../../tensors/shapes/shape.hpp"
#include "../../tensors/views/repeat.hpp"
#include "../concepts/cooperator.hpp"
#include "coop_copy.hpp"
#include <concepts>

namespace ubu
{

// assigns value to each element of destination
template<cooperator C, tensor D, class T>
  requires std::assignable_from<tensor_reference_t<D>, const T&>
constexpr void coop_fill(C self, D destination, const T& value)
{
  coop_copy(self, ubu::repeat(value, shape(destination)), destination);
}

} // end ubu

#include "../../detail/epilogue.hpp"

