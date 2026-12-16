#pragma once

#include "../../detail/prologue.hpp"

#include "../../tensors/traits/tensor_reference.hpp"
#include "../../tensors/concepts/tensor.hpp"
#include "../../tensors/views/transform.hpp"
#include "../concepts/cooperator.hpp"
#include "coop_copy.hpp"
#include <concepts>
#include <type_traits>

namespace ubu
{

template<cooperator C, tensor I, tensor O, std::invocable<tensor_reference_t<I>> F>
  requires std::assignable_from<tensor_reference_t<O>, std::invoke_result_t<const F&, tensor_reference_t<I>>>
constexpr void coop_transform(C self, I input, O output, F f)
{
  coop_copy(self, transform(input, f), output);
}

} // end ubu

#include "../../detail/epilogue.hpp"

