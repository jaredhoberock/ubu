#pragma once

#include "../../detail/prologue.hpp"

#include "../../tensors/traits/tensor_reference.hpp"
#include "../../tensors/concepts/tensor.hpp"
#include "../../tensors/views/zip.hpp"
#include "../concepts/cooperator.hpp"
#include "coop_for_each.hpp"
#include <concepts>
#include <utility>

namespace ubu
{

template<cooperator C, tensor S, tensor D>
  requires std::assignable_from<tensor_reference_t<D>, tensor_reference_t<S>>
constexpr void coop_copy(C self, S source, D destination)
{
  coop_for_each(self, zip(destination, source), [](auto out_and_in)
  {
    auto&& [out,in] = out_and_in;

    out = std::forward<decltype(in)>(in);
  });
}

} // end ubu

#include "../../detail/epilogue.hpp"

