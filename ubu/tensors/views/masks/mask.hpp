#pragma once

#include "../../../detail/prologue.hpp"
#include "../../concepts/tensor.hpp"
#include "../../concepts/view.hpp"
#include "../../concepts/viewable_tensor.hpp"
#include "../all.hpp"
#include "masked_view.hpp"
#include <utility>

namespace ubu
{
namespace detail
{

template<class T, class M>
concept has_mask_member_function = requires(T t, M m)
{
  { t.mask(m) } -> view;
};

template<class T, class M>
concept has_mask_free_function = requires(T t, M m)
{
  { mask(t,m) } -> view;
};

struct dispatch_mask
{
  template<class T, class M>
    requires has_mask_member_function<T&&,M&&>
  constexpr view auto operator()(T&& t, M&& m) const
  {
    return std::forward<T>(t).mask(std::forward<M>(m));
  }

  template<class T, class M>
    requires (not has_mask_member_function<T&&,M&&>
              and has_mask_free_function<T&&,M&&>)
  constexpr view auto operator()(T&& t, M&& m) const
  {
    return mask(std::forward<T>(t), std::forward<M>(m));
  }

  // the default is a view of t in which an element exists where t's does and its flag exists and is true
  // flags may be a tensor of t's shape, or a function of a coordinate
  template<tensor T, class M>
    requires (not has_mask_member_function<T&&,M&&>
              and not has_mask_free_function<T&&,M&&>
              and (viewable_tensor<M> or not tensor<M>)
              and flags_for<M,T>)
  constexpr view auto operator()(T&& t, M&& flags) const
  {
    if constexpr (viewable_tensor<M>)
    {
      return masked_view(all(std::forward<T>(t)), all(std::forward<M>(flags)));
    }
    else
    {
      // when flags is not a tensor (it could be an invocable), we don't call all(flags)
      return masked_view(all(std::forward<T>(t)), std::forward<M>(flags));
    }
  }
};

} // end detail

constexpr inline detail::dispatch_mask mask;

} // end ubu

#include "../../../detail/epilogue.hpp"

