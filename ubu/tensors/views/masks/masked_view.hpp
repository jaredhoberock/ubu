#pragma once

#include "../../../detail/prologue.hpp"
#include "../../concepts/tensor.hpp"
#include "../../concepts/view.hpp"
#include "../../coordinates/concepts/coordinate.hpp"
#include "../../coordinates/element.hpp"
#include "../../element_exists.hpp"
#include "../../shapes/shape.hpp"
#include "../../traits/tensor_coordinate.hpp"
#include "../view_base.hpp"
#include <concepts>
#include <type_traits>

namespace ubu
{
namespace detail
{

// M has a flag for each element of T when it has an element which converts to bool at each coordinate of T
// M may be a tensor of flags, or a function of a coordinate
template<class M, class T>
concept flags_for =
  tensor<T>
  and requires(M flags, tensor_coordinate_t<T> coord)
  {
    { element(flags, coord) } -> std::convertible_to<bool>;
    element_exists(flags, coord);
  }
;

} // end detail


// a view of a tensor in which an element exists where the tensor's does and its flag exists and is true
// each element is at the coordinate it has in the tensor
template<view T, class M>
  requires (std::is_trivially_copy_constructible_v<M> and detail::flags_for<M,T> and (view<M> or not tensor<M>))
class masked_view : public view_base
{
  public:
    // precondition: when flags is a tensor, shape(flags) == shape(tensor)
    constexpr masked_view(T tensor, M flags)
      : tensor_{tensor}, flags_{flags}
    {}

    masked_view(const masked_view&) = default;

    constexpr auto shape() const
    {
      return ubu::shape(tensor_);
    }

    // precondition: element_exists(coord)
    template<coordinate_for<T> C>
    constexpr decltype(auto) operator[](const C& coord) const
    {
      return ubu::element(tensor_, coord);
    }

    // precondition: in_domain(tensor(), coord)
    template<coordinate_for<T> C>
    constexpr bool element_exists(const C& coord) const
    {
      // the flag is tested before the tensor's element because the other order was measured to cost registers
      // in kernels which give every element the same flag
      return ubu::element_exists(flags_, coord) and ubu::element(flags_, coord) and ubu::element_exists(tensor_, coord);
    }

    constexpr T tensor() const
    {
      return tensor_;
    }

    constexpr M flags() const
    {
      return flags_;
    }

    // XXX a customization of slice would return mask(slice(tensor_), slice(flags_))

  private:
    T tensor_;
    M flags_;
};

} // end ubu

#include "../../../detail/epilogue.hpp"
