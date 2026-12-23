#pragma once

#include "../../detail/prologue.hpp"

#include "../../utilities/constant.hpp"
#include "../../utilities/integrals/bounded.hpp"
#include "../element_exists.hpp"
#include "../traits/tensor_reference.hpp"
#include "inplace_vector.hpp"
#include "vector_like.hpp"
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

namespace ubu
{

// an inplace_masked_vector holds up to N elements, each at its own position i < N
// unlike inplace_vector, its elements need not come first: holes may come before or between them
// a word of bits records which positions hold an element, and a position without an element is uninitialized
// because its elements need not come first, it has no size, begin, end, front, back, or empty
template<class T, std::size_t N>
  requires (N <= 64 and std::is_trivially_copy_constructible_v<T> and std::is_trivially_destructible_v<T>)
class inplace_masked_vector
{
  public:
    // construct/copy/destroy
    inplace_masked_vector() = default;

    // the element at position i is elements[i] when elements and flags both have an element at i and flags[i] is true
    [[gnu::always_inline]] constexpr inplace_masked_vector(const inplace_vector<T,N>& elements, const inplace_vector<bool,N>& flags)
    {
      // copy every position of elements' storage, whether or not the position holds an element
      // in a kernel, this takes fewer instructions than copying each element which exists
      std::memcpy(data_, elements.data(), sizeof(data_));

      #pragma unroll
      for(int i = 0; i < capacity(); ++i)
      {
        if(i < elements.size() and i < flags.size() and flags[i])
        {
          bits_ |= bitset_type(1) << i;
        }
      }
    }

    // consumes elements
    // the element at position i is elements[i] when elements has an element at i which satisfies pred
    template<class P>
      requires std::predicate<const P&, const T&>
    [[gnu::always_inline]] constexpr inplace_masked_vector(inplace_vector<T,N>&& elements, const P& pred)
    {
      // copy every position of elements' storage, whether or not the position holds an element
      std::memcpy(data_, elements.data(), sizeof(data_));

      // test each element where this vector holds it
      // testing it where elements holds it would keep elements' storage beside this vector's:
      // in a kernel, the elements would be held twice
      #pragma unroll
      for(int i = 0; i < capacity(); ++i)
      {
        if(i < elements.size() and pred(std::as_const(*this)[i]))
        {
          bits_ |= bitset_type(1) << i;
        }
      }
    }

    inplace_masked_vector(const inplace_masked_vector&) = default;

    inplace_masked_vector& operator=(const inplace_masked_vector&) = default;

    // size/capacity
    static constexpr constant<N> capacity() noexcept
    {
      return {};
    }

    // the number of positions which hold an element
    constexpr bounded<N> element_count() const noexcept
    {
      return std::popcount(bits_);
    }

    // element access
    // precondition: element_exists(n)
    constexpr T& operator[](int n)
    {
      return data()[n];
    }

    // precondition: element_exists(n)
    constexpr const T& operator[](int n) const
    {
      return data()[n];
    }

    // tensor-like extensions
    static constexpr constant<N> shape() noexcept
    {
      return capacity();
    }

    // precondition: 0 <= i < N
    constexpr bool element_exists(int i) const noexcept
    {
      return (bits_ >> i) & 1;
    }

    // consumes this vector and returns an inplace_masked_vector of its elements which satisfy pred
    // each element is at the position it had, and the position of an element which does not satisfy pred is a hole
    //
    // only a vector which is going away may be consumed, as in std::move(vec).filter(pred)
    template<class P>
      requires std::predicate<const P&, const T&>
    [[gnu::always_inline]] constexpr inplace_masked_vector filter(const P& pred) &&
    {
      // pred is asked of each element where this vector holds it, and is not asked of a hole
      #pragma unroll
      for(int i = 0; i < capacity(); ++i)
      {
        if(element_exists(i) and not pred(std::as_const(*this)[i]))
        {
          bits_ &= ~(bitset_type(1) << i);
        }
      }

      return *this;
    }

    // stores the elements, in the order of their positions, at the first positions of dst
    // the holes before and between the elements are not stored: the n-th element is stored at dst[n]
    // an element whose position in dst does not exist is not stored
    //
    // returns where the store stopped: the position of the first element which was not stored,
    // or capacity() when every element was stored; and the number of elements stored
    template<vector_like V>
      requires std::is_assignable_v<tensor_reference_t<V>, const T&>
    constexpr std::pair<int,int> store(V dst) const
    {
      int first_not_stored = capacity();
      int num_stored = 0;

      // the number of elements before position i
      int n = 0;

      #pragma unroll
      for(int i = 0; i < capacity(); ++i)
      {
        if(element_exists(i))
        {
          if(ubu::element_exists(dst, n))
          {
            dst[n] = (*this)[i];
            ++num_stored;
          }
          else if(first_not_stored == capacity())
          {
            first_not_stored = i;
          }

          ++n;
        }
      }

      return {first_not_stored, num_stored};
    }

  private:
    using bitset_type = std::conditional_t<N <= 32, std::uint32_t, std::uint64_t>;

    constexpr T* data()
    {
      return std::launder(reinterpret_cast<T*>(data_));
    }

    constexpr const T* data() const
    {
      return std::launder(reinterpret_cast<const T*>(data_));
    }

    std::aligned_storage_t<sizeof(T), alignof(T)> data_[N];
    bitset_type bits_ = 0;
};

} // end ubu

#include "../../detail/epilogue.hpp"
