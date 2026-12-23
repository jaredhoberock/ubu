#pragma once

#include "../../detail/prologue.hpp"

#include "../../detail/reflection/is_host.hpp"
#include "../../utilities/constant.hpp"
#include "../../utilities/integrals/bounded.hpp"
#include "../element_exists.hpp"
#include "../shapes/shape.hpp"
#include "../traits/tensor_element.hpp"
#include "../traits/tensor_reference.hpp"
#include "fancy_span.hpp"
#include "vector_like.hpp"
#include <concepts>
#include <cstdint>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

namespace ubu
{

struct from_vector_like_t {};

constexpr inline from_vector_like_t from_vector_like;

// inplace_masked_vector is defined in inplace_masked_vector.hpp
template<class T, std::size_t N>
  requires (N <= 64 and std::is_trivially_copy_constructible_v<T> and std::is_trivially_destructible_v<T>)
class inplace_masked_vector;

template<class T, std::size_t N>
class inplace_vector
{
  public:
    using size_type = bounded<N>;
    
    // construct/copy/destroy
    inplace_vector() = default;

    constexpr inplace_vector(size_type n, const T& value)
      : size_(n)
    {
      #pragma unroll
      for(int i = 0; i != capacity(); ++i)
      {
        if(i < size())
        {
          std::construct_at(data() + i, value);
        }
      }
    }

    constexpr explicit inplace_vector(size_type n)
      : inplace_vector(n, T{})
    {}

    template<std::input_iterator I, std::sentinel_for<I> S>
    constexpr inplace_vector(I begin, S end)
    {
      #pragma unroll
      for(int i = 0; i < capacity(); ++i)
      {
        if(begin != end)
        {
          std::construct_at(data() + i, *begin);
          size_ = size_ + 1;
          ++begin;
        }
      }
    }

    template<vector_like V>
    [[gnu::always_inline]] constexpr inplace_vector(from_vector_like_t, V&& vec)
    {
      #pragma unroll
      for(int i = 0; i < ubu::shape(vec); ++i)
      {
        if(i < capacity() and ubu::element_exists(vec, i))
        {
          // XXX we may need to move vec[i] vec was moved into this ctor
          std::construct_at(data() + i, vec[i]);
          size_ = size_ + 1;
        }
      }
    }

    inplace_vector(const inplace_vector&) = default;

    constexpr inplace_vector(const inplace_vector& other) requires(std::is_copy_constructible_v<T> and not std::is_trivially_copy_constructible_v<T>)
      : inplace_vector(from_vector_like, other)
    {}

    inplace_vector(inplace_vector&&) = default;

    constexpr inplace_vector(inplace_vector&& other) requires(std::is_move_constructible_v<T> and not std::is_trivially_move_constructible_v<T>)
    {
      // XXX ideally, we would just forward to the from_vector_like ctor
      //     but we don't currently have a good way to create a moving view
      //     without as_rvalue
      #pragma unroll
      for(int i = 0; i < ubu::shape(other); ++i)
      {
        if(i < capacity() and ubu::element_exists(other, i))
        {
          std::construct_at(data() + i, std::move(other[i]));
        }
      }

      size_ = other.size_;
    }

    ~inplace_vector() = default;

    constexpr ~inplace_vector() requires(not std::is_trivially_destructible_v<T>)
    {
      clear();
    }

    inplace_vector& operator=(const inplace_vector&) = default;
    inplace_vector& operator=(inplace_vector&&) = default;

    // iterators
    constexpr T* begin() noexcept
    {
      return data();
    }

    constexpr const T* begin() const noexcept
    {
      return data();
    }

    constexpr T* end()
    {
      return begin() + size();
    }

    constexpr const T* end() const
    {
      return begin() + size();
    }

    // size/capacity
    [[nodiscard]] constexpr bool empty() const noexcept
    {
      return size() == 0;
    }

    constexpr size_type size() const noexcept
    {
      return size_type(size_);
    }

    static constexpr constant<N> max_size() noexcept
    {
      return {};
    }

    static constexpr constant<N> capacity() noexcept
    {
      return {};
    }

    // XXX TODO
    // constexpr void resize(size_type sz);
    // constexpr void resize(size_type sz, const T& c);
    // static constexpr void reserve(size_type n);
    // static constexpr void shrink_to_fit();

    // element access
    constexpr T& operator[](int n)
    {
      return data()[n];
    }

    constexpr const T& operator[](int n) const
    {
      return data()[n];
    }

    constexpr T& front()
    {
      return operator[](0);
    }

    constexpr const T& front() const
    {
      return operator[](0);
    }

    constexpr T& back()
    {
      return operator[](size() - 1);
    }

    constexpr const T& back() const
    {
      return operator[](size() - 1);
    }

    constexpr std::optional<T> maybe_back() const
    {
      if UBU_TARGET(detail::is_host())
      {
        return empty() ? std::nullopt : std::make_optional(back());
      }
      else
      {
        // the loop below seems to avoid generating
        // spills to local memory in device code

        std::optional<T> result;

        #pragma unroll
        for(int i = 0; i < capacity(); ++i)
        {
          if(i == size() - 1 and not result.has_value())
          {
            result = operator[](i);
          }
        }

        return result;
      }
    }

    // data access
    constexpr T* data()
    {
      return std::launder(reinterpret_cast<T*>(data_));
    }

    constexpr const T* data() const
    {
      return std::launder(reinterpret_cast<const T*>(data_));
    }

    // modifiers
    // XXX there is no push_back, emplace_back, or pop_back
    //     push_back and emplace_back construct an element at position size()
    //     when size() is known only at run time, as it is after a push_back that depends on data
    //     or after construction from a view, the elements go to local memory instead of registers
    //     pop_back does the same when it destroys an element whose type has a nontrivial destructor
    //     instead, construct the vector from a view of constant shape with the from_vector_like ctor or with load

    constexpr void clear()
    {
      if constexpr (not std::is_trivially_destructible_v<T>)
      {
        #pragma unroll
        for(int i = 0; i < capacity(); ++i)
        {
          if(i < size())
          {
            std::destroy_at(data() + i);
          }
        }
      }

      size_ = 0;
    }

    // tensor-like extensions
    static constexpr size_type shape() noexcept
    {
      return capacity();
    }

    constexpr bool element_exists(int i) const noexcept
    {
      return i < size();
    }

    // stores each element at its own position of dst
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

      #pragma unroll
      for(int i = 0; i < capacity(); ++i)
      {
        if(i < size())
        {
          if(ubu::element_exists(dst, i))
          {
            dst[i] = (*this)[i];
            ++num_stored;
          }
          else if(first_not_stored == capacity())
          {
            first_not_stored = i;
          }
        }
      }

      return {first_not_stored, num_stored};
    }

    // consumes this vector and returns an inplace_masked_vector<T,N> of its elements which satisfy pred
    // each element is at the position it had, and the position of an element which does not satisfy pred is a hole
    //
    // only a vector which is going away may be consumed, as in std::move(vec).filter(pred)
    // the result takes this vector's elements, so in a kernel they are held once
    //
    // the return type is deduced because inplace_masked_vector<T,N> does not exist for every T and N
    template<class P>
      requires std::predicate<const P&, const T&>
    [[gnu::always_inline]] constexpr auto filter(const P& pred) &&
    {
      return inplace_masked_vector<T,N>(std::move(*this), pred);
    }

  private:
    // the storage begins as zeros
    // otherwise, a position which holds no element holds whatever the storage held before,
    // and because a copy of the vector copies every position, a GPU thread which loads a vector in a loop
    // was measured to keep those leftovers in registers from one iteration to the next
    std::aligned_storage_t<sizeof(T), alignof(T)> data_[N] = {};

    // the size is kept in 32 bits because a GPU thread keeps a std::size_t in two registers
    static_assert(N <= 0xFFFFFFFF);
    std::uint32_t size_ = 0;
};

template<vector_like V>
  requires constant_shaped<V&&>
inplace_vector(from_vector_like_t, V&&) -> inplace_vector<tensor_element_t<V&&>, shape_v<V&&>>;

} // end ubu

#include "../../detail/epilogue.hpp"

