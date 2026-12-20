#pragma once

#include "../../../../detail/prologue.hpp"

#include "../../../../cooperators/algorithms/coop_fill.hpp"
#include "../../../../cooperators/basic_cooperator.hpp"
#include "../../../../cooperators/concepts/cooperator.hpp"
#include "../../../../cooperators/concepts/semicooperator.hpp"
#include "../../../../cooperators/primitives/coop_alloca.hpp"
#include "../../../../cooperators/primitives/coop_dealloca.hpp"
#include "../../../../cooperators/primitives/id.hpp"
#include "../../../../cooperators/primitives/is_leader.hpp"
#include "../../../../cooperators/primitives/size.hpp"
#include "../../../../cooperators/primitives/synchronize.hpp"
#include "../../../../cooperators/primitives/synchronize_and_any.hpp"
#include "../../../../cooperators/traits/cooperator_size.hpp"
#include "../../../../detail/atomic.hpp"
#include "../../../../places/memory/views/empty_buffer.hpp"
#include "../../../../tensors/coordinates/traits/default_coordinate.hpp"
#include "../../../../tensors/vectors/fancy_span.hpp"
#include "../../../../utilities/integrals/integral_like.hpp"
#include "../../../../utilities/maybe_add.hpp"
#include "../warps/coop_find_last.hpp"
#include "../warps/coop_reduce_last_span.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

namespace ubu::cuda
{

// lookback_array implements the decoupled look-back algorithm described here:
// https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back

// lookback_storage is separate from lookback_array to accomodate an important storage optimization
template<class T, semicooperator C, integral_like Z = default_coordinate_t<cooperator_size_t<C>>>
class lookback_storage
{
  public:
    constexpr static integral_like auto dynamic_size_in_bytes(Z size)
    {
      return dynamic_size_in_bytes_of_coop_alloca(sizeof(T) * size) +
             dynamic_size_in_bytes_of_coop_alloca(sizeof(T) * size) +
             dynamic_size_in_bytes_of_coop_alloca(sizeof(status_t) * size);
    }

    constexpr lookback_storage(C& self, Z size, std::optional<T> carry_in = std::nullopt)
      : self_{self},
        size_{size},
        carry_in_{carry_in},
        sums_{reinterpret_cast<T*>(coop_alloca(self_, sizeof(T) * size))},
        cumulative_sums_{reinterpret_cast<T*>(coop_alloca(self_, sizeof(T) * size))},
        statuses_{reinterpret_cast<status_t*>(coop_alloca(self_, sizeof(status_t) * size))}
    {
      // when C can synchronize, the threads of self mark every index unavailable, and a barrier of self follows
      // XXX when C cannot synchronize, the storage relies on its statuses being zero
      if constexpr(cooperator<C>)
      {
        coop_fill(self_, fancy_span(statuses_, size_), unavailable);
      }
    }

    // XXX consider eliminating this destructor if C is not a cooperator
    //     i.e., can't synchronize
    constexpr ~lookback_storage()
    {
      coop_dealloca(self_, sizeof(status_t) * size_);
      coop_dealloca(self_, sizeof(T) * size_);
      coop_dealloca(self_, sizeof(T) * size_);
    }

    // precondition: 0 <= idx and idx < size
    template<integral_like I>
    constexpr void store_sum(I idx, const T& value)
    {
      sums_[idx] = value;
      ubu::detail::store_release(statuses_ + idx, sum_available);
    }

    // precondition: 0 <= idx and idx < size
    template<integral_like I>
    constexpr void store_cumulative_sum(I idx, const T& value)
    {
      cumulative_sums_[idx] = value;
      ubu::detail::store_release(statuses_ + idx, cumulative_sum_available);
    }

    // precondition: idx < size()
    // when idx is < -1, (std::nullopt, cumulative_sum_available) is returned
    // when idx is == -1, (carry_in, cumulative_sum_available) is returned
    // otherwise, (value, status) is returned
    template<cooperator S, integral_like I>
    constexpr std::pair<std::optional<T>,bool> coop_wait_and_load(S self, I idx) const
    {
      status_t status = unavailable;
      do
      {
        // XXX delay here

        status = idx >= 0 ?
          ubu::detail::load_acquire(statuses_ + idx) :
          cumulative_sum_available
        ;
      }
      while(synchronize_and_any(self, status == unavailable));

      std::optional<T> result;

      if(idx == -1)
      {
        result = carry_in_;
      }
      else if(idx >= 0)
      {
        // choose which array to load from
        T* ptr = (status == sum_available) ?
          sums_ :
          cumulative_sums_
        ;

        result = ptr[idx];
      }
    
      return {result, status == cumulative_sum_available};
    }

    // precondition: -1 <= idx and idx < size, and store_cumulative_sum(idx, ...) happened before this call
    // when idx is == -1, carry_in is returned
    // otherwise, the cumulative sum stored at idx is returned
    template<integral_like I>
    constexpr std::optional<T> load_cumulative_sum(I idx) const
    {
      return idx == -1 ? carry_in_ : std::optional<T>(cumulative_sums_[idx]);
    }

  private:
    enum status_t
    {
      unavailable = 0,
      sum_available,
      cumulative_sum_available
    };

    C& self_;
    [[no_unique_address]] Z size_;
    std::optional<T> carry_in_;
    T* sums_;
    T* cumulative_sums_;
    status_t* statuses_;
};


// optimization for where T is trivial and value_and_status can fit into a word
template<class T, semicooperator C, integral_like Z>
  requires (std::is_trivial_v<T> and (sizeof(T) + sizeof(int) <= sizeof(std::uint64_t)))
class lookback_storage<T,C,Z>
{
  public:
    constexpr static integral_like auto dynamic_size_in_bytes(Z size)
    {
      return dynamic_size_in_bytes_of_coop_alloca(size * sizeof(value_and_status));
    }

    constexpr lookback_storage(C& self, Z size, std::optional<T> carry_in = std::nullopt)
      : self_{self},
        size_{size},
        carry_in_{carry_in},
        data_{reinterpret_cast<value_and_status*>(coop_alloca(self_, dynamic_size_in_bytes(size)))}
    {
      // when C can synchronize, the threads of self mark every index unavailable, and a barrier of self follows
      // XXX when C cannot synchronize, the storage relies on its data being zero
      if constexpr(cooperator<C>)
      {
        coop_fill(self_, fancy_span(data_, size_), value_and_status{{}, unavailable});
      }
    }

    constexpr ~lookback_storage()
    {
      coop_dealloca(self_, dynamic_size_in_bytes(size_));
    }

    // precondition: 0 <= idx and idx < size()
    template<integral_like I>
    constexpr void store_sum(I idx, const T& value)
    {
      value_and_status store_me{value, sum_available};
      ubu::detail::store_relaxed(data_ + idx, store_me);
    }

    // precondition: 0 <= idx and idx < size()
    template<integral_like I>
    constexpr void store_cumulative_sum(I idx, const T& value)
    {
      value_and_status store_me{value, cumulative_sum_available};
      ubu::detail::store_relaxed(data_ + idx, store_me);
    }

    // precondition: idx < size()
    // when idx is < -1, (std::nullopt, cumulative_sum_available) is returned
    // when idx is == -1, (carry_in, cumulative_sum_available) is returned
    // otherwise, (value, status) is returned
    // XXX should require that S be some subgroup of C
    template<cooperator S, integral_like I>
    constexpr std::pair<std::optional<T>,bool> coop_wait_and_load(S self, I idx) const
    {
      value_and_status result = checked_load(idx);

      while(synchronize_and_any(self, result.status == unavailable))
      {
        result = checked_load(idx);
      }

      // idx == -1 is special and receives the carry-in
      std::optional<T> opt = (idx < -1) ? std::nullopt : idx == -1 ? carry_in_ : result.value;

      return {opt, result.status == cumulative_sum_available};
    }

    // precondition: -1 <= idx and idx < size, and store_cumulative_sum(idx, ...) happened before this call
    // when idx is == -1, carry_in is returned
    // otherwise, the cumulative sum stored at idx is returned
    template<integral_like I>
    constexpr std::optional<T> load_cumulative_sum(I idx) const
    {
      return idx == -1 ? carry_in_ : std::optional<T>(checked_load(idx).value);
    }

  private:
    enum status_t
    {
      unavailable = 0,
      sum_available,
      cumulative_sum_available
    };

    struct value_and_status
    {
      T value;
      status_t status;
    };

    // precondition: idx < size()
    // when idx is < 0, (T{}, cumulative_sum_available) is returned
    // otherwise, (value, status) is returned
    template<integral_like I>
    constexpr value_and_status checked_load(I idx) const
    {
      return idx >= 0 ?
        ubu::detail::load_relaxed(data_ + idx) :
        value_and_status{{}, cumulative_sum_available}
      ;
    }

    C& self_;
    [[no_unique_address]] Z size_;
    std::optional<T> carry_in_;
    value_and_status* data_;
};


// XXX we need to require that C have a buffer
template<class T, semicooperator C, integral_like Z = default_coordinate_t<cooperator_size_t<C>>>
class lookback_array
{
  public:
    constexpr static integral_like auto dynamic_size_in_bytes(Z size)
    {
      return lookback_storage<T,C,Z>::dynamic_size_in_bytes(size);
    }

    // allocates the array from the workspace of self, with no sum stored at any index
    //
    // when C can synchronize, the threads of self cooperate to mark every index, and a barrier of self follows
    // the array may be allocated from memory which the kernel has used before
    //
    // XXX when C cannot synchronize, no thread could know when every index had been marked
    //     precondition: the bytes the array allocates are zero, as the workspace of a kernel is when the kernel begins
    constexpr lookback_array(C& self, Z size, std::optional<T> carry_in = std::nullopt)
      : storage_{self, size, carry_in}
    {}

    // Store the leader's value of sum; the value of sum in all other threads is ignored
    // precondition: The value of idx is uniform across the group of threads
    // The carry-in corresponding to idx is returned to thread 0, all other threads receive std::nullopt
    // XXX should require that S be some subgroup of C
    template<cooperator S, integral_like I, class Function>
    constexpr std::optional<T> coop_store_sum_and_load_carry_in(S self, I idx, std::optional<T> sum, Function op)
    {
      std::optional<T> carry_in;

      // first, store our idx's sum
      if(is_leader(self))
      {
        storage_.store_sum(idx, *sum);
      }

      // sum backwards through a group-wide window of indices, stopping
      // when we encounter a cumulative sum
      auto predecessor_idx = idx - size(self) + id(self);
      while(true)
      {
        // wait until the entire window of sums is available
        auto [value, value_is_cumulative] = storage_.coop_wait_and_load(self, predecessor_idx);

        // the result of this reduction is returned to the leader
        std::optional window_sum = coop_reduce_last_span(self, value, value_is_cumulative, op);

        // accumulate the sum of the window into the carry_in
        carry_in = maybe_add(window_sum, carry_in, op);

        if(synchronize_and_any(self, value_is_cumulative))
        {
          break;
        }

        predecessor_idx -= size(self);
      }

      // accumulate the sum of all values "to the left" of idx and store
      if(is_leader(self))
      {
        sum = maybe_add(carry_in, sum, op);
        storage_.store_cumulative_sum(idx, *sum);
      }

      synchronize(self);

      return is_leader(self) ? carry_in : std::nullopt;
    }

    // returns the cumulative sum of idx: the sum of the carry-in and of the sums stored at 0 through idx
    // when idx is == -1, the carry-in is returned
    // precondition: -1 <= idx and idx < size
    // precondition: the call to coop_store_sum_and_load_carry_in for idx returned before this call
    template<integral_like I>
    constexpr std::optional<T> load_cumulative_sum(I idx) const
    {
      return storage_.load_cumulative_sum(idx);
    }

  private:
    lookback_storage<T,C,Z> storage_;
};

template<semicooperator C, integral_like Z, class T>
lookback_array(C,Z,T) -> lookback_array<T,C,Z>;


// this function is just a way to workaround the problem of
// needing a cooperator type to instantiate lookback_array
// this allows us to calculate the dynamic storage requirements
// of lookback_array outside of a kernel before we have a cooperator
template<class T, class Z>
constexpr std::size_t dynamic_size_in_bytes_of_lookback_array(Z size)
{
  using C = basic_cooperator<empty_buffer, int>;
  return lookback_array<T,C,Z>::dynamic_size_in_bytes(size);
}

} // end ubu::cuda

#include "../../../../detail/epilogue.hpp"

