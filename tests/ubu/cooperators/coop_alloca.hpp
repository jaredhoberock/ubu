#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <ubu/cooperators/basic_cooperator.hpp>
#include <ubu/cooperators/primitives/coop_alloca.hpp>
#include <ubu/cooperators/primitives/coop_dealloca.hpp>
#include <ubu/utilities/constant.hpp>

namespace ns = ubu;

void test_coop_alloca()
{
  constexpr std::size_t alignment = alignof(std::max_align_t);

  // a count is rounded up to a multiple of the alignment
  static_assert(0 == ns::dynamic_size_in_bytes_of_coop_alloca(0));
  static_assert(alignment == ns::dynamic_size_in_bytes_of_coop_alloca(1));
  static_assert(alignment == ns::dynamic_size_in_bytes_of_coop_alloca(alignment));
  static_assert(2 * alignment == ns::dynamic_size_in_bytes_of_coop_alloca(alignment + 1));

  // the result has the count's type
  static_assert(std::same_as<int, decltype(ns::dynamic_size_in_bytes_of_coop_alloca(1))>);
  static_assert(std::same_as<std::size_t, decltype(ns::dynamic_size_in_bytes_of_coop_alloca(std::size_t(1)))>);

  // a constant count gives a constant
  static_assert(std::same_as<ns::constant<int(alignment)>, decltype(ns::dynamic_size_in_bytes_of_coop_alloca(ns::constant<1>()))>);

  // a workspace that is a stack of bytes which begins aligned
  alignas(std::max_align_t) std::byte storage[4 * alignment];
  std::span<std::byte> workspace(storage);
  ns::basic_cooperator self(0, 1, workspace);

  std::byte* first = ns::coop_alloca(self, 1);
  std::byte* second = ns::coop_alloca(self, 1);

  // the pointer after an allocation of one byte is aligned
  assert(0 == reinterpret_cast<std::uintptr_t>(second) % alignment);

  // matching deallocations give back what was taken
  ns::coop_dealloca(self, 1);
  ns::coop_dealloca(self, 1);
  assert(first == ns::coop_alloca(self, 1));
}

