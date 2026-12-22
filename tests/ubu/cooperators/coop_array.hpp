#include <cassert>
#include <concepts>
#include <cstddef>
#include <span>
#include <ubu/cooperators/barriers.hpp>
#include <ubu/cooperators/basic_cooperator.hpp>
#include <ubu/cooperators/concepts/allocating_cooperator.hpp>
#include <ubu/cooperators/concepts/cooperator.hpp>
#include <ubu/cooperators/containers/coop_array.hpp>
#include <ubu/cooperators/containers/uninitialized_coop_array.hpp>
#include <ubu/cooperators/workspaces/workspace.hpp>
#include <vector>

namespace ns = ubu;

// a group of a single thread has nothing to wait for
struct single_thread_barrier
{
  constexpr void arrive_and_wait() const
  {
  }
};

static_assert(ns::barrier_like<single_thread_barrier>);

// a workspace that is a stack of bytes and a barrier
struct single_thread_workspace
{
  std::span<std::byte> buffer;
  single_thread_barrier barrier;
};

static_assert(ns::workspace<single_thread_workspace>);

using single_thread = ns::basic_cooperator<single_thread_workspace>;
static_assert(ns::cooperator<single_thread>);
static_assert(ns::allocating_cooperator<single_thread>);

void test_coop_array()
{
  alignas(std::max_align_t) std::byte storage[256];
  single_thread_workspace workspace{std::span<std::byte>(storage), {}};
  single_thread self(0, 1, workspace);

  std::vector<int> numbers = {1, 4, 7, 10, 13};

  {
    // test the constructor which fills

    ns::coop_array<int, single_thread> sevens(self, 5, 7);

    assert(5 == sevens.size());
    assert(5 == sevens.all().size());

    for(int i = 0; i < 5; ++i)
    {
      assert(7 == sevens[i]);
    }
  }

  {
    // test the constructor which copies

    ns::coop_array copy(self, std::span(numbers));

    static_assert(std::same_as<ns::coop_array<int, single_thread, std::size_t>, decltype(copy)>);

    assert(5 == copy.size());

    for(int i = 0; i < 5; ++i)
    {
      assert(numbers[i] == copy[i]);
    }

    // the array has its own elements
    copy[0] = -1;
    assert(1 == numbers[0]);
  }

  {
    // test that an array gives back its memory

    std::byte* first = nullptr;

    {
      ns::coop_array<int, single_thread> array(self, 5, 7);
      first = reinterpret_cast<std::byte*>(array.data());
    }

    ns::coop_array<int, single_thread> array(self, 5, 7);
    assert(first == reinterpret_cast<std::byte*>(array.data()));
  }

  {
    // test that a constructor of uninitialized_coop_array does not take elements

    static_assert(std::constructible_from<ns::uninitialized_coop_array<int, single_thread>, single_thread&, int>);
    static_assert(not std::constructible_from<ns::uninitialized_coop_array<int, single_thread>, single_thread&, std::span<int>>);
    static_assert(not std::constructible_from<ns::uninitialized_coop_array<int, single_thread>, single_thread&, int, int>);
  }
}
