#include <cassert>
#include <cstdint>
#include <span>
#include <ubu/cooperators/algorithms/coop_accumulate_by_coord.hpp>
#include <ubu/cooperators/barriers.hpp>
#include <ubu/cooperators/basic_cooperator.hpp>
#include <ubu/cooperators/workspaces/workspace.hpp>
#include <ubu/places/memory/views/empty_buffer.hpp>
#include <ubu/tensors/views/filter.hpp>
#include <ubu/tensors/views/transform.hpp>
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

struct single_thread_workspace
{
  ns::empty_buffer buffer;
  single_thread_barrier barrier;
};

static_assert(ns::workspace<single_thread_workspace>);

using single_thread = ns::basic_cooperator<single_thread_workspace>;
static_assert(ns::cooperator<single_thread>);


void test_default()
{
  single_thread_workspace workspace;
  single_thread self(0, 1, workspace);

  {
    // some coordinates are negative, and others are too large to have an element
    // what destination held is kept, and it is followed by a guard
    std::vector<int> coords = {3, -1, 0, 3, 4, 2, 3, 0, 100, -7};
    std::vector<std::uint32_t> values = {5, 1, 2, 0, 9, 4, 7, 1, 8, 6};
    std::vector<std::uint32_t> destination = {10, 20, 30, 40, 7};

    ns::coop_accumulate_by_coord(self, std::span(values), std::span(coords), std::span(destination.data(), 4));

    assert((destination == std::vector<std::uint32_t>{13, 20, 34, 52, 7}));
  }

  {
    // there are no coordinates and no values
    std::vector<int> coords;
    std::vector<std::uint32_t> values;
    std::vector<std::uint32_t> destination = {13, 13, 13, 13, 7};

    ns::coop_accumulate_by_coord(self, std::span(values), std::span(coords), std::span(destination.data(), 4));

    assert((destination == std::vector<std::uint32_t>{13, 13, 13, 13, 7}));
  }

  {
    // some coordinates do not exist
    std::vector<int> coords = {3, 1, 0, 3, 4, 2, 3, 0};
    std::vector<std::uint32_t> values = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<std::uint32_t> destination = {0, 0, 0, 0, 7};

    auto odd_coords = ns::filter(std::span(coords), [](int coord)
    {
      return coord % 2 == 1;
    });

    ns::coop_accumulate_by_coord(self, std::span(values), odd_coords, std::span(destination.data(), 4));

    assert((destination == std::vector<std::uint32_t>{0, 2, 0, 12, 7}));
  }

  {
    // some values do not exist
    std::vector<int> coords = {0, 1, 2, 3, 0, 1, 2, 3};
    std::vector<std::uint32_t> values = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<std::uint32_t> destination = {100, 100, 100, 100, 7};

    auto even_values = ns::filter(std::span(values), [](std::uint32_t value)
    {
      return value % 2 == 0;
    });

    ns::coop_accumulate_by_coord(self, even_values, std::span(coords), std::span(destination.data(), 4));

    assert((destination == std::vector<std::uint32_t>{100, 108, 100, 112, 7}));
  }

  {
    // there are fewer values than coordinates
    std::vector<int> coords = {0, 1, 2, 3};
    std::vector<std::uint32_t> values = {5, 6};
    std::vector<std::uint32_t> destination = {0, 0, 0, 0, 7};

    ns::coop_accumulate_by_coord(self, std::span(values), std::span(coords), std::span(destination.data(), 4));

    assert((destination == std::vector<std::uint32_t>{5, 6, 0, 0, 7}));
  }

  {
    // there are more values than coordinates
    std::vector<int> coords = {2};
    std::vector<std::uint32_t> values = {9, 9, 9};
    std::vector<std::uint32_t> destination = {0, 0, 0, 0, 7};

    ns::coop_accumulate_by_coord(self, std::span(values), std::span(coords), std::span(destination.data(), 4));

    assert((destination == std::vector<std::uint32_t>{0, 0, 9, 0, 7}));
  }
}


void test_coop_accumulate_by_coord()
{
  test_default();
}
