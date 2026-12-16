#include <cassert>
#include <concepts>
#include <ubu/cooperators/barriers.hpp>
#include <ubu/cooperators/basic_cooperator.hpp>
#include <ubu/cooperators/workspaces/workspace.hpp>
#include <ubu/places/memory/views/empty_buffer.hpp>

namespace ns = ubu;

struct warp_barrier
{
  static constexpr int size()
  {
    return 32;
  }

  constexpr void arrive_and_wait() const
  {
  }
};

static_assert(ns::barrier_like<warp_barrier>);

struct warp_workspace
{
  ns::empty_buffer buffer;
  warp_barrier barrier;
};

static_assert(ns::workspace<warp_workspace>);

struct cta_barrier
{
  constexpr void arrive_and_wait() const
  {
  }
};

static_assert(ns::barrier_like<cta_barrier>);

struct cta_workspace
{
  ns::empty_buffer buffer;
  cta_barrier barrier;
  warp_workspace local_workspace;
};

using warp  = ns::basic_cooperator<warp_workspace>;
static_assert(ns::cooperator<warp>);

using block = ns::basic_cooperator<cta_workspace>;
static_assert(ns::cooperator<block>);
static_assert(ns::hierarchical_cooperator<block>);
static_assert(std::same_as<warp, ns::child_cooperator_t<block>>);


void test_basic_cooperator()
{
  {
    cta_workspace workspace;
    block self(0, 32*32, workspace);

    auto [w, warp_id] = ns::subgroup_and_coord(self);
    static_assert(std::same_as<warp, decltype(w)>);
    assert(warp_id == 0);

    // subgroup(self) should return warp
    [[maybe_unused]] warp w1 = ns::subgroup(self);
  }

  {
    using block2d = ns::basic_cooperator<cta_workspace, ns::int2>;

    cta_workspace workspace;
    block2d self(ns::int2(0,0), ns::int2(32,32), workspace);

    auto [w, warp_id] = ns::subgroup_and_coord(self);
    static_assert(std::same_as<warp, decltype(w)>);
    assert(warp_id == 0);

    // descend(self) should return warp
    [[maybe_unused]] warp w1 = ns::subgroup(self);
  }
}

