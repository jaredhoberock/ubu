#include <cassert>
#include <cstdint>
#include <span>
#include <ubu/cooperators/algorithms/coop_count_keys.hpp>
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


// this group counts keys with a member function, which records that it was called
struct has_member_function
{
  int* num_calls;

  void coop_count_keys(std::span<int>, std::span<std::uint32_t>) const
  {
    ++*num_calls;
  }
};


// this group counts keys with a free function, which records that it was called
struct has_free_function
{
  int* num_calls;
};

void coop_count_keys(has_free_function self, std::span<int>, std::span<std::uint32_t>)
{
  ++*self.num_calls;
}


// this group has both, and its free function is not to be called
struct has_member_and_free_function
{
  int* num_calls;

  void coop_count_keys(std::span<int>, std::span<std::uint32_t>) const
  {
    ++*num_calls;
  }
};

void coop_count_keys(has_member_and_free_function, std::span<int>, std::span<std::uint32_t>)
{
  assert(false);
}


void test_default()
{
  single_thread_workspace workspace;
  single_thread self(0, 1, workspace);

  {
    // some keys are negative, and others are too large to have a count
    // the counts begin with numbers which are not kept, and are followed by a guard
    std::vector<int> keys = {3, -1, 0, 3, 4, 2, 3, 0, 100, -7};
    std::vector<std::uint32_t> counts = {13, 13, 13, 13, 7};

    ns::coop_count_keys(self, std::span(keys), std::span(counts.data(), 4));

    assert((counts == std::vector<std::uint32_t>{2, 0, 1, 3, 7}));
  }

  {
    // there are no keys
    std::vector<int> keys;
    std::vector<std::uint32_t> counts = {13, 13, 7};

    ns::coop_count_keys(self, std::span(keys), std::span(counts.data(), 2));

    assert((counts == std::vector<std::uint32_t>{0, 0, 7}));
  }

  {
    // some keys do not exist
    std::vector<int> keys = {3, 1, 0, 3, 4, 2, 3, 0};
    std::vector<std::uint32_t> counts = {13, 13, 13, 13, 7};

    auto odd_keys = ns::filter(std::span(keys), [](int key)
    {
      return key % 2 == 1;
    });

    ns::coop_count_keys(self, odd_keys, std::span(counts.data(), 4));

    assert((counts == std::vector<std::uint32_t>{0, 1, 0, 3, 7}));
  }

  {
    // a key is a function of a number, and some numbers do not exist
    std::vector<int> numbers = {30, 11, 0, 31, 42, 25, 39, 7};
    std::vector<std::uint32_t> counts = {13, 13, 13, 13, 7};

    auto tens_of_odd_numbers = ns::transform(ns::filter(std::span(numbers), [](int number)
    {
      return number % 2 == 1;
    }),
    [](int number)
    {
      return number / 10;
    });

    ns::coop_count_keys(self, tens_of_odd_numbers, std::span(counts.data(), 4));

    assert((counts == std::vector<std::uint32_t>{1, 1, 1, 2, 7}));
  }
}


void test_customizations()
{
  std::vector<int> keys = {0, 1};
  std::vector<std::uint32_t> counts = {13, 13};

  {
    int num_calls = 0;
    ns::coop_count_keys(has_member_function{&num_calls}, std::span(keys), std::span(counts));
    assert(num_calls == 1);
  }

  {
    int num_calls = 0;
    ns::coop_count_keys(has_free_function{&num_calls}, std::span(keys), std::span(counts));
    assert(num_calls == 1);
  }

  {
    int num_calls = 0;
    ns::coop_count_keys(has_member_and_free_function{&num_calls}, std::span(keys), std::span(counts));
    assert(num_calls == 1);
  }

  // a customization is the only thing called: the counts are as they were
  assert((counts == std::vector<std::uint32_t>{13, 13}));
}


void test_coop_count_keys()
{
  test_default();
  test_customizations();
}
