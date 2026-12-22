#include <cassert>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

namespace ns = ubu;

// a group whose threads never wait
struct no_barrier
{
  constexpr void arrive_and_wait() const
  {
  }
};

struct no_workspace
{
  ns::empty_buffer buffer;
  no_barrier barrier;
};

using group = ns::basic_cooperator<no_workspace>;
static_assert(ns::semicooperator<group>);

void test_cyclic_share()
{
  using namespace ns;

  no_workspace workspace;

  {
    // test the shares of a span: thread id of size threads has the elements number id, id + size, id + 2 * size, ...

    for(int size : {1, 3, 4, 7})
    {
      for(int n : {0, 1, 5, 12, 13})
      {
        std::vector<int> numbers(n);
        for(int i = 0; i < n; ++i)
        {
          numbers[i] = 10 * i;
        }

        std::span vector(numbers.data(), numbers.size());

        int num_elements = 0;

        for(int id = 0; id < size; ++id)
        {
          group self(id, size, workspace);

          auto share = cyclic_share(self, vector);

          static_assert(vector_like<decltype(share)>);

          // every share has room for the same number of elements
          assert(ceil_div(n, size) == shape(share));

          for(int j = 0; j < shape(share); ++j)
          {
            int number = id + j * size;

            if(number < n)
            {
              assert(element_exists(share, j));
              assert(10 * number == share[j]);
              ++num_elements;
            }
            else
            {
              assert(not element_exists(share, j));
            }
          }
        }

        // each element is in the share of exactly one thread
        assert(n == num_elements);
      }
    }
  }

  std::vector<int> numbers = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  std::span vector(numbers.data(), numbers.size());

  {
    // test a matrix: its elements are numbered in colexicographic order

    auto matrix = reshape(vector, ubu::int2(3,4));

    for(int id = 0; id < 5; ++id)
    {
      group self(id, 5, workspace);

      auto share = cyclic_share(self, matrix);

      assert(3 == shape(share));

      for(int j = 0; j < 3; ++j)
      {
        int number = id + j * 5;

        if(number < 12)
        {
          assert(element_exists(share, j));
          assert(number == share[j]);
        }
        else
        {
          assert(not element_exists(share, j));
        }
      }
    }
  }

  {
    // test a vector with holes: an element of a share exists only if the vector's element exists

    auto evens = filter(vector, [](int x)
    {
      return x % 2 == 0;
    });

    for(int id = 0; id < 5; ++id)
    {
      group self(id, 5, workspace);

      auto share = cyclic_share(self, evens);

      for(int j = 0; j < shape(share); ++j)
      {
        int number = id + j * 5;

        if(number < 12 and number % 2 == 0)
        {
          assert(element_exists(share, j));
          assert(number == share[j]);
        }
        else
        {
          assert(not element_exists(share, j));
        }
      }
    }
  }

  {
    // test a window of a vector that is not a span: no share has an element past the window's last

    auto window = trim(zip(vector, vector), 5);

    int num_elements = 0;

    for(int id = 0; id < 3; ++id)
    {
      group self(id, 3, workspace);

      auto share = cyclic_share(self, window);

      for(int j = 0; j < shape(share); ++j)
      {
        int number = id + j * 3;

        if(number < 5)
        {
          assert(element_exists(share, j));

          auto [first, second] = share[j];
          assert(number == first);
          assert(number == second);

          ++num_elements;
        }
        else
        {
          assert(not element_exists(share, j));
        }
      }
    }

    assert(5 == num_elements);
  }

  {
    // test assignment through a share

    std::vector<int> ids(12, -1);
    std::span ids_view(ids.data(), ids.size());

    for(int id = 0; id < 5; ++id)
    {
      group self(id, 5, workspace);

      auto share = cyclic_share(self, ids_view);

      for(int j = 0; j < shape(share); ++j)
      {
        if(element_exists(share, j))
        {
          share[j] = id;
        }
      }
    }

    for(int i = 0; i < 12; ++i)
    {
      assert(i % 5 == ids[i]);
    }
  }
}
