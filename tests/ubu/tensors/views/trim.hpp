#include <cassert>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

void test_trim()
{
  using namespace ubu;

  std::vector<int> numbers = {0, 1, 2, 3, 4, 5};

  {
    // test a span named by a variable

    std::span vector(numbers.data(), numbers.size());

    auto result = trim(vector, 4);

    static_assert(vector_like<decltype(result)>);

    assert(4 == shape(result));

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(result, i));
      assert(i == result[i]);
    }
  }

  {
    // test a span that is a temporary

    auto result = trim(std::span(numbers.data(), numbers.size()), 4);

    static_assert(vector_like<decltype(result)>);

    assert(4 == shape(result));

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(result, i));
      assert(i == result[i]);
    }
  }

  {
    // test a fancy_span that is a temporary

    auto result = trim(fancy_span(numbers.data(), numbers.size()), 4);

    static_assert(vector_like<decltype(result)>);

    assert(4 == shape(result));

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(result, i));
      assert(i == result[i]);
    }
  }

  {
    // test the whole of a vector, and none of it

    std::span vector(numbers.data(), numbers.size());

    assert(6 == shape(trim(vector, 6)));
    assert(0 == shape(trim(vector, 0)));
    assert(0 == shape(trim(std::span(numbers.data(), numbers.size()), 0)));
  }

  {
    // test a matrix

    std::span vector(numbers.data(), numbers.size());

    auto matrix = reshape(vector, ubu::int2(2,3));

    ubu::int2 shape(2,2);

    auto result = trim(matrix, shape);

    assert(shape == ubu::shape(result));

    for(auto coord : lattice(shape))
    {
      assert(element_exists(result, coord));
      assert(coord.x + 2 * coord.y == result[coord]);
    }
  }

  {
    // test assignment through the view

    std::vector<int> copy = numbers;

    auto result = trim(std::span(copy.data(), copy.size()), 3);

    for(int i = 0; i < 3; ++i)
    {
      result[i] = -1;
    }

    assert(std::vector<int>({-1, -1, -1, 3, 4, 5}) == copy);
  }
}
