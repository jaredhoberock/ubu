#include <cassert>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

void test_trim()
{
  using namespace ubu;

  std::vector<int> numbers = {0, 1, 2, 3, 4, 5};

  {
    // test a span named by a variable

    std::span vector(numbers.data(), numbers.size());

    auto result = trim(vector, 4);

    static_assert(span_like<decltype(result)>);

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
    // test a slice of a trimmed matrix

    std::span vector(numbers.data(), numbers.size());

    // 2 rows and 3 columns
    auto matrix = reshape(vector, ubu::int2(2,3));

    // 1 row and 2 columns
    auto result = trim(matrix, ubu::int2(1,2));

    assert(1 == shape(slice(result, std::pair(_, 1))));
    assert(2 == shape(slice(result, std::pair(0, _))));
  }

  {
    // test a constant shape

    std::span vector(numbers.data(), numbers.size());

    static_assert(constant_shaped<decltype(trim(vector, 4_c))>);
    static_assert(constant_shaped<decltype(trim(slice(reshape(vector, std::pair(3_c, 2)), std::pair(_, 1)), 2_c))>);
  }

  {
    // test a shape greater than the vector's

    std::span vector(numbers.data(), 3);

    // the window keeps its constant shape, and its size is the number of its elements
    auto result = trim(vector, 4_c);

    static_assert(constant_shaped<decltype(result)>);

    assert(4 == shape(result));
    assert(3 == result.size());

    assert(element_exists(result, 2));
    assert(not element_exists(result, 3));

    assert(2 == result[2]);

    // a window whose shape is not constant has the vector's elements
    assert(3 == shape(trim(vector, 9)));
  }

  {
    // test a shape greater than that of a vector which is not a span

    std::span vector(numbers.data(), 3);

    // the window ends where the zip does
    auto result = trim(zip(vector, vector), 9);

    assert(3 == shape(result));

    assert(element_exists(result, 2));
    assert(not element_exists(result, 3));

    auto [first, second] = result[2];
    assert(2 == first);
    assert(2 == second);

    // a window of constant shape keeps its shape, and its position past the end of the zip has no element
    auto four = trim(zip(vector, vector), 4_c);

    static_assert(constant_shaped<decltype(four)>);

    assert(4 == shape(four));
    assert(element_exists(four, 2));
    assert(not element_exists(four, 3));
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
