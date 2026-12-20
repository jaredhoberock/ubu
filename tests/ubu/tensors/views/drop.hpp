#include <cassert>
#include <concepts>
#include <cstddef>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

void test_drop()
{
  using namespace ubu;

  std::vector<int> numbers = {0, 1, 2, 3, 4, 5};

  {
    // test a span named by a variable

    std::span vector(numbers.data(), numbers.size());

    auto result = drop(vector, 2);

    static_assert(span_like<decltype(result)>);

    assert(4 == shape(result));

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(result, i));
      assert(2 + i == result[i]);
    }
  }

  {
    // test a span that is a temporary

    auto result = drop(std::span(numbers.data(), numbers.size()), 2);

    static_assert(span_like<decltype(result)>);

    assert(4 == shape(result));

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(result, i));
      assert(2 + i == result[i]);
    }
  }

  {
    // test a fancy_span that is a temporary

    auto result = drop(fancy_span(numbers.data(), numbers.size()), 2);

    static_assert(span_like<decltype(result)>);

    assert(4 == shape(result));

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(result, i));
      assert(2 + i == result[i]);
    }
  }

  {
    // test the whole of a vector, and none of it

    std::span vector(numbers.data(), numbers.size());

    assert(6 == shape(drop(vector, 0)));
    assert(0 == shape(drop(vector, 6)));
    assert(0 == shape(drop(std::span(numbers.data(), numbers.size()), 6)));
  }

  {
    // test an origin past the end of a vector

    std::span vector(numbers.data(), numbers.size());

    auto result = drop(vector, 9);

    assert(0 == shape(result));
    assert(0 == result.size());
  }

  {
    // test a matrix

    std::span vector(numbers.data(), numbers.size());

    // 2 rows and 3 columns
    auto matrix = reshape(vector, ubu::int2(2,3));

    // the last row of the last 2 columns
    auto result = drop(matrix, ubu::int2(1,1));

    ubu::int2 shape(1,2);

    assert(shape == ubu::shape(result));

    for(auto coord : lattice(shape))
    {
      assert(element_exists(result, coord));
      assert((coord.x + 1) + 2 * (coord.y + 1) == result[coord]);
    }
  }

  {
    // test an origin past the end of a matrix in one dimension

    std::span vector(numbers.data(), numbers.size());

    // 2 rows and 3 columns
    auto matrix = reshape(vector, ubu::int2(2,3));

    assert(ubu::int2(0,2) == shape(drop(matrix, ubu::int2(5,1))));
    assert(ubu::int2(1,0) == shape(drop(matrix, ubu::int2(1,3))));
    assert(ubu::int2(0,0) == shape(drop(matrix, ubu::int2(2,7))));
  }

  {
    // test a slice of the rest of a matrix

    std::span vector(numbers.data(), numbers.size());

    // 2 rows and 3 columns
    auto matrix = reshape(vector, ubu::int2(2,3));

    // 2 rows and the last 2 columns
    auto result = drop(matrix, ubu::int2(0,1));

    // column 1 of the result is column 2 of the matrix
    auto column = slice(result, std::pair(_, 1));

    assert(2 == shape(column));
    assert(0 + 2 * 2 == column[0]);
    assert(1 + 2 * 2 == column[1]);

    // row 1 of the result is columns 1 and 2 of row 1 of the matrix
    auto row = slice(result, std::pair(1, _));

    assert(2 == shape(row));
    assert(1 + 2 * 1 == row[0]);
    assert(1 + 2 * 2 == row[1]);
  }

  {
    // test a vector that is not a span

    std::span vector(numbers.data(), numbers.size());

    // column 1 of a matrix of 3 rows and 2 columns is 3, 4, 5
    auto column = slice(reshape(vector, ubu::int2(3,2)), std::pair(_, 1));

    auto result = drop(column, 1);

    assert(2 == shape(result));

    assert(element_exists(result, 0));
    assert(element_exists(result, 1));

    assert(4 == result[0]);
    assert(5 == result[1]);

    assert(0 == shape(drop(column, 3)));
    assert(0 == shape(drop(column, 8)));
  }

  {
    // test a constant shape

    std::span vector(numbers.data(), numbers.size());

    // column 1 of a matrix of 3 rows and 2 columns is 3, 4, 5
    auto column = slice(reshape(vector, std::pair(3_c, 2)), std::pair(_, 1));

    // the rest of a vector of constant shape after a constant origin has a constant shape
    auto result = drop(column, 1_c);

    static_assert(constant_shaped<decltype(result)>);

    assert(2 == shape(result));
    assert(4 == result[0]);
    assert(5 == result[1]);

    assert(0 == shape(drop(column, 3_c)));
    assert(0 == shape(drop(column, 5_c)));

    // an origin which is not constant
    assert(2 == shape(drop(column, 1)));
    assert(4 == drop(column, 1)[0]);

    // a constant origin into a span
    assert(4 == shape(drop(vector, 2_c)));
    assert(2 == drop(vector, 2_c)[0]);
  }

  {
    // test the rest of the rest of a vector

    std::span vector(numbers.data(), numbers.size());

    auto result = drop(drop(vector, 1), 2);

    static_assert(span_like<decltype(result)>);

    assert(3 == shape(result));
    assert(3 == result[0]);
    assert(5 == result[2]);
  }

  {
    // test a tensor that is not memory

    auto result = drop(lattice(ubu::int2(0,0), ubu::int2(8,8)), ubu::int2(3,5));

    assert(ubu::int2(5,3) == shape(result));
    assert(ubu::int2(3,5) == result[ubu::int2(0,0)]);
    assert(ubu::int2(7,7) == result[ubu::int2(4,2)]);
  }

  {
    // test the beginning of a vector followed by the rest of it

    std::span vector(numbers.data(), numbers.size());

    auto result = concat(trim(vector, 2), drop(vector, 4));

    assert(4 == shape(result));

    assert(0 == result[0]);
    assert(1 == result[1]);
    assert(4 == result[2]);
    assert(5 == result[3]);
  }

  {
    // test that the type of the rest of a span does not depend on the type of the origin

    std::span vector(numbers.data(), numbers.size());

    static_assert(std::same_as<decltype(drop(vector, 0)), decltype(drop(vector, std::size_t(2)))>);
  }

  {
    // test assignment through the view

    std::vector<int> copy = numbers;

    auto result = drop(std::span(copy.data(), copy.size()), 3);

    for(int i = 0; i < 3; ++i)
    {
      result[i] = -1;
    }

    assert(std::vector<int>({0, 1, 2, -1, -1, -1}) == copy);
  }
}
