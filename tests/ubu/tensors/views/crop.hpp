#include <cassert>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

void test_crop()
{
  using namespace ubu;

  std::vector<int> numbers = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

  {
    // test a span named by a variable

    std::span vector(numbers.data(), numbers.size());

    auto result = crop(vector, 2, 3);

    static_assert(span_like<decltype(result)>);

    assert(3 == shape(result));

    for(int i = 0; i < 3; ++i)
    {
      assert(element_exists(result, i));
      assert(2 + i == result[i]);
    }
  }

  {
    // test a span that is a temporary

    auto result = crop(std::span(numbers.data(), numbers.size()), 2, 3);

    static_assert(span_like<decltype(result)>);

    assert(3 == shape(result));

    for(int i = 0; i < 3; ++i)
    {
      assert(element_exists(result, i));
      assert(2 + i == result[i]);
    }
  }

  {
    // test a window of constant shape of a span

    std::span vector(numbers.data(), numbers.size());

    auto result = crop(vector, 2, 4_c);

    static_assert(span_like<decltype(result)>);
    static_assert(constant_shaped<decltype(result)>);

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(result, i));
      assert(2 + i == result[i]);
    }
  }

  {
    // test the whole of a vector, and none of it

    std::span vector(numbers.data(), numbers.size());

    assert(12 == shape(crop(vector, 0, 12)));
    assert(0 == shape(crop(vector, 0, 0)));
    assert(0 == shape(crop(vector, 12, 0)));
  }

  {
    // test a matrix

    std::span vector(numbers.data(), numbers.size());

    // 3 rows and 4 columns
    auto matrix = reshape(vector, ubu::int2(3,4));

    ubu::int2 origin(1,1);
    ubu::int2 shape(2,2);

    auto result = crop(matrix, origin, shape);

    assert(shape == ubu::shape(result));

    for(auto coord : lattice(shape))
    {
      assert(element_exists(result, coord));
      assert((coord.x + 1) + 3 * (coord.y + 1) == result[coord]);
    }
  }

  {
    // test a slice of a window of a matrix

    std::span vector(numbers.data(), numbers.size());

    // 3 rows and 4 columns
    auto matrix = reshape(vector, ubu::int2(3,4));

    // rows 1 and 2 of columns 1, 2 and 3
    auto window = crop(matrix, ubu::int2(1,1), ubu::int2(2,3));

    // column 1 of the window is rows 1 and 2 of column 2 of the matrix
    auto column = slice(window, std::pair(_, 1));

    assert(2 == shape(column));
    assert(1 + 3 * 2 == column[0]);
    assert(2 + 3 * 2 == column[1]);

    // row 1 of the window is columns 1, 2 and 3 of row 2 of the matrix
    auto row = slice(window, std::pair(1, _));

    assert(3 == shape(row));
    assert(2 + 3 * 1 == row[0]);
    assert(2 + 3 * 2 == row[1]);
    assert(2 + 3 * 3 == row[2]);
  }

  {
    // test a window of constant shape of a column of a matrix

    std::span vector(numbers.data(), numbers.size());

    // 4 rows and 3 columns
    auto matrix = reshape(vector, std::pair(4_c, 3));

    auto column = slice(matrix, std::pair(_, 1));

    auto result = crop(column, 1, 2_c);

    static_assert(constant_shaped<decltype(result)>);

    assert(5 == result[0]);
    assert(6 == result[1]);
  }

  {
    // test a tensor that is not memory

    auto result = crop(lattice(ubu::int2(0,0), ubu::int2(8,8)), ubu::int2(3,5), ubu::int2(2,2));

    assert(ubu::int2(2,2) == shape(result));
    assert(ubu::int2(3,5) == result[ubu::int2(0,0)]);
    assert(ubu::int2(4,6) == result[ubu::int2(1,1)]);
  }

  {
    // test assignment through the view

    std::vector<int> copy = numbers;

    auto result = crop(std::span(copy.data(), copy.size()), 2, 3);

    for(int i = 0; i < 3; ++i)
    {
      result[i] = -1;
    }

    assert(std::vector<int>({0, 1, -1, -1, -1, 5, 6, 7, 8, 9, 10, 11}) == copy);
  }
}
