#include <cassert>
#include <concepts>
#include <cstdint>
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
    // test a window which reaches past the last element of a span

    std::span vector(numbers.data(), numbers.size());

    // the window's last two elements are past the span's
    auto result = crop(vector, 10, 4);

    static_assert(span_like<decltype(result)>);

    assert(2 == shape(result));
    assert(2 == result.size());
    assert(10 == result[0]);
    assert(11 == result[1]);

    // a window which begins at or past the end of the span has no elements
    assert(0 == crop(vector, 12, 4).size());
    assert(0 == crop(vector, 20, 4).size());
  }

  {
    // test a window of constant shape which reaches past the last element of a span

    std::span vector(numbers.data(), numbers.size());

    auto result = crop(vector, 10, 4_c);

    static_assert(span_like<decltype(result)>);
    static_assert(constant_shaped<decltype(result)>);

    // the window keeps its shape, and its size is the number of its elements
    assert(4 == shape(result));
    assert(2 == result.size());

    assert(element_exists(result, 0));
    assert(element_exists(result, 1));
    assert(not element_exists(result, 2));
    assert(not element_exists(result, 3));

    assert(10 == result[0]);
    assert(11 == result[1]);

    // a window of constant shape inside the span has every element
    assert(4 == crop(vector, 8, 4_c).size());
  }

  {
    // test a window whose constant shape is one

    std::span vector(numbers.data(), numbers.size());

    auto result = crop(vector, 3, 1_c);

    static_assert(span_like<decltype(result)>);
    static_assert(constant_shaped<decltype(result)>);

    assert(1 == shape(result));
    assert(1 == result.size());
    assert(3 == result[0]);

    // past the last element of the span, the window has no element
    assert(0 == crop(vector, 12, 1_c).size());
  }

  {
    // test a window whose shape is a bounded integer, which reaches past the last element of a span

    std::span vector(numbers.data(), numbers.size());

    auto result = crop(vector, 10, bounded<4>(3));

    // the window has the bound of its shape, and its size is the number of its elements
    static_assert(span_like<decltype(result)>);
    static_assert(constant_shaped<decltype(result)>);

    assert(4 == shape(result));
    assert(2 == result.size());

    assert(10 == result[0]);
    assert(11 == result[1]);
    assert(not element_exists(result, 2));
  }

  {
    // test a window of a span which has fewer elements than its shape

    // a span of shape 4 which has 3 elements
    fancy_span<int*, bounded<4>> vector(numbers.data(), bounded<4>(3));

    // the window's last element is past the span's
    auto result = crop(vector, 1, 3);

    // the window has the bound of the span's shape
    static_assert(constant_shaped<decltype(result)>);
    assert(4 == shape(result));

    assert(2 == result.size());
    assert(1 == result[0]);
    assert(2 == result[1]);
    assert(not element_exists(result, 2));
  }

  {
    // test a window which reaches past the last element of a vector that is not a span

    std::span vector(numbers.data(), numbers.size());

    // column 1 of a matrix of 4 rows and 3 columns is 4, 5, 6, 7
    auto column = slice(reshape(vector, std::pair(4_c, 3)), std::pair(_, 1));

    // the window would reach three elements past the column's last
    auto result = crop(column, 2, 5);

    // the window ends where the column does
    assert(2 == shape(result));

    assert(element_exists(result, 0));
    assert(element_exists(result, 1));
    assert(not element_exists(result, 2));

    assert(6 == result[0]);
    assert(7 == result[1]);

    // a window which begins at or past the end of the column has no elements
    assert(0 == shape(crop(column, 4, 5)));
    assert(0 == shape(crop(column, 20, 5)));
  }

  {
    // test a window of constant shape which reaches past the last element of a vector that is not a span

    std::span vector(numbers.data(), numbers.size());

    // column 1 of a matrix of 4 rows and 3 columns is 4, 5, 6, 7
    auto column = slice(reshape(vector, std::pair(4_c, 3)), std::pair(_, 1));

    auto result = crop(column, 3, 2_c);

    // the window keeps its shape, and its position past the end of the column has no element
    static_assert(constant_shaped<decltype(result)>);
    assert(2 == shape(result));

    assert(element_exists(result, 0));
    assert(not element_exists(result, 1));

    assert(7 == result[0]);
  }

  {
    // test windows which reach past the last element of a zip, of a repeat and of a lattice

    std::span vector(numbers.data(), numbers.size());

    auto pairs = crop(zip(vector, vector), 10, 4);

    assert(2 == shape(pairs));
    assert(element_exists(pairs, 0));
    assert(element_exists(pairs, 1));
    assert(not element_exists(pairs, 2));

    auto [first, second] = pairs[1];
    assert(11 == first);
    assert(11 == second);

    assert(0 == shape(crop(zip(vector, vector), 12, 4)));
    assert(0 == shape(crop(zip(vector, vector), 20, 4)));

    auto sevens = crop(repeat(7, 12), 10, 4);

    assert(2 == shape(sevens));
    assert(7 == sevens[0]);
    assert(7 == sevens[1]);

    auto indices = crop(domain(vector), 10, 4);

    assert(2 == shape(indices));
    assert(10 == indices[0]);
    assert(11 == indices[1]);

    // a window inside the zip has the shape which was asked for
    assert(4 == shape(crop(zip(vector, vector), 8, 4)));
    assert(4 == shape(crop(zip(vector, vector), 3, 4)));
  }

  {
    // test a window whose shape is a bounded integer, which reaches past the last element of a zip

    std::span vector(numbers.data(), numbers.size());

    auto result = crop(zip(vector, vector), 10, bounded<4>(3));

    // the window's shape keeps its bound
    static_assert(bounded_integral_like<decltype(shape(result))>);
    assert(2 == shape(result));
    assert(element_exists(result, 1));
    assert(not element_exists(result, 2));
  }

  {
    // test a window which reaches past the last row and the last column of a matrix

    std::span vector(numbers.data(), numbers.size());

    // 3 rows and 4 columns
    auto matrix = reshape(vector, ubu::int2(3,4));

    // rows 1 and 2 of columns 2 and 3 are all that is left of the matrix after (1,2)
    auto result = crop(matrix, ubu::int2(1,2), ubu::int2(5,5));

    assert(ubu::int2(2,2) == shape(result));

    for(auto coord : lattice(ubu::int2(2,2)))
    {
      assert(element_exists(result, coord));
      assert((coord.x + 1) + 3 * (coord.y + 2) == result[coord]);
    }

    // a window which reaches past the last row alone keeps its columns
    assert(ubu::int2(1,2) == shape(crop(matrix, ubu::int2(2,1), ubu::int2(4,2))));

    // a window which begins past the last column has no elements
    assert(ubu::int2(2,0) == shape(crop(matrix, ubu::int2(0,7), ubu::int2(2,2))));
  }

  {
    // test a window of a window of a vector that is not a span

    std::span vector(numbers.data(), numbers.size());

    // the first five elements of a zip
    auto window = crop(zip(vector, vector), 0, 5);

    // the window would reach two elements past the first window's last
    auto result = crop(window, 4, 3);

    // the window ends where the first window does
    assert(1 == shape(result));

    assert(element_exists(result, 0));
    assert(not element_exists(result, 1));

    auto [first, second] = result[0];
    assert(4 == first);
    assert(4 == second);
  }

  {
    // test that the window of a span counts its elements with an integer of the shape's kind

    std::span vector(numbers.data(), numbers.size());

    auto result = crop(vector, std::uint32_t(2), std::uint32_t(3));

    static_assert(std::same_as<std::uint32_t, decltype(result.size())>);

    assert(3 == result.size());
    assert(2 == result[0]);
    assert(4 == result[2]);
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
