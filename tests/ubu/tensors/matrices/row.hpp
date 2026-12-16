#include <cassert>
#include <ubu/ubu.hpp>
#include <utility>

void test_row()
{
  using namespace ubu;

  {
    // a matrix of 2 rows and 3 columns whose element at (row, column) is 10 * row + column
    auto matrix = tabulate(ubu::int2(2,3), [](ubu::int2 coord)
    {
      return 10 * coord.x + coord.y;
    });

    for(int i = 0; i < 2; ++i)
    {
      auto result = row(matrix, i);

      static_assert(vector_like<decltype(result)>);

      assert(3 == shape(result));

      for(int j = 0; j < 3; ++j)
      {
        assert(element_exists(result, j));
        assert(10 * i + j == result[j]);
      }
    }
  }

  {
    // test a matrix whose number of rows is known at compile time
    // it has 4 rows and 3 columns, and its element at (row, column) is row + 4 * column

    auto matrix = compact_left_major_layout(std::pair(constant<4>(), 3));

    for(int i = 0; i < 4; ++i)
    {
      auto result = row(matrix, i);

      static_assert(vector_like<decltype(result)>);

      assert(3 == shape(result));

      for(int j = 0; j < 3; ++j)
      {
        assert(element_exists(result, j));
        assert(i + 4 * j == result[j]);
      }
    }
  }
}

