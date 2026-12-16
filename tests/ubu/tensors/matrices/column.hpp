#include <cassert>
#include <ubu/ubu.hpp>
#include <utility>

void test_column()
{
  using namespace ubu;

  {
    // a matrix of 2 rows and 3 columns whose element at (row, column) is 10 * row + column
    auto matrix = tabulate(ubu::int2(2,3), [](ubu::int2 coord)
    {
      return 10 * coord.x + coord.y;
    });

    for(int j = 0; j < 3; ++j)
    {
      auto result = column(matrix, j);

      static_assert(vector_like<decltype(result)>);

      assert(2 == shape(result));

      for(int i = 0; i < 2; ++i)
      {
        assert(element_exists(result, i));
        assert(10 * i + j == result[i]);
      }
    }
  }

  {
    // test a matrix whose number of columns is known at compile time
    // it has 3 rows and 4 columns, and its element at (row, column) is row + 3 * column

    auto matrix = compact_left_major_layout(std::pair(3, constant<4>()));

    for(int j = 0; j < 4; ++j)
    {
      auto result = column(matrix, j);

      static_assert(vector_like<decltype(result)>);

      assert(3 == shape(result));

      for(int i = 0; i < 3; ++i)
      {
        assert(element_exists(result, i));
        assert(i + 3 * j == result[i]);
      }
    }
  }
}

