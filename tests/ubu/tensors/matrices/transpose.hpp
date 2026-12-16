#include <cassert>
#include <ubu/ubu.hpp>
#include <utility>

void test_transpose()
{
  using namespace ubu;

  {
    // test a matrix of 2 rows and 3 columns whose element at (row, column) is 10 * row + column

    auto matrix = tabulate(ubu::int2(2,3), [](ubu::int2 coord)
    {
      return 10 * coord.x + coord.y;
    });

    auto result = transpose(matrix);

    assert(ubu::int2(3,2) == shape(result));

    for(int i = 0; i < 3; ++i)
    {
      for(int j = 0; j < 2; ++j)
      {
        assert(10 * j + i == result[ubu::int2(i,j)]);
      }
    }
  }

  {
    // test a matrix whose number of rows is known at compile time
    // it has 4 rows and 3 columns, and its element at (row, column) is row + 4 * column

    auto matrix = compact_left_major_layout(std::pair(constant<4>(), 3));

    auto result = transpose(matrix);

    for(int i = 0; i < 3; ++i)
    {
      for(int j = 0; j < 4; ++j)
      {
        assert(j + 4 * i == result[std::pair(i,j)]);
      }
    }
  }
}

