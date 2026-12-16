#include <cassert>
#include <ubu/ubu.hpp>

void test_tabulate()
{
  using namespace ubu;

  {
    // test a vector whose elements are a function of their index

    auto squares = tabulate(5, [](int i)
    {
      return i * i;
    });

    assert(5 == shape(squares));

    for(int i = 0; i < 5; ++i)
    {
      assert(i * i == squares[i]);
    }
  }

  {
    // test a matrix whose elements are a function of their coordinate

    ubu::int2 shape(2,3);

    auto sums = tabulate(shape, [](ubu::int2 coord)
    {
      return coord.x + coord.y;
    });

    assert(shape == ubu::shape(sums));

    for(auto coord : lattice(shape))
    {
      assert(coord.x + coord.y == sums[coord]);
    }
  }

  {
    // test that the elements inside the shape exist and no others do

    auto squares = tabulate(5, [](int i)
    {
      return i * i;
    });

    assert(element_exists(squares, 0));
    assert(element_exists(squares, 4));
    assert(not element_exists(squares, 5));
  }
}

