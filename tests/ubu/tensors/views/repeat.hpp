#include <cassert>
#include <ubu/ubu.hpp>

void test_repeat()
{
  using namespace ubu;

  {
    // test a vector of one value

    auto sevens = repeat(7, 5);

    assert(5 == shape(sevens));

    for(int i = 0; i < 5; ++i)
    {
      assert(7 == sevens[i]);
    }
  }

  {
    // test a matrix of one value

    ubu::int2 shape(2,3);

    auto sevens = repeat(7, shape);

    assert(shape == ubu::shape(sevens));

    for(auto coord : lattice(shape))
    {
      assert(7 == sevens[coord]);
    }
  }

  {
    // test that the elements inside the shape exist and no others do

    auto sevens = repeat(7, 5);

    assert(element_exists(sevens, 0));
    assert(element_exists(sevens, 4));
    assert(not element_exists(sevens, 5));
  }
}

