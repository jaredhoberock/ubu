#include <cassert>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

void test_discard()
{
  using namespace ubu;

  {
    // test a vector
    // it has the shape it was given, and the elements inside the shape exist and no others do

    auto nothing = discard(5);

    assert(5 == shape(nothing));

    assert(element_exists(nothing, 0));
    assert(element_exists(nothing, 4));
    assert(not element_exists(nothing, 5));
  }

  {
    // test that an element takes an assignment of any type

    auto nothing = discard(5);

    nothing[0] = 7;
    nothing[1] = 3.5;
    nothing[4] = std::pair(13, 'a');
  }

  {
    // test a matrix

    ubu::int2 shape(2,3);

    auto nothing = discard(shape);

    assert(shape == ubu::shape(nothing));

    for(auto coord : lattice(shape))
    {
      nothing[coord] = 7;
    }
  }

  {
    // test discard zipped with a vector
    // an element takes an assignment of a pair: the vector keeps the pair's second part, and the first is discarded

    std::vector<int> kept(3, -1);

    auto destination = zip(discard(3), std::span(kept));

    destination[1] = std::pair(13, 7);

    assert(std::vector<int>({-1, 7, -1}) == kept);
  }
}
