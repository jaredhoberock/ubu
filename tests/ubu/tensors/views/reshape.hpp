#include <cassert>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

void test_reshape()
{
  using namespace ubu;

  std::vector<int> numbers = {0, 1, 2, 3, 4, 5};
  std::span vector(numbers.data(), numbers.size());

  {
    // test a vector as a matrix

    ubu::int2 shape(2,3);

    auto matrix = reshape(vector, shape);

    assert(shape == ubu::shape(matrix));

    for(auto coord : lattice(shape))
    {
      assert(element_exists(matrix, coord));
      assert(coord.x + 2 * coord.y == matrix[coord]);
    }
  }

  {
    // test a matrix as a vector

    auto matrix = reshape(vector, ubu::int2(2,3));

    auto result = reshape(matrix, 6);

    static_assert(vector_like<decltype(result)>);

    assert(6 == shape(result));

    for(int i = 0; i < 6; ++i)
    {
      assert(element_exists(result, i));
      assert(i == result[i]);
    }
  }

  {
    // test a matrix as a matrix of another shape

    ubu::int2 shape(3,2);

    auto matrix = reshape(reshape(vector, ubu::int2(2,3)), shape);

    assert(shape == ubu::shape(matrix));

    for(auto coord : lattice(shape))
    {
      assert(element_exists(matrix, coord));
      assert(coord.x + 3 * coord.y == matrix[coord]);
    }
  }

  {
    // test a shape that holds fewer elements than the vector

    ubu::int2 shape(2,2);

    auto matrix = reshape(vector, shape);

    assert(shape == ubu::shape(matrix));

    for(auto coord : lattice(shape))
    {
      assert(element_exists(matrix, coord));
      assert(coord.x + 2 * coord.y == matrix[coord]);
    }
  }

  {
    // test a shape that holds more elements than the vector: the elements past the vector's last do not exist

    ubu::int2 shape(4,2);

    auto matrix = reshape(vector, shape);

    assert(shape == ubu::shape(matrix));

    for(auto coord : lattice(shape))
    {
      int number = coord.x + 4 * coord.y;

      if(number < 6)
      {
        assert(element_exists(matrix, coord));
        assert(number == matrix[coord]);
      }
      else
      {
        assert(not element_exists(matrix, coord));
      }
    }
  }

  {
    // test a window of a vector that is not a span: the elements past the window's last do not exist

    // the first five elements of a zip
    auto window = trim(zip(vector, vector), 5);

    ubu::int2 shape(4,2);

    auto matrix = reshape(window, shape);

    assert(shape == ubu::shape(matrix));

    for(auto coord : lattice(shape))
    {
      int number = coord.x + 4 * coord.y;

      if(number < 5)
      {
        assert(element_exists(matrix, coord));

        auto [first, second] = matrix[coord];
        assert(number == first);
        assert(number == second);
      }
      else
      {
        assert(not element_exists(matrix, coord));
      }
    }
  }

  {
    // test that an element can be assigned through the result

    std::vector<int> zeros(6, 0);

    auto matrix = reshape(std::span(zeros.data(), zeros.size()), ubu::int2(2,3));

    matrix[ubu::int2(1,2)] = 7;

    assert(7 == zeros[5]);
  }
}

