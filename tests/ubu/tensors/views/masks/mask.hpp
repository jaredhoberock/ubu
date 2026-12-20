#include <array>
#include <cassert>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

void test_mask()
{
  using namespace ubu;

  std::vector<int> numbers = {0, 1, 2, 3, 4, 5};

  {
    // test a vector and a vector of flags

    std::span vector(numbers.data(), numbers.size());

    std::array<bool,6> flags = {true, false, true, true, false, false};

    auto result = mask(vector, std::span(flags.data(), flags.size()));

    static_assert(view<decltype(result)>);

    assert(6 == shape(result));

    for(int i = 0; i < 6; ++i)
    {
      assert(flags[i] == element_exists(result, i));

      if(flags[i])
      {
        // an element is at the coordinate it has in the vector
        assert(i == result[i]);
      }
    }
  }

  {
    // test flags which are a view of the vector's elements

    std::span vector(numbers.data(), numbers.size());

    auto result = mask(vector, transform(vector, [](int x)
    {
      return x % 3 == 0;
    }));

    assert(6 == shape(result));

    assert(element_exists(result, 0));
    assert(not element_exists(result, 1));
    assert(not element_exists(result, 2));
    assert(element_exists(result, 3));
    assert(not element_exists(result, 4));
    assert(not element_exists(result, 5));

    assert(0 == result[0]);
    assert(3 == result[3]);
  }

  {
    // test flags which are a function of a coordinate

    std::span vector(numbers.data(), numbers.size());

    auto result = mask(vector, [](int i)
    {
      return i >= 4;
    });

    assert(6 == shape(result));

    for(int i = 0; i < 6; ++i)
    {
      assert((i >= 4) == element_exists(result, i));
    }

    assert(4 == result[4]);
    assert(5 == result[5]);
  }

  {
    // test a matrix and a matrix of flags

    std::span vector(numbers.data(), numbers.size());

    // 2 rows and 3 columns
    auto matrix = reshape(vector, ubu::int2(2,3));

    // the elements of row 1
    auto result = mask(matrix, transform(matrix, [](int x)
    {
      return x % 2 == 1;
    }));

    assert(ubu::int2(2,3) == shape(result));

    for(auto coord : lattice(ubu::int2(2,3)))
    {
      assert((coord.x == 1) == element_exists(result, coord));

      if(coord.x == 1)
      {
        assert(coord.x + 2 * coord.y == result[coord]);
      }
    }
  }

  {
    // test a vector which has fewer elements than its shape

    // a window of shape 4 of a span of 3 elements
    auto vector = trim(std::span(numbers.data(), 3), 4_c);

    std::array<bool,4> flags = {true, false, true, true};

    auto result = mask(vector, std::span(flags.data(), flags.size()));

    assert(4 == shape(result));

    assert(element_exists(result, 0));
    assert(not element_exists(result, 1));
    assert(element_exists(result, 2));

    // an element which the vector does not have does not exist, whatever its flag
    assert(not element_exists(result, 3));
  }

  {
    // test flags which have fewer elements than their shape

    std::span vector(numbers.data(), 4);

    std::array<bool,4> flags = {true, false, true, true};

    // a window of shape 4 of a span of 2 flags
    auto result = mask(vector, trim(std::span(flags.data(), 2), 4_c));

    assert(4 == shape(result));

    assert(element_exists(result, 0));
    assert(not element_exists(result, 1));

    // an element whose flag does not exist does not exist
    assert(not element_exists(result, 2));
    assert(not element_exists(result, 3));
  }

  {
    // test assignment through the view

    std::vector<int> copy = numbers;

    std::array<bool,6> flags = {true, false, true, true, false, false};

    auto result = mask(std::span(copy.data(), copy.size()), std::span(flags.data(), flags.size()));

    for(int i = 0; i < 6; ++i)
    {
      if(element_exists(result, i))
      {
        result[i] = -1;
      }
    }

    assert(std::vector<int>({-1, 1, -1, -1, 4, 5}) == copy);
  }
}
